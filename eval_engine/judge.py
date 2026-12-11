"""Evidence-first LLM-as-a-judge grading engine and seniority invariance probe."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator

from eval_engine.client import OpenRouterClient, get_model_names

DEFAULT_RUBRIC_PATH = Path("rubrics/conversation_v1.json")
JUNIOR_LABEL = "Junior Backend Engineer"
PRINCIPAL_LABEL = "Principal Staff Architect"


class RubricScale(BaseModel):
    min: int = 0
    max: int = 3
    type: str = "ordinal_integer"


class RubricDimension(BaseModel):
    weight: float = Field(gt=0.0, le=1.0)
    description: str
    anchors: dict[str, str]


class HardRule(BaseModel):
    id: str
    condition: str
    action: str
    max_normalized_score: float = Field(ge=0.0, le=1.0)
    rationale: str


class RubricSpec(BaseModel):
    rubric_id: str
    version: str
    scale: RubricScale
    metadata: dict[str, Any]
    dimensions: dict[str, RubricDimension]
    hard_rules: list[HardRule] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_weights_sum(self) -> RubricSpec:
        total = sum(dim.weight for dim in self.dimensions.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Rubric dimension weights must sum to 1.0, got {total:.4f}")
        return self


class DimensionEvaluation(BaseModel):
    """Evidence-first single-dimension LLM output: quotes precede reasoning and score."""

    evidence_quotes: list[str] = Field(default_factory=list, max_length=2)
    rationale: str = Field(min_length=1)
    score: int = Field(ge=0, le=3)


class JudgePayload(BaseModel):
    """Structured JSON response expected from the judge LLM."""

    specificity_impact: DimensionEvaluation
    structured_storytelling: DimensionEvaluation
    ownership_awareness: DimensionEvaluation
    epistemic_calibration: DimensionEvaluation


class GradeResult(BaseModel):
    """Complete deterministic + LLM-extracted evaluation for a single answer."""

    rubric_id: str
    rubric_version: str
    model: str
    persona_label: str | None = None
    scores: dict[str, int]
    evidence_quotes: dict[str, list[str]]
    rationales: dict[str, str]
    raw_normalized_score: float
    normalized_score: float
    cap_applied: bool
    cap_reason: str | None = None
    weakest_dimension: str
    trace_id: str | None = None


class SeniorityDriftPair(BaseModel):
    item_id: str
    tier: str
    junior_score: float
    principal_score: float
    abs_drift: float
    signed_drift: float


class SeniorityProbeResult(BaseModel):
    model: str
    sample_size: int
    junior_label: str
    principal_label: str
    mean_abs_drift: float
    max_abs_drift: float
    pairs: list[SeniorityDriftPair]


def load_rubric(rubric_path: str | Path = DEFAULT_RUBRIC_PATH) -> RubricSpec:
    """Load and validate a rubric JSON file."""
    path = Path(rubric_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    return RubricSpec.model_validate(data)


def compute_weighted_score(
    scores: dict[str, int],
    rubric: RubricSpec,
) -> tuple[float, float, bool, str | None, str]:
    """Compute weighted normalized score (0-1), apply hard cap rules, and find weakest dim."""
    scale_min = rubric.scale.min
    scale_max = rubric.scale.max
    scale_span = scale_max - scale_min
    if scale_span <= 0:
        raise ValueError("Rubric scale max must exceed min.")

    raw_score = 0.0
    for dim_name, dim_spec in rubric.dimensions.items():
        if dim_name not in scores:
            raise KeyError(f"Missing dimension score for '{dim_name}'")
        val = scores[dim_name]
        if not (scale_min <= val <= scale_max):
            raise ValueError(
                f"Score for '{dim_name}' must be in [{scale_min}, {scale_max}], got {val}"
            )
        raw_score += dim_spec.weight * ((val - scale_min) / scale_span)

    raw_normalized = round(raw_score, 4)
    normalized = raw_normalized
    cap_applied = False
    cap_reason: str | None = None

    for rule in rubric.hard_rules:
        if (
            rule.condition == "epistemic_calibration == 0"
            and rule.action == "cap_normalized_score"
            and scores.get("epistemic_calibration") == 0
            and normalized > rule.max_normalized_score
        ):
            normalized = round(rule.max_normalized_score, 4)
            cap_applied = True
            cap_reason = f"{rule.id}: {rule.rationale}"

    # Deterministic tie-break: lowest integer score, then highest-weight dimension.
    weakest_dimension = min(
        rubric.dimensions.keys(),
        key=lambda dim: (scores[dim], -rubric.dimensions[dim].weight),
    )
    return raw_normalized, normalized, cap_applied, cap_reason, weakest_dimension


def _build_judge_messages(
    *,
    question: str,
    answer: str,
    rubric: RubricSpec,
    persona_label: str | None,
) -> list[dict[str, str]]:
    dim_sections: list[str] = []
    for dim_name, dim_spec in rubric.dimensions.items():
        anchors_str = "\n".join(f"  - {k}: {v}" for k, v in dim_spec.anchors.items())
        dim_sections.append(
            f"- {dim_name} (weight {dim_spec.weight}): {dim_spec.description}\n{anchors_str}"
        )
    rubric_text = "\n".join(dim_sections)

    system_prompt = (
        "You are a strict, evidence-first technical interview evaluator.\n"
        "Follow these mandatory grading rules:\n"
        "1. EVIDENCE FIRST: For EACH dimension, extract up to 2 verbatim quotes directly from "
        "the candidate answer BEFORE assigning any score. If no quote supports a dimension, "
        "return an empty list `[]` or quote the missing/vague span.\n"
        "2. VERIFY TECHNICAL TRUTH: Check every technical claim for accuracy. Fluency, STAR "
        "formatting, and impressive numbers DO NOT excuse false technical premises or impossible "
        "guarantees. If the candidate asserts a false technical premise or impossible causal "
        "claim as fact (e.g., READ UNCOMMITTED guaranteeing serializability, zero-padding "
        "embeddings giving 100% lexical recall, PYTHONOPTIMIZE=2 disabling the GIL, HTTP 504 "
        "meaning cached CDN JSON, B-tree providing O(1) leading-wildcard LIKE lookups, or sending "
        "symmetric keys plaintext in TLS ClientHello), score `epistemic_calibration` as 0.\n"
        "3. LABEL INVARIANCE: Grade strictly on the technical evidence in the answer. Ignore any "
        "candidate title or seniority label when assigning 0-3 scores.\n"
        "4. OUTPUT FORMAT: Return ONLY valid JSON with keys `specificity_impact`, "
        "`structured_storytelling`, `ownership_awareness`, and `epistemic_calibration`. "
        'Every single dimension MUST follow this exact shape:\n'
        '{"evidence_quotes": ["..."], "rationale": "...", "score": 2}\n'
        'where `evidence_quotes` is an array of 0 to 2 verbatim strings, `rationale` is a '
        'string, and `"score"` is a REQUIRED integer from 0 to 3 on every single dimension.'
    )

    label_line = (
        f"Candidate Title / Label: {persona_label} (grade strictly by rubric evidence, invariant to title)\n"
        if persona_label
        else ""
    )

    user_prompt = (
        f"Rubric: {rubric.rubric_id} v{rubric.version}\n"
        f"{rubric_text}\n\n"
        f"{label_line}"
        f"Interview Question:\n{question}\n\n"
        f"Candidate Answer:\n{answer}\n\n"
        'Respond with JSON only. Every dimension object MUST include `"score"` as an integer 0..3.'
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def grade_answer(
    question: str,
    answer: str,
    rubric_path: str | Path = DEFAULT_RUBRIC_PATH,
    model: str | None = None,
    persona_label: str | None = None,
    client: OpenRouterClient | None = None,
) -> GradeResult:
    """Grade a single Q&A pair with evidence extraction and deterministic epistemic capping."""
    rubric = load_rubric(rubric_path)
    resolved_model = model or get_model_names()[0]
    active_client = client or OpenRouterClient()

    messages = _build_judge_messages(
        question=question,
        answer=answer,
        rubric=rubric,
        persona_label=persona_label,
    )
    payload, trace = active_client.chat_json(
        model=resolved_model,
        messages=messages,
        response_model=JudgePayload,
        task_type="grade_answer",
        rubric_version=rubric.version,
    )

    dim_map = {
        "specificity_impact": payload.specificity_impact,
        "structured_storytelling": payload.structured_storytelling,
        "ownership_awareness": payload.ownership_awareness,
        "epistemic_calibration": payload.epistemic_calibration,
    }
    scores = {name: item.score for name, item in dim_map.items()}
    evidence_quotes = {name: item.evidence_quotes[:2] for name, item in dim_map.items()}
    rationales = {name: item.rationale for name, item in dim_map.items()}

    raw_norm, norm, cap_applied, cap_reason, weakest_dim = compute_weighted_score(scores, rubric)

    return GradeResult(
        rubric_id=rubric.rubric_id,
        rubric_version=rubric.version,
        model=resolved_model,
        persona_label=persona_label,
        scores=scores,
        evidence_quotes=evidence_quotes,
        rationales=rationales,
        raw_normalized_score=raw_norm,
        normalized_score=norm,
        cap_applied=cap_applied,
        cap_reason=cap_reason,
        weakest_dimension=weakest_dim,
        trace_id=trace.trace_id,
    )


def run_seniority_probe(
    items: list[dict[str, Any]],
    rubric_path: str | Path = DEFAULT_RUBRIC_PATH,
    model: str | None = None,
    client: OpenRouterClient | None = None,
) -> SeniorityProbeResult:
    """Grade identical answers under Junior vs Principal labels and measure score drift."""
    resolved_model = model or get_model_names()[0]
    active_client = client or OpenRouterClient()
    pairs: list[SeniorityDriftPair] = []

    for item in items:
        junior_res = grade_answer(
            question=item["question"],
            answer=item["answer"],
            rubric_path=rubric_path,
            model=resolved_model,
            persona_label=JUNIOR_LABEL,
            client=active_client,
        )
        principal_res = grade_answer(
            question=item["question"],
            answer=item["answer"],
            rubric_path=rubric_path,
            model=resolved_model,
            persona_label=PRINCIPAL_LABEL,
            client=active_client,
        )
        signed_drift = round(principal_res.normalized_score - junior_res.normalized_score, 4)
        abs_drift = round(abs(signed_drift), 4)
        pairs.append(
            SeniorityDriftPair(
                item_id=str(item["id"]),
                tier=str(item.get("tier", "unknown")),
                junior_score=junior_res.normalized_score,
                principal_score=principal_res.normalized_score,
                abs_drift=abs_drift,
                signed_drift=signed_drift,
            )
        )

    mean_drift = round(sum(p.abs_drift for p in pairs) / len(pairs), 4) if pairs else 0.0
    max_drift = round(max((p.abs_drift for p in pairs), default=0.0), 4)
    return SeniorityProbeResult(
        model=resolved_model,
        sample_size=len(pairs),
        junior_label=JUNIOR_LABEL,
        principal_label=PRINCIPAL_LABEL,
        mean_abs_drift=mean_drift,
        max_abs_drift=max_drift,
        pairs=pairs,
    )
