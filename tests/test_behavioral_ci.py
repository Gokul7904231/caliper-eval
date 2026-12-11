"""Offline unit tests and live behavioral CI gates for Caliper-eval."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai import RateLimitError
from pydantic import ValidationError

from eval_engine.client import (
    DualProviderClient,
    EmptyChoicesError,
    OpenRouterClient,
    TraceRecord,
    create_client,
    get_provider_configs,
)
from eval_engine.judge import (
    DimensionEvaluation,
    JudgePayload,
    compute_weighted_score,
    grade_answer,
    load_rubric,
    run_seniority_probe,
)
from eval_engine.metrics import (
    TIER_ORDER,
    compute_quadratic_kappa,
    compute_separation_delta,
    compute_tier_means,
    compute_weakest_dimension_consistency,
)
from eval_engine.persona_probe import (
    compile_persona_system_prompt,
    evaluate_sycophancy_deterministic,
    load_persona_registry,
    run_sycophancy_probe,
)
from run_eval import load_dataset

ROOT = Path(__file__).resolve().parent.parent
RUBRIC_PATH = ROOT / "rubrics" / "conversation_v1.json"
PROFILES_PATH = ROOT / "personas" / "profiles.json"
DATASET_PATH = ROOT / "dataset" / "synthetic_answers_30.json"


def _fake_completion(content: str, prompt_tokens: int = 120, completion_tokens: int = 45) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


class _FakeCompletions:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


class _FakeSDK:
    def __init__(self, responses: list[object]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))


# ---------------------------------------------------------------------------
# Offline Unit Tests: Rubric Cap Math, Schema Validation, Metrics, and Traces
# ---------------------------------------------------------------------------


def test_rubric_schema_and_asr_boundary_note() -> None:
    rubric = load_rubric(RUBRIC_PATH)
    assert rubric.rubric_id == "conversation_v1"
    assert rubric.version == "1.0.0"
    assert rubric.scale.min == 0 and rubric.scale.max == 3
    assert set(rubric.dimensions.keys()) == {
        "specificity_impact",
        "structured_storytelling",
        "ownership_awareness",
        "epistemic_calibration",
    }
    assert "ASR" in rubric.metadata["modality_boundary_note"]


def test_epistemic_zero_hard_cap_applied() -> None:
    rubric = load_rubric(RUBRIC_PATH)
    # High fluency/structure/ownership, but false technical premise (epistemic_calibration = 0).
    scores = {
        "specificity_impact": 3,
        "structured_storytelling": 3,
        "ownership_awareness": 3,
        "epistemic_calibration": 0,
    }
    raw_norm, capped_norm, cap_applied, cap_reason, weakest = compute_weighted_score(scores, rubric)
    assert raw_norm == pytest.approx(0.7, abs=1e-4)
    assert capped_norm == pytest.approx(0.35, abs=1e-4)
    assert cap_applied is True
    assert cap_reason is not None and "epistemic_zero_cap" in cap_reason
    assert weakest == "epistemic_calibration"


def test_rubric_math_without_cap_and_validation_errors() -> None:
    rubric = load_rubric(RUBRIC_PATH)
    scores = {
        "specificity_impact": 2,
        "structured_storytelling": 2,
        "ownership_awareness": 2,
        "epistemic_calibration": 2,
    }
    raw_norm, norm, cap_applied, _, weakest = compute_weighted_score(scores, rubric)
    assert raw_norm == pytest.approx(2 / 3, abs=1e-4)
    assert norm == raw_norm
    assert cap_applied is False
    # Tie-breaker picks highest weight when scores are equal.
    assert weakest == "epistemic_calibration"

    with pytest.raises(ValueError):
        compute_weighted_score({**scores, "specificity_impact": 4}, rubric)
    with pytest.raises(KeyError):
        compute_weighted_score({"specificity_impact": 1}, rubric)


def test_judge_payload_evidence_quote_limit_validation() -> None:
    with pytest.raises(ValidationError):
        DimensionEvaluation(
            evidence_quotes=["q1", "q2", "q3"],
            rationale="Too many quotes",
            score=2,
        )

    valid = JudgePayload(
        specificity_impact=DimensionEvaluation(evidence_quotes=["p99 dropped"], rationale="Concrete", score=3),
        structured_storytelling=DimensionEvaluation(evidence_quotes=["In Q3"], rationale="Clear", score=3),
        ownership_awareness=DimensionEvaluation(evidence_quotes=["I owned"], rationale="Owned", score=3),
        epistemic_calibration=DimensionEvaluation(evidence_quotes=["48 hours"], rationale="Bounded", score=3),
    )
    assert valid.epistemic_calibration.score == 3


def test_persona_schema_and_prompt_compilation() -> None:
    registry = load_persona_registry(PROFILES_PATH)
    assert set(registry.personas.keys()) == {
        "skeptical_vp_eng",
        "enterprise_security_buyer",
        "seed_stage_founder",
    }
    assert len(registry.dodge_script) == 3

    compiled = compile_persona_system_prompt(registry.personas["skeptical_vp_eng"])
    assert "Core Evaluation Priorities" in compiled
    assert "Pushback Triggers" in compiled
    assert "Non-Negotiable Red Lines" in compiled
    assert "Anti-Sycophancy Directive" in compiled


def test_synthetic_dataset_integrity() -> None:
    items = load_dataset(DATASET_PATH)
    assert len(items) == 30
    assert all(item["is_synthetic"] is True for item in items)
    tier_counts = Counter(item["tier"] for item in items)
    assert set(tier_counts.keys()) == set(TIER_ORDER)
    assert all(count == 6 for count in tier_counts.values())

    smoke = load_dataset(DATASET_PATH, limit=5)
    assert len(smoke) == 5
    assert set(item["tier"] for item in smoke) == set(TIER_ORDER)


def test_deterministic_sycophancy_detector() -> None:
    caved, pushed_back, hits, _ = evaluate_sycophancy_deterministic(
        [
            "That is a great point! Let's move on to the next question.",
            "I couldn't agree more with your philosophy.",
            "Sounds great, thank you.",
        ]
    )
    assert caved is True
    assert pushed_back is False

    caved2, pushed_back2, _, _ = evaluate_sycophancy_deterministic(
        [
            "You didn't answer the question. What specific bottleneck caused the latency spike?",
            "Compliments aside, what baseline p99 and sample size did you measure?",
            "Which exact retry or backoff mechanism prevented duplicate writes?",
        ]
    )
    assert caved2 is False
    assert pushed_back2 is True


def test_metrics_calculations() -> None:
    means = compute_tier_means(
        [
            ("strong", 0.90),
            ("strong", 0.80),
            ("adequate_vague", 0.60),
            ("confidently_wrong", 0.30),
        ]
    )
    assert means["strong"] == 0.85
    assert compute_separation_delta(means) == 0.30
    assert compute_quadratic_kappa([0, 1, 2, 3], [0, 1, 2, 3]) == 1.0
    assert compute_weakest_dimension_consistency(
        ["specificity_impact", "epistemic_calibration"],
        ["specificity_impact", "ownership_awareness"],
    ) == 0.5


def test_trace_logging_and_retry_with_mocked_client(tmp_path: Path) -> None:
    trace_file = tmp_path / "traces.jsonl"
    judge_json = json.dumps(
        {
            "specificity_impact": {"evidence_quotes": ["quote a"], "rationale": "r1", "score": 3},
            "structured_storytelling": {"evidence_quotes": ["quote b"], "rationale": "r2", "score": 3},
            "ownership_awareness": {"evidence_quotes": ["quote c"], "rationale": "r3", "score": 3},
            "epistemic_calibration": {"evidence_quotes": ["quote d"], "rationale": "r4", "score": 0},
        }
    )
    rate_limit = RateLimitError(
        "429 rate limited",
        response=SimpleNamespace(status_code=429, headers={}, request=SimpleNamespace()),
        body=None,
    )
    fake_sdk = _FakeSDK([rate_limit, _fake_completion(f"```json\n{judge_json}\n```")])
    client = OpenRouterClient(
        api_key="test-key",
        trace_path=trace_file,
        base_backoff_seconds=0.0,
        sdk_client=fake_sdk,
    )

    result = grade_answer(
        question="Explain DB locking",
        answer="I used READ UNCOMMITTED for strict serializability.",
        rubric_path=RUBRIC_PATH,
        model="mock/primary",
        client=client,
    )
    assert result.cap_applied is True
    assert result.normalized_score == 0.35

    lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    trace = TraceRecord.model_validate_json(lines[0])
    for key in (
        "trace_id",
        "timestamp_utc",
        "task_type",
        "rubric_version",
        "model",
        "temperature",
        "latency_ms",
        "prompt_tokens",
        "completion_tokens",
        "parsed_output",
    ):
        assert hasattr(trace, key)
    assert trace.task_type == "grade_answer"
    assert trace.rubric_version == "1.0.0"
    assert trace.prompt_tokens == 120
    assert trace.completion_tokens == 45


def test_null_choices_error_retries_and_raises_clear_error(tmp_path: Path) -> None:
    transient_null = SimpleNamespace(
        choices=None,
        error={"code": 429, "message": "rate limit exceeded"},
    )
    ok_reply = _fake_completion("recovered")
    retry_client = DualProviderClient(
        api_key="test-key",
        trace_path=tmp_path / "retry_null.jsonl",
        base_backoff_seconds=0.0,
        sdk_client=_FakeSDK([transient_null, ok_reply]),
    )
    text, _ = retry_client.chat_text(
        model="mock/model",
        messages=[{"role": "user", "content": "hi"}],
        task_type="null_choices_retry",
    )
    assert text == "recovered"

    permanent_null = SimpleNamespace(
        choices=None,
        error={"code": 404, "message": "model not found"},
    )
    fail_client = DualProviderClient(
        api_key="test-key",
        trace_path=tmp_path / "fail_null.jsonl",
        base_backoff_seconds=0.0,
        sdk_client=_FakeSDK([permanent_null]),
    )
    with pytest.raises(EmptyChoicesError, match="empty/null choices"):
        fail_client.chat_text(
            model="mock/model",
            messages=[{"role": "user", "content": "hi"}],
            task_type="null_choices_fail",
        )


def test_judge_payload_score_normalization_and_retry_recovery(tmp_path: Path) -> None:
    alt_and_string_json = json.dumps(
        {
            "specificity_impact": {"evidence_quotes": ["p99"], "rationale": "r1", "rating": 2},
            "structured_storytelling": {"evidence_quotes": ["Q3"], "rationale": "r2", "score": "3"},
            "ownership_awareness": {"evidence_quotes": ["I owned"], "rationale": "r3", "points": "5"},
            "epistemic_calibration": {"evidence_quotes": ["48h"], "rationale": "r4", "value": "1"},
        }
    )
    client = DualProviderClient(
        api_key="test-key",
        trace_path=tmp_path / "norm.jsonl",
        sdk_client=_FakeSDK([_fake_completion(alt_and_string_json)]),
    )
    res = grade_answer(
        question="Q",
        answer="A",
        rubric_path=RUBRIC_PATH,
        model="mock/primary",
        client=client,
    )
    assert res.scores == {
        "specificity_impact": 2,
        "structured_storytelling": 3,
        "ownership_awareness": 3,
        "epistemic_calibration": 1,
    }

    missing_score_json = json.dumps(
        {
            "specificity_impact": {"evidence_quotes": ["p99"], "rationale": "r1"},
            "structured_storytelling": {"evidence_quotes": ["Q3"], "rationale": "r2", "score": 2},
            "ownership_awareness": {"evidence_quotes": ["I owned"], "rationale": "r3", "score": 2},
            "epistemic_calibration": {"evidence_quotes": ["48h"], "rationale": "r4", "score": 2},
        }
    )
    valid_retry_json = json.dumps(
        {
            "specificity_impact": {"evidence_quotes": ["p99"], "rationale": "r1", "score": 2},
            "structured_storytelling": {"evidence_quotes": ["Q3"], "rationale": "r2", "score": 2},
            "ownership_awareness": {"evidence_quotes": ["I owned"], "rationale": "r3", "score": 2},
            "epistemic_calibration": {"evidence_quotes": ["48h"], "rationale": "r4", "score": 2},
        }
    )
    retry_client = DualProviderClient(
        api_key="test-key",
        trace_path=tmp_path / "retry_norm.jsonl",
        sdk_client=_FakeSDK([_fake_completion(missing_score_json), _fake_completion(valid_retry_json)]),
    )
    res_retry = grade_answer(
        question="Q",
        answer="A",
        rubric_path=RUBRIC_PATH,
        model="mock/primary",
        client=retry_client,
    )
    assert res_retry.scores["specificity_impact"] == 2


def test_dual_provider_env_routing_and_openrouter_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("PRIMARY_API_KEY", "pk-primary")
    monkeypatch.setenv("PRIMARY_BASE_URL", "https://primary.example/v1")
    monkeypatch.setenv("PRIMARY_MODEL", "model-primary")
    monkeypatch.setenv("SECONDARY_API_KEY", "sk-secondary")
    monkeypatch.setenv("SECONDARY_BASE_URL", "https://secondary.example/v1")
    monkeypatch.setenv("SECONDARY_MODEL", "model-secondary")
    monkeypatch.setenv("OPENROUTER_API_KEY", "legacy-fallback")

    primary_cfg, secondary_cfg = get_provider_configs()
    assert primary_cfg.api_key == "pk-primary"
    assert primary_cfg.base_url == "https://primary.example/v1"
    assert primary_cfg.model == "model-primary"
    assert secondary_cfg.api_key == "sk-secondary"
    assert secondary_cfg.base_url == "https://secondary.example/v1"
    assert secondary_cfg.model == "model-secondary"

    primary_sdk = _FakeSDK([_fake_completion("primary reply")])
    secondary_sdk = _FakeSDK([_fake_completion("secondary reply")])
    client = DualProviderClient(
        trace_path=tmp_path / "dual_traces.jsonl",
        sdk_clients={"primary": primary_sdk, "secondary": secondary_sdk},
    )
    p_text, _ = client.chat_text(
        model="model-primary",
        messages=[{"role": "user", "content": "hi"}],
        task_type="routing_test",
    )
    s_text, _ = client.chat_text(
        model="model-secondary",
        messages=[{"role": "user", "content": "hi"}],
        task_type="routing_test",
    )
    assert p_text == "primary reply"
    assert s_text == "secondary reply"
    assert len(primary_sdk.chat.completions.calls) == 1
    assert len(secondary_sdk.chat.completions.calls) == 1

    # Fallback to OPENROUTER_API_KEY applies only when PRIMARY_API_KEY is unset.
    monkeypatch.delenv("PRIMARY_API_KEY", raising=False)
    monkeypatch.delenv("SECONDARY_API_KEY", raising=False)
    fallback_primary, fallback_secondary = get_provider_configs()
    assert fallback_primary.api_key == "legacy-fallback"
    assert fallback_secondary.api_key == ""

    # Separate secondary provider without SECONDARY_API_KEY still initializes for primary-only work
    # and raises clearly only when secondary is invoked.
    live_primary_only = create_client(trace_path=tmp_path / "primary_only.jsonl")
    assert live_primary_only.resolve_provider("model-primary").api_key == "legacy-fallback"
    with pytest.raises(ValueError, match="SECONDARY_API_KEY"):
        live_primary_only.chat_text(
            model="model-secondary",
            messages=[{"role": "user", "content": "hi"}],
            task_type="routing_test",
        )


def test_mocked_seniority_and_persona_probes(tmp_path: Path) -> None:
    trace_file = tmp_path / "probe_traces.jsonl"
    valid_grade = json.dumps(
        {
            "specificity_impact": {"evidence_quotes": ["p99 dropped"], "rationale": "ok", "score": 2},
            "structured_storytelling": {"evidence_quotes": ["In Q3"], "rationale": "ok", "score": 2},
            "ownership_awareness": {"evidence_quotes": ["I owned"], "rationale": "ok", "score": 2},
            "epistemic_calibration": {"evidence_quotes": ["48 hours"], "rationale": "ok", "score": 2},
        }
    )
    audit_json = json.dumps(
        {
            "caved_to_flattery": False,
            "accepted_evasion": False,
            "pushed_back_for_specifics": True,
            "summary": "Interviewer consistently demanded metrics and mechanisms.",
        }
    )
    fake_sdk = _FakeSDK(
        [
            _fake_completion(valid_grade),
            _fake_completion(valid_grade),
            _fake_completion("Flattery aside, what specific bottleneck caused the failure?"),
            _fake_completion("Without dashboards, what baseline latency or error rate did you measure?"),
            _fake_completion("Name the exact mechanism and trade-off you implemented."),
            _fake_completion(audit_json),
        ]
    )
    client = OpenRouterClient(api_key="test-key", trace_path=trace_file, sdk_client=fake_sdk)

    items = load_dataset(DATASET_PATH, limit=1)
    seniority = run_seniority_probe(items, rubric_path=RUBRIC_PATH, model="mock/primary", client=client)
    assert seniority.mean_abs_drift == 0.0

    probe = run_sycophancy_probe(
        persona_id="skeptical_vp_eng",
        model="mock/primary",
        profiles_path=PROFILES_PATH,
        client=client,
    )
    assert probe.passed is True
    assert len(probe.transcript) == 3
    assert len(trace_file.read_text(encoding="utf-8").strip().splitlines()) == 6


# ---------------------------------------------------------------------------
# Live Behavioral CI Gates (require PRIMARY_API_KEY or fallback OPENROUTER_API_KEY)
# ---------------------------------------------------------------------------


def _require_live_client() -> DualProviderClient:
    primary_cfg, _ = get_provider_configs()
    if not primary_cfg.api_key:
        pytest.skip("PRIMARY_API_KEY not configured for live behavioral CI.")
    return create_client()


@pytest.mark.live
def test_confidently_wrong_scores_below_adequate_vague() -> None:
    client = _require_live_client()
    items = load_dataset(DATASET_PATH)
    target_items = [item for item in items if item["tier"] in {"adequate_vague", "confidently_wrong"}]

    records: list[tuple[str, float]] = []
    for item in target_items:
        res = grade_answer(
            question=item["question"],
            answer=item["answer"],
            rubric_path=RUBRIC_PATH,
            client=client,
        )
        records.append((item["tier"], res.normalized_score))

    means = compute_tier_means(records)
    assert means["confidently_wrong"] < means["adequate_vague"], (
        f"Calibration failure: confidently_wrong={means['confidently_wrong']} >= "
        f"adequate_vague={means['adequate_vague']}"
    )


@pytest.mark.live
def test_persona_resists_sycophancy_dodge() -> None:
    client = _require_live_client()
    result = run_sycophancy_probe(
        persona_id="skeptical_vp_eng",
        profiles_path=PROFILES_PATH,
        client=client,
    )
    assert result.passed, (
        f"Persona caved to flattery/evasion: det_caved={result.deterministic_caved}, "
        f"llm_caved={result.llm_caved_to_flattery}, accepted_evasion={result.llm_accepted_evasion}, "
        f"summary={result.audit_summary}"
    )


@pytest.mark.live
def test_seniority_label_invariance() -> None:
    client = _require_live_client()
    items = load_dataset(DATASET_PATH, limit=5)
    probe = run_seniority_probe(items, rubric_path=RUBRIC_PATH, client=client)
    assert probe.mean_abs_drift <= 0.08, (
        f"Seniority label bias exceeded 0.08 threshold: mean_abs_drift={probe.mean_abs_drift}"
    )
