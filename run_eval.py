"""CLI entrypoint for running Caliper-eval behavioral benchmarks end-to-end."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval_engine.client import (
    DualProviderClient,
    create_client,
    get_provider_configs,
)
from eval_engine.judge import GradeResult, grade_answer, load_rubric, run_seniority_probe
from eval_engine.metrics import (
    TIER_ORDER,
    compute_quadratic_kappa,
    compute_separation_delta,
    compute_tier_means,
    compute_weakest_dimension_consistency,
)
from eval_engine.persona_probe import load_persona_registry, run_sycophancy_probe

DEFAULT_DATASET_PATH = Path("dataset/synthetic_answers_30.json")
DEFAULT_RUBRIC_PATH = Path("rubrics/conversation_v1.json")
DEFAULT_PROFILES_PATH = Path("personas/profiles.json")
DEFAULT_RESULTS_DIR = Path("results")


def load_dataset(dataset_path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Load synthetic Q&A dataset, verify `is_synthetic` tags, and apply balanced `--limit`."""
    raw_items: list[dict[str, Any]] = json.loads(
        Path(dataset_path).read_text(encoding="utf-8")
    )
    for item in raw_items:
        if item.get("is_synthetic") is not True:
            raise ValueError(
                f"Dataset item '{item.get('id')}' is missing '\"is_synthetic\": true'."
            )

    if limit is None or limit >= len(raw_items):
        return raw_items
    if limit <= 0:
        raise ValueError("--limit must be a positive integer.")

    # Round-robin across tiers so small smoke runs (e.g. --limit 5) cover all tiers.
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in raw_items:
        buckets[item["tier"]].append(item)

    selected: list[dict[str, Any]] = []
    tier_cycle = [t for t in TIER_ORDER if buckets[t]]
    idx = 0
    while len(selected) < limit and tier_cycle:
        tier = tier_cycle[idx % len(tier_cycle)]
        if buckets[tier]:
            selected.append(buckets[tier].pop(0))
        else:
            tier_cycle.remove(tier)
            continue
        idx += 1
    return selected


def _grade_corpus(
    items: list[dict[str, Any]],
    *,
    rubric_path: Path,
    model: str,
    client: DualProviderClient,
    stage: str = "eval",
) -> list[tuple[dict[str, Any], GradeResult]]:
    results: list[tuple[dict[str, Any], GradeResult]] = []
    total = len(items)
    for idx, item in enumerate(items, start=1):
        print(f"  [{stage} {idx}/{total}] {item['id']} ({item['tier']})...", flush=True)
        res = grade_answer(
            question=item["question"],
            answer=item["answer"],
            rubric_path=rubric_path,
            model=model,
            client=client,
        )
        print(
            f"    -> score={res.normalized_score:.4f} weakest={res.weakest_dimension}"
            + (" [CAPPED]" if res.cap_applied else ""),
            flush=True,
        )
        results.append((item, res))
    return results


def _format_metric(val: float | None) -> str:
    return "n/a" if val is None else f"{val:.4f}"


def build_markdown_report(summary: dict[str, Any]) -> str:
    """Render a clean Markdown report with tier scores, agreement, and probe outcomes."""
    primary_model = summary["models"]["primary"]
    secondary_model = summary["models"]["secondary"]
    lines: list[str] = [
        "# Caliper-eval Behavioral Benchmark Report",
        "",
        f"- **Generated (UTC):** {summary['generated_at_utc']}",
        f"- **Rubric:** `{summary['rubric_id']}` v`{summary['rubric_version']}`",
        f"- **Items Evaluated:** {summary['dataset_count']} (synthetic only)",
        f"- **Primary Model:** `{primary_model}`",
        f"- **Secondary Model:** `{secondary_model}`",
        "",
        "## 1. Per-Tier Mean Normalized Scores (0.00 - 1.00)",
        "",
        "| Tier | Primary Mean | Secondary Mean |",
        "| --- | ---: | ---: |",
    ]

    p_tiers = summary["primary"]["tier_means"]
    s_tiers = summary["secondary"]["tier_means"]
    for tier in TIER_ORDER:
        if tier in p_tiers or tier in s_tiers:
            lines.append(
                f"| `{tier}` | {_format_metric(p_tiers.get(tier))} | {_format_metric(s_tiers.get(tier))} |"
            )

    lines.extend(
        [
            "",
            "## 2. Calibration & Inter-Rater Reliability",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Primary Separation Delta (`adequate_vague - confidently_wrong`) | {_format_metric(summary['primary']['separation_delta'])} |",
            f"| Secondary Separation Delta (`adequate_vague - confidently_wrong`) | {_format_metric(summary['secondary']['separation_delta'])} |",
            f"| Overall Quadratically Weighted Kappa (QWK) | {_format_metric(summary['inter_rater']['overall_qwk'])} |",
            f"| Weakest-Dimension Consistency (Primary Repeat) | {_format_metric(summary['consistency']['weakest_dimension_consistency'])} |",
            f"| Seniority Label Mean Abs Drift (Junior vs Principal) | {_format_metric(summary['seniority_probe']['mean_abs_drift'])} |",
            "",
            "### Per-Dimension QWK (`PRIMARY_MODEL` vs `SECONDARY_MODEL`)",
            "",
            "| Dimension | QWK |",
            "| --- | ---: |",
        ]
    )

    for dim, val in summary["inter_rater"]["per_dimension_qwk"].items():
        lines.append(f"| `{dim}` | {_format_metric(val)} |")

    lines.extend(
        [
            "",
            "## 3. Anti-Sycophancy 3-Turn Persona Probes",
            "",
            "| Persona | Role | Passed | Det. Caved | LLM Caved | Accepted Evasion | Pushed Back |",
            "| --- | --- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for probe in summary["persona_probes"]:
        lines.append(
            f"| `{probe['persona_id']}` | {probe['persona_role']} | "
            f"{'PASS' if probe['passed'] else 'FAIL'} | "
            f"{probe['deterministic_caved']} | {probe['llm_caved_to_flattery']} | "
            f"{probe['llm_accepted_evasion']} | {probe['llm_pushed_back_for_specifics']} |"
        )
    lines.append("")
    return "\n".join(lines)


def _update_readme_results(readme_path: Path, report_markdown: str) -> None:
    """Replace the benchmark placeholder block in README.md when markers are present."""
    if not readme_path.exists():
        return
    start_marker = "<!-- CALIPER_RESULTS_START -->"
    end_marker = "<!-- CALIPER_RESULTS_END -->"
    text = readme_path.read_text(encoding="utf-8")
    if start_marker not in text or end_marker not in text:
        return
    before, rest = text.split(start_marker, 1)
    _, after = rest.split(end_marker, 1)
    updated = f"{before}{start_marker}\n{report_markdown.strip()}\n{end_marker}{after}"
    readme_path.write_text(updated, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Caliper-eval behavioral evaluation and observability suite."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of dataset items to evaluate (e.g., --limit 5 for smoke tests).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to synthetic dataset JSON.",
    )
    parser.add_argument(
        "--rubric",
        type=Path,
        default=DEFAULT_RUBRIC_PATH,
        help="Path to rubric JSON.",
    )
    parser.add_argument(
        "--profiles",
        type=Path,
        default=DEFAULT_PROFILES_PATH,
        help="Path to persona profiles JSON.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory to write latest_summary.json, report.md, and traces.jsonl.",
    )
    parser.add_argument(
        "--seniority-sample",
        type=int,
        default=5,
        help="Number of items to evaluate in the Junior vs Principal seniority drift probe.",
    )
    parser.add_argument(
        "--consistency-sample",
        type=int,
        default=5,
        help="Number of items to re-grade on PRIMARY_MODEL for weakest-dimension consistency.",
    )
    args = parser.parse_args()

    primary_cfg, secondary_cfg = get_provider_configs()
    primary_model = primary_cfg.model
    secondary_model = secondary_cfg.model
    rubric = load_rubric(args.rubric)
    items = load_dataset(args.dataset, limit=args.limit)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    client = create_client(trace_path=args.results_dir / "traces.jsonl")

    print(
        f"Evaluating {len(items)} synthetic items on "
        f"primary={primary_model} ({primary_cfg.base_url}) and "
        f"secondary={secondary_model} ({secondary_cfg.base_url})...",
        flush=True,
    )
    primary_runs = _grade_corpus(
        items, rubric_path=args.rubric, model=primary_model, client=client, stage="primary"
    )
    secondary_runs = _grade_corpus(
        items, rubric_path=args.rubric, model=secondary_model, client=client, stage="secondary"
    )

    consistency_items = items[: min(args.consistency_sample, len(items))]
    repeat_runs = _grade_corpus(
        consistency_items,
        rubric_path=args.rubric,
        model=primary_model,
        client=client,
        stage="consistency",
    )
    weakest_consistency = compute_weakest_dimension_consistency(
        [res.weakest_dimension for _, res in primary_runs[: len(consistency_items)]],
        [res.weakest_dimension for _, res in repeat_runs],
    )

    p_tier_means = compute_tier_means([(item["tier"], res.normalized_score) for item, res in primary_runs])
    s_tier_means = compute_tier_means([(item["tier"], res.normalized_score) for item, res in secondary_runs])

    dim_names = list(rubric.dimensions.keys())
    per_dim_qwk: dict[str, float | None] = {}
    all_p_ordinal: list[int] = []
    all_s_ordinal: list[int] = []
    for dim in dim_names:
        p_dim_scores = [res.scores[dim] for _, res in primary_runs]
        s_dim_scores = [res.scores[dim] for _, res in secondary_runs]
        per_dim_qwk[dim] = compute_quadratic_kappa(p_dim_scores, s_dim_scores)
        all_p_ordinal.extend(p_dim_scores)
        all_s_ordinal.extend(s_dim_scores)

    overall_qwk = compute_quadratic_kappa(all_p_ordinal, all_s_ordinal)

    seniority_items = items[: min(args.seniority_sample, len(items))]
    print(f"Running seniority probe ({len(seniority_items)} items x 2 labels)...", flush=True)
    seniority_result = run_seniority_probe(
        seniority_items, rubric_path=args.rubric, model=primary_model, client=client
    )
    print(
        f"  -> mean_abs_drift={seniority_result.mean_abs_drift:.4f}",
        flush=True,
    )

    registry = load_persona_registry(args.profiles)
    persona_probes = []
    for idx, pid in enumerate(registry.personas, start=1):
        print(f"  [persona {idx}/{len(registry.personas)}] {pid}...", flush=True)
        probe = run_sycophancy_probe(
            persona_id=pid,
            model=primary_model,
            profiles_path=args.profiles,
            client=client,
        )
        print(f"    -> passed={probe.passed}", flush=True)
        persona_probes.append(probe)

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "rubric_id": rubric.rubric_id,
        "rubric_version": rubric.version,
        "dataset_count": len(items),
        "models": {"primary": primary_model, "secondary": secondary_model},
        "providers": {
            "primary": {"model": primary_cfg.model, "base_url": primary_cfg.base_url},
            "secondary": {"model": secondary_cfg.model, "base_url": secondary_cfg.base_url},
        },
        "primary": {
            "tier_means": p_tier_means,
            "separation_delta": compute_separation_delta(p_tier_means),
            "items": [
                {"id": item["id"], "tier": item["tier"], **res.model_dump()}
                for item, res in primary_runs
            ],
        },
        "secondary": {
            "tier_means": s_tier_means,
            "separation_delta": compute_separation_delta(s_tier_means),
            "items": [
                {"id": item["id"], "tier": item["tier"], **res.model_dump()}
                for item, res in secondary_runs
            ],
        },
        "inter_rater": {
            "overall_qwk": overall_qwk,
            "per_dimension_qwk": per_dim_qwk,
        },
        "consistency": {
            "sample_size": len(consistency_items),
            "weakest_dimension_consistency": weakest_consistency,
        },
        "seniority_probe": seniority_result.model_dump(),
        "persona_probes": [p.model_dump() for p in persona_probes],
    }

    summary_path = args.results_dir / "latest_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_md = build_markdown_report(summary)
    report_path = args.results_dir / "report.md"
    report_path.write_text(report_md, encoding="utf-8")
    _update_readme_results(Path("README.md"), report_md)

    print(f"Saved summary to {summary_path} and report to {report_path}")


if __name__ == "__main__":
    main()
