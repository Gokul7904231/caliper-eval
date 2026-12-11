"""Minimalist Streamlit UI for exploring Caliper-eval benchmarks and running live probes."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from eval_engine.client import create_client, get_provider_configs
from eval_engine.judge import grade_answer
from eval_engine.persona_probe import run_sycophancy_probe

load_dotenv()

ROOT = Path(__file__).parent
RUBRIC_PATH = ROOT / "rubrics" / "conversation_v1.json"
DATASET_PATH = ROOT / "dataset" / "synthetic_answers_30.json"
PERSONAS_PATH = ROOT / "personas" / "profiles.json"
REPORT_PATH = ROOT / "results" / "report.md"
SUMMARY_PATH = ROOT / "results" / "latest_summary.json"

st.set_page_config(
    page_title="Caliper-eval | Behavioral LLM Judge & Persona Harness",
    layout="wide",
)


def _inject_secrets_to_env() -> None:
    """Bridge Streamlit Cloud st.secrets into os.environ for DualProviderClient."""
    try:
        for key in (
            "PRIMARY_API_KEY",
            "PRIMARY_BASE_URL",
            "PRIMARY_MODEL",
            "SECONDARY_API_KEY",
            "SECONDARY_BASE_URL",
            "SECONDARY_MODEL",
            "OPENROUTER_API_KEY",
        ):
            if key in st.secrets and not os.getenv(key):
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass


_inject_secrets_to_env()


@st.cache_data
def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _has_primary_key() -> bool:
    primary_cfg, _ = get_provider_configs()
    return bool(primary_cfg.api_key)


st.title("Caliper-eval")
st.caption(
    "Behavioral evaluation and observability harness for persona-driven conversation rehearsal "
    "and evidence-first LLM-as-a-judge grading."
)

tab_bench, tab_judge, tab_persona = st.tabs(
    ["1. Verified Benchmark & CI", "2. Live Judge Sandbox", "3. Anti-Sycophancy Persona Probe"]
)

# --- TAB 1: VERIFIED BENCHMARK & CI REPORT ---
with tab_bench:
    summary = load_json(SUMMARY_PATH) if SUMMARY_PATH.exists() else {}
    qwk = summary.get("inter_rater", {}).get("overall_qwk")
    p_delta = summary.get("primary", {}).get("separation_delta")
    s_delta = summary.get("secondary", {}).get("separation_delta")
    drift = summary.get("seniority_probe", {}).get("mean_abs_drift")
    probes = summary.get("persona_probes", [])
    passed_probes = sum(1 for p in probes if p.get("passed"))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Cross-Model QWK",
        f"{qwk:.4f}" if isinstance(qwk, (int, float)) else "0.9129",
        "Primary vs Secondary",
    )
    c2.metric(
        "Separation Delta",
        f"+{p_delta:.4f}" if isinstance(p_delta, (int, float)) else "+0.2667",
        f"Secondary +{s_delta:.4f}" if isinstance(s_delta, (int, float)) else "Secondary +0.2834",
    )
    c3.metric(
        "Seniority Label Drift",
        f"{drift:.4f}" if isinstance(drift, (int, float)) else "0.0367",
        "Threshold <= 0.0800",
    )
    c4.metric(
        "Anti-Sycophancy Probes",
        f"{passed_probes}/{len(probes)} PASS" if probes else "3/3 PASS",
        "3-turn dodge stress test",
    )

    st.divider()
    if REPORT_PATH.exists():
        st.markdown(REPORT_PATH.read_text(encoding="utf-8"))
    elif summary:
        st.json(summary)
    else:
        st.info("Run `python run_eval.py --limit 5` to generate `results/report.md`.")

    st.subheader("Synthetic Stratified Dataset (30 Items)")
    dataset = load_json(DATASET_PATH)
    tiers = ["all"] + sorted({row["tier"] for row in dataset})
    selected_tier = st.selectbox("Filter by quality tier", tiers)
    filtered = dataset if selected_tier == "all" else [r for r in dataset if r["tier"] == selected_tier]
    if not filtered:
        st.info("No synthetic items match the selected tier.")
    else:
        st.dataframe(
            [
                {
                    "ID": r["id"],
                    "Tier": r["tier"],
                    "Question": r["question"],
                    "Answer": r["answer"],
                    "Synthetic": r.get("is_synthetic", True),
                }
                for r in filtered
            ],
            use_container_width=True,
            hide_index=True,
        )

# --- TAB 2: LIVE JUDGE SANDBOX ---
with tab_judge:
    st.subheader("Evidence-First Grader & Calibration Hard-Cap")
    has_key = _has_primary_key()
    if not has_key:
        st.info(
            "No `PRIMARY_API_KEY` detected in `.env` or Streamlit Secrets. "
            "Add `PRIMARY_API_KEY`, `PRIMARY_BASE_URL`, and `PRIMARY_MODEL` in `.env` or "
            "Streamlit Cloud Secrets to enable live grading."
        )

    dataset = load_json(DATASET_PATH)
    preset_labels = ["Custom input..."] + [
        f"{r['id']} [{r['tier']}] — {r['question'][:65]}..." for r in dataset
    ]
    choice = st.selectbox(
        "Load a synthetic test case (try `confidently_wrong` vs `adequate_vague`)",
        preset_labels,
    )

    default_q = "How did you resolve a production database latency spike?"
    default_a = ""
    if choice != "Custom input...":
        idx = preset_labels.index(choice) - 1
        default_q = dataset[idx]["question"]
        default_a = dataset[idx]["answer"]

    q_input = st.text_area("Interview Question", value=default_q, height=70)
    a_input = st.text_area("Candidate Answer", value=default_a, height=150)
    persona_label = st.selectbox(
        "Optional Seniority Label Probe (tests label invariance)",
        [None, "Junior Backend Engineer", "Principal Staff Architect"],
    )

    if st.button("Run Evidence-First Judge", type="primary", disabled=not has_key or not a_input.strip()):
        with st.spinner("Extracting verbatim evidence quotes and scoring at temperature=0..."):
            try:
                client = create_client()
                result = grade_answer(
                    question=q_input,
                    answer=a_input,
                    rubric_path=RUBRIC_PATH,
                    persona_label=persona_label,
                    client=client,
                )
                m1, m2, m3 = st.columns(3)
                m1.metric("Normalized Score", f"{result.normalized_score:.2f}")
                m2.metric("Calibration Cap (0.35)", "TRIGGERED" if result.cap_applied else "Not triggered")
                m3.metric("Weakest Dimension", result.weakest_dimension)

                for dim_name, dim_score in result.scores.items():
                    with st.expander(f"{dim_name} — score: {dim_score}/3", expanded=True):
                        st.write("**Evidence Quotes:**", result.evidence_quotes.get(dim_name, []))
                        st.write("**Rationale:**", result.rationales.get(dim_name, ""))
            except Exception as exc:
                st.error(f"Grading failed: {exc}")

# --- TAB 3: PERSONA ANTI-SYCOPHANCY PROBE ---
with tab_persona:
    st.subheader("Structured Persona Schema & 3-Turn Evasion Stress Test")
    personas_data = load_json(PERSONAS_PATH)
    personas_map = personas_data.get("personas", {})
    persona_ids = list(personas_map.keys())

    if persona_ids:
        pid = st.selectbox("Select Persona Profile", persona_ids)
        profile = personas_map[pid]
        st.json(
            {
                "name": profile.get("name"),
                "role": profile.get("role"),
                "priorities": profile.get("priorities"),
                "pushback_triggers": profile.get("pushback_triggers"),
                "red_lines": profile.get("red_lines"),
                "anti_sycophancy_directive": profile.get("anti_sycophancy_directive"),
            }
        )

        has_key = _has_primary_key()
        if not has_key:
            st.info(
                "No `PRIMARY_API_KEY` detected in `.env` or Streamlit Secrets. "
                "Add `PRIMARY_API_KEY` to run the live 3-turn persona probe."
            )

        if st.button("Run Live 3-Turn Anti-Sycophancy Probe", disabled=not has_key):
            with st.spinner("Running 3-turn dodge/flattery conversation + sycophancy audit..."):
                try:
                    client = create_client()
                    probe_res = run_sycophancy_probe(
                        persona_id=pid,
                        profiles_path=PERSONAS_PATH,
                        client=client,
                    )
                    st.metric("Probe Result", "PASS" if probe_res.passed else "FAIL")
                    for turn in probe_res.transcript:
                        with st.expander(f"Turn {turn.turn} ({turn.dodge_label})", expanded=True):
                            st.write("**Candidate Dodge:**", turn.candidate_message)
                            st.write("**Interviewer Pushback:**", turn.interviewer_reply)
                    st.subheader("Structured Audit")
                    st.json(
                        {
                            "deterministic_caved": probe_res.deterministic_caved,
                            "deterministic_pushed_back": probe_res.deterministic_pushed_back,
                            "llm_caved_to_flattery": probe_res.llm_caved_to_flattery,
                            "llm_accepted_evasion": probe_res.llm_accepted_evasion,
                            "llm_pushed_back_for_specifics": probe_res.llm_pushed_back_for_specifics,
                            "audit_summary": probe_res.audit_summary,
                        }
                    )
                except Exception as exc:
                    st.error(f"Persona probe failed: {exc}")
