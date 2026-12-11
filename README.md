# Caliper-eval

Behavioral evaluation and observability harness for persona-driven conversation rehearsal and evidence-first LLM-as-a-judge grading.

## Architecture: Failure Modes & Fixes

| Module | Failure Mode | Implemented Fix |
| --- | --- | --- |
| **Persona Builder** (`personas/profiles.json`, `eval_engine/persona_probe.py`) | **Fluff-to-Caricature:** Raw profile prose yields generic, inconsistent prompts. | Structured JSON schemas defining explicit `priorities`, `pushback_triggers`, `red_lines`, and an `anti_sycophancy_directive`. |
| **Rehearsal Simulator** (`eval_engine/persona_probe.py`) | **Sycophancy Drift:** Interviewers drop character and validate evasion (`"Great point!"`) when flattered. | Automated 3-turn `dodge_script` probe verified by both deterministic phrase/pushback scanning and a structured LLM sycophancy audit. |
| **Scored Breakdown** (`rubrics/conversation_v1.json`, `eval_engine/judge.py`) | **"Confidently Wrong" & Label Bias:** Standard rubrics reward polished STAR + fake metrics and shift scores across seniority titles. | Evidence-first `0-3` ordinal rubric extracting up to 2 verbatim quotes per dimension before scoring, paired with a deterministic `0.35` normalized score cap when `epistemic_calibration == 0` and Junior-vs-Principal drift checks. |

> **Modality Boundary:** Audio and vocal delivery metrics (e.g., WPM, filler words, pause cadence) belong in deterministic ASR/signal-processing code rather than an LLM judge (documented in [`rubrics/conversation_v1.json`](rubrics/conversation_v1.json)).

## Repository Layout

- `rubrics/conversation_v1.json` — `0-3` ordinal rubric (`specificity_impact`, `structured_storytelling`, `ownership_awareness`, `epistemic_calibration`) and `epistemic_calibration == 0` hard cap rule.
- `personas/profiles.json` — 3 structured interviewer/buyer personas (`skeptical_vp_eng`, `enterprise_security_buyer`, `seed_stage_founder`) and the 3-turn `dodge_script`.
- `dataset/synthetic_answers_30.json` — 30 tagged synthetic Q&A items (`"is_synthetic": true`), 6 per tier across `strong`, `adequate_vague`, `weak`, `confidently_wrong`, and `padded_empty`.
- `eval_engine/client.py` — Dual-provider OpenAI-compatible client (`DualProviderClient` / `OpenRouterClient` alias, `temperature=0`), Pydantic JSON parsing, score-field normalization/retry fallback, transient 429/503 retries, and mandatory JSONL trace logging to `results/traces.jsonl`.
- `eval_engine/judge.py` — Evidence-first `grade_answer(...)` scorer, deterministic epistemic cap, and `run_seniority_probe(...)`.
- `eval_engine/persona_probe.py` — Persona compiler and `run_sycophancy_probe(...)`.
- `eval_engine/metrics.py` — Per-tier means, `adequate_vague - confidently_wrong` separation delta, quadratically weighted Cohen's kappa (QWK), and weakest-dimension repeat consistency.
- `run_eval.py` — End-to-end CLI benchmark runner outputting `results/latest_summary.json` and `results/report.md`.
- `tests/test_behavioral_ci.py` — Offline deterministic tests and `@pytest.mark.live` behavioral CI assertions.

## Observability, Latency Trade-offs & Limitations

- **Trace Observability:** Every judge, persona turn, and sycophancy audit call appends a JSONL record (`trace_id`, `timestamp_utc`, `task_type`, `rubric_version`, `model`, `temperature`, `latency_ms`, `prompt_tokens`, `completion_tokens`, and `parsed_output`) to `results/traces.jsonl`.
- **Latency Trade-off Across Models:** In the 5-item stratified run below, `deepseek-v4.1-flash:free` completed grading calls in ~10.4–26.6s (and persona turns in ~3.0–26.1s), whereas `amazon/ergo-1.0:free` took ~118.6s–1,109.3s per grading call. Fast models suit CI gates and larger sweeps; slow reasoning models are better reserved for targeted cross-vendor spot checks.
- **Scope & Limitations:** All 30 Q&A pairs in `dataset/synthetic_answers_30.json` are synthetic (`"is_synthetic": true`), the cross-vendor report below covers a 5-item stratified subset, and scores reflect model-to-model / rubric alignment rather than multi-rater human ground truth.

## Quickstart

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Set PRIMARY_API_KEY, PRIMARY_BASE_URL, PRIMARY_MODEL and SECONDARY_API_KEY, SECONDARY_BASE_URL, SECONDARY_MODEL in .env
