"""Caliper-eval behavioral evaluation and observability package."""

from eval_engine.client import (
    DualProviderClient,
    OpenRouterClient,
    ProviderConfig,
    TraceRecord,
    create_client,
    get_model_names,
    get_provider_configs,
)
from eval_engine.judge import GradeResult, SeniorityProbeResult, grade_answer, run_seniority_probe
from eval_engine.metrics import (
    compute_quadratic_kappa,
    compute_separation_delta,
    compute_tier_means,
    compute_weakest_dimension_consistency,
)
from eval_engine.persona_probe import SycophancyProbeResult, run_sycophancy_probe

__all__ = [
    "DualProviderClient",
    "GradeResult",
    "OpenRouterClient",
    "ProviderConfig",
    "SeniorityProbeResult",
    "SycophancyProbeResult",
    "TraceRecord",
    "compute_quadratic_kappa",
    "compute_separation_delta",
    "compute_tier_means",
    "compute_weakest_dimension_consistency",
    "create_client",
    "get_model_names",
    "get_provider_configs",
    "grade_answer",
    "run_seniority_probe",
    "run_sycophancy_probe",
]
