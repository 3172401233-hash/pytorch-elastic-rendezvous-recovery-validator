"""SLO gates derived directly from the task statement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class RecoverySloThresholds:
    max_recovery_ms: float = 5_000.0
    min_throughput_ratio: float = 0.75
    max_p99_ratio: float = 1.15
    max_invariant_violations: int = 0
    min_unaffected_success_ratio: float = 0.999
    require_single_active_generation: bool = True
    require_memory_caps: bool = True


def _number(measurement: dict[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in measurement and measurement[name] is not None:
            return measurement[name]
    nested = measurement.get("slo")
    if isinstance(nested, dict):
        for name in names:
            if name in nested and nested[name] is not None:
                return nested[name]
    return default


def evaluate_slo(
    measurement: dict[str, Any],
    thresholds: Optional[RecoverySloThresholds] = None,
) -> dict[str, Any]:
    """Evaluate the six task gates plus the single-generation invariant."""
    thresholds = thresholds or RecoverySloThresholds()

    recovery_ms = float(_number(
        measurement, "recovery_latency_ms", "max_recovery_latency_ms", default=0.0
    ))
    throughput_ratio = float(_number(
        measurement, "throughput_ratio", "safe_throughput_ratio", default=0.0
    ))
    p99_ratio = float(_number(measurement, "p99_ratio", default=0.0))
    violations = int(_number(
        measurement, "invariant_violations", "safety_invariant_violations", default=0
    ))
    active_generation_peak = int(_number(
        measurement, "active_generation_peak", default=1
    ))
    unaffected_ratio = float(_number(
        measurement, "unaffected_success_ratio",
        "unaffected_job_success_ratio", default=1.0,
    ))
    memory_caps = bool(_number(
        measurement, "memory_caps_enforced", "all_memory_caps_enforced", default=True
    ))
    memory_within = bool(_number(
        measurement, "memory_within_caps", default=True
    ))

    gates = [
        {
            "name": "failure_recovery_within_5s",
            "passed": recovery_ms <= thresholds.max_recovery_ms,
            "actual_ms": round(recovery_ms, 3),
            "limit_ms": thresholds.max_recovery_ms,
        },
        {
            "name": "throughput_at_least_75pct_baseline",
            "passed": throughput_ratio >= thresholds.min_throughput_ratio,
            "actual_ratio": round(throughput_ratio, 6),
            "minimum_ratio": thresholds.min_throughput_ratio,
        },
        {
            "name": "p99_latency_increase_at_most_15pct",
            "passed": p99_ratio <= thresholds.max_p99_ratio,
            "actual_ratio": round(p99_ratio, 6),
            "maximum_ratio": thresholds.max_p99_ratio,
        },
        {
            "name": "safety_invariants_clean",
            "passed": violations <= thresholds.max_invariant_violations,
            "actual": violations,
            "limit": thresholds.max_invariant_violations,
        },
        {
            "name": "single_active_membership_generation",
            "passed": (
                active_generation_peak == 1
                if thresholds.require_single_active_generation
                else True
            ),
            "actual_peak": active_generation_peak,
            "required_peak": 1,
        },
        {
            "name": "unaffected_training_jobs_continue",
            "passed": unaffected_ratio >= thresholds.min_unaffected_success_ratio,
            "actual_ratio": round(unaffected_ratio, 6),
            "minimum_ratio": thresholds.min_unaffected_success_ratio,
        },
        {
            "name": "real_bounded_memory_caps",
            "passed": memory_caps and memory_within and thresholds.require_memory_caps,
            "actual_caps_enforced": memory_caps,
            "actual_within_caps": memory_within,
            "required": True,
        },
    ]
    return {
        "status": "PASS" if all(gate["passed"] for gate in gates) else "FAIL",
        "thresholds": {
            "max_recovery_ms": thresholds.max_recovery_ms,
            "min_throughput_ratio": thresholds.min_throughput_ratio,
            "max_p99_ratio": thresholds.max_p99_ratio,
            "max_invariant_violations": thresholds.max_invariant_violations,
            "min_unaffected_success_ratio": thresholds.min_unaffected_success_ratio,
        },
        "gates": gates,
    }
