"""Deterministic logical-time workload and latency model.

All durations are logical milliseconds carried by events; the simulator never
sleeps.  Baseline and safe runs draw jitter from the same seeded stream so the
SLO ratios isolate the validator protocol overhead and recovery cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .hashing import SplitMix64


@dataclass(frozen=True)
class TimingConstants:
    compute_base_ms: float = 36.0
    compute_jitter_ms: float = 6.0
    allreduce_base_ms: float = 4.5
    allreduce_jitter_ms: float = 1.5
    barrier_base_ms: float = 1.2
    barrier_jitter_ms: float = 0.6
    protocol_overhead_ms: float = 0.7
    checkpoint_capture_ms: float = 2.0
    generation_switch_ms: float = 18.0
    larger_world_allreduce_extra_ms: float = 0.4

    # Recovery phase budget (logical ms), sums to ~1.17 s, far below 5 s.
    partition_detection_ms: float = 450.0
    fence_cas_ms: float = 60.0
    coordinator_election_ms: float = 120.0
    generation_formation_ms: float = 260.0
    checkpoint_load_ms: float = 220.0
    first_round_budget_ms: float = 55.0

    collective_timeout_ms: float = 600.0
    heartbeat_lease_ms: float = 1_500.0
    partition_duration_ms: float = 2_000.0
    stale_collective_offset_ms: float = 60.0

    recovery_budget_ms: float = 5_000.0


TIMING = TimingConstants()


@dataclass
class StepTiming:
    total_ms: float
    compute_ms: float
    allreduce_ms: float
    barrier_ms: float
    protocol_ms: float
    checkpoint_capture_ms: float
    generation_switch_ms: float

    def as_dict(self) -> dict[str, float]:
        return {
            "total_ms": round(self.total_ms, 3),
            "compute_ms": round(self.compute_ms, 3),
            "allreduce_ms": round(self.allreduce_ms, 3),
            "barrier_ms": round(self.barrier_ms, 3),
            "protocol_ms": round(self.protocol_ms, 3),
            "checkpoint_capture_ms": round(self.checkpoint_capture_ms, 3),
            "generation_switch_ms": round(self.generation_switch_ms, 3),
        }


def step_latency(
    rng: SplitMix64,
    *,
    world_size: int,
    safe: bool,
    checkpoint_round: bool,
    generation_switch: bool = False,
    constants: TimingConstants = TIMING,
) -> StepTiming:
    """One training round critical path.  Draw order is fixed across runs."""
    compute_ms = constants.compute_base_ms + rng.uniform() * constants.compute_jitter_ms
    allreduce_ms = (
        constants.allreduce_base_ms
        + rng.uniform() * constants.allreduce_jitter_ms
        + (constants.larger_world_allreduce_extra_ms if world_size > 8 else 0.0)
    )
    barrier_ms = constants.barrier_base_ms + rng.uniform() * constants.barrier_jitter_ms
    protocol_ms = constants.protocol_overhead_ms if safe else 0.0
    capture_ms = constants.checkpoint_capture_ms if checkpoint_round else 0.0
    switch_ms = constants.generation_switch_ms if generation_switch else 0.0
    total = compute_ms + allreduce_ms + barrier_ms + protocol_ms + capture_ms + switch_ms
    return StepTiming(
        total_ms=total,
        compute_ms=compute_ms,
        allreduce_ms=allreduce_ms,
        barrier_ms=barrier_ms,
        protocol_ms=protocol_ms,
        checkpoint_capture_ms=capture_ms,
        generation_switch_ms=switch_ms,
    )


def percentile(sorted_values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile (p in [0, 1]); empty -> 0."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * p
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    fraction = position - low
    return float(sorted_values[low] + (sorted_values[high] - sorted_values[low]) * fraction)


def summarize_latencies(samples: Sequence[float]) -> dict[str, float]:
    ordered = sorted(samples)
    total = sum(ordered)
    return {
        "count": float(len(ordered)),
        "total_ms": round(total, 3),
        "mean_ms": round(total / len(ordered), 3) if ordered else 0.0,
        "p50_ms": round(percentile(ordered, 0.50), 3),
        "p95_ms": round(percentile(ordered, 0.95), 3),
        "p99_ms": round(percentile(ordered, 0.99), 3),
        "max_ms": round(ordered[-1], 3) if ordered else 0.0,
    }


def recovery_phase_budget(constants: TimingConstants = TIMING) -> list[tuple[str, float]]:
    """Ordered safe-recovery phases and their modeled logical durations."""
    return [
        ("partition_detection", constants.partition_detection_ms),
        ("generation_fence_cas", constants.fence_cas_ms),
        ("coordinator_election", constants.coordinator_election_ms),
        ("generation_formation", constants.generation_formation_ms),
        ("checkpoint_restore_verify", constants.checkpoint_load_ms),
        ("first_resumed_round", constants.first_round_budget_ms),
    ]


def recovery_budget_total_ms(constants: TimingConstants = TIMING) -> float:
    return sum(duration for _, duration in recovery_phase_budget(constants))
