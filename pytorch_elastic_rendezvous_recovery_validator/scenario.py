"""Deterministic canonical incident, pressure and acceptance orchestration."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from .bounded import CapacityExceeded, MemoryLimits
from .checkpoint import CheckpointManager
from .config_audit import audit_config
from .errors import RejectCode
from .hashing import SplitMix64
from .legacy import run_legacy_canonical
from .models import (
    GradientEnvelope,
    JobSpec,
    RankIdentity,
    WaitingWorker,
    CheckpointPointer,
    build_memory_store_set,
)
from .protocol import SafeTrainingCluster, step_stream_seed
from .slo import RecoverySloThresholds, evaluate_slo
from .timing import TIMING, StepTiming, percentile, step_latency, summarize_latencies
from .store import RendezvousStore

JOB_A = "train-a"
JOB_B = "train-b-unaffected"
INCIDENT_ROUND = 60


@dataclass
class CanonicalResult:
    seed: int
    steps: int
    passed: bool
    gates: list[dict[str, Any]]
    measurement: dict[str, Any]
    metrics: dict[str, Any]
    violations: list[dict[str, Any]]
    oracle_summary: dict[str, Any]
    rejections: dict[str, int]
    memory: dict[str, Any]
    recovery: dict[str, Any]

    @property
    def status(self) -> str:
        return "PASS" if self.passed else "FAIL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "steps": self.steps,
            "status": self.status,
            "passed": self.passed,
            "gates": self.gates,
            "measurement": self.measurement,
            "metrics": self.metrics,
            "violations": self.violations,
            "oracle_summary": self.oracle_summary,
            "rejection_counts": self.rejections,
            "memory_usage": self.memory,
            "recovery": self.recovery,
        }


def baseline_step_samples(seed: int, steps: int) -> list[float]:
    """Paired baseline critical path with the same jitter stream/topology."""
    rng = SplitMix64(step_stream_seed(seed, 0))
    samples: list[float] = []
    for round_no in range(1, steps + 1):
        world_size = 8 if round_no <= INCIDENT_ROUND else 10
        timing = step_latency(
            rng,
            world_size=world_size,
            safe=False,
            checkpoint_round=(round_no % 20 == 0),
        )
        samples.append(timing.total_ms)
    return samples


def _run_b_chunk(
    cluster: SafeTrainingCluster,
    start_round: int,
    end_round: int,
    clock: float,
    rng: SplitMix64,
) -> tuple[list[dict[str, Any]], float]:
    records: list[dict[str, Any]] = []
    for round_no in range(start_round, end_round + 1):
        record = cluster.execute_round(
            JOB_B,
            round_no,
            1,
            clock,
            rng,
            4,
            checkpoint=(round_no % 20 == 0),
        )
        records.append(record)
        clock = record["at_end_ms"]
    return records, clock


def run_canonical(seed: int = 81435, steps: int = 4_000) -> CanonicalResult:
    """Run the scripted partition/rewind incident against the safe protocol."""
    seed = int(seed)
    steps = max(120, int(steps))
    limits = MemoryLimits()
    cluster = SafeTrainingCluster(seed=seed, limits=limits)

    spec_a = JobSpec(
        job_id=JOB_A, world_size=8, seed=seed, steps=steps,
        ckpt_every=20, ckpt_keep=8, scale_to=10,
    )
    spec_b = JobSpec(
        job_id=JOB_B, world_size=4, seed=seed + 1, steps=steps,
        ckpt_every=20, ckpt_keep=8,
    )

    cluster.add_job(spec_a, at_ms=0.0, group_id="grp-train-a-g1")
    cluster.add_job(spec_b, at_ms=0.0, group_id="grp-train-b-g1")

    for rank in range(8):
        cluster.join_rank(JOB_A, 1, rank, f"a-g1-r{rank}-proc", at_ms=rank * 12)
    cluster.activate_generation(JOB_A, 1, 120.0)
    for rank in range(4):
        cluster.join_rank(JOB_B, 1, rank, f"b-g1-r{rank}-proc", at_ms=rank * 10)
    cluster.activate_generation(JOB_B, 1, 60.0)

    a_clock = 120.0
    b_clock = 60.0
    a_rng = cluster.step_rng(JOB_A, job_index=0)
    b_rng = cluster.step_rng(JOB_B, job_index=1)
    b_records: list[dict[str, Any]] = []

    # Warmup: 60 consistent rounds with committed checkpoints at 20/40/60.
    for round_no in range(1, INCIDENT_ROUND + 1):
        record_a = cluster.execute_round(
            JOB_A, round_no, 1, a_clock, a_rng, 8,
            checkpoint=(round_no % 20 == 0),
        )
        a_clock = record_a["at_end_ms"]
        b_rec, b_clock = _run_b_chunk(
            cluster, round_no, round_no, b_clock, b_rng
        )
        b_records.extend(b_rec)

    recovery_trace: dict[str, Any] = {"phases": []}

    # ------------------------------------------------------- fault injection
    t_scale = a_clock + 40.0
    cluster.record({
        "type": "scale_requested", "at_ms": t_scale, "job_id": JOB_A,
        "from_world": 8, "to_world": 10, "reason": "elastic-scale-out",
    })
    t_part = t_scale + 20.0
    cluster.store.inject_partition(
        JOB_A, t_part, TIMING.partition_duration_ms, isolated_client="stale-side"
    )
    cluster.record({
        "type": "partition_injected", "at_ms": t_part, "job_id": JOB_A,
        "prefix": f"rdzv/{JOB_A}/", "duration_ms": TIMING.partition_duration_ms,
        "isolated_client": "stale-side",
    })
    recovery_start = t_part

    stale_token_0 = cluster._current_token(JOB_A, 1, 0) or "stale-token-0"
    stale_token_1 = cluster._current_token(JOB_A, 1, 1) or "stale-token-1"
    t_stale = t_part + TIMING.stale_collective_offset_ms
    cluster.stale_collective_wait(JOB_A, 1, 0, stale_token_0, t_stale)
    cluster.stale_collective_wait(JOB_A, 1, 1, stale_token_1, t_stale)

    # Coordinator detects the partition and performs the fenced generation CAS.
    t_det = t_part + TIMING.partition_detection_ms
    cluster.record({
        "type": "partition_detected", "at_ms": t_det, "job_id": JOB_A,
        "detection_ms": TIMING.partition_detection_ms,
    })
    recovery_trace["phases"].append(
        {"name": "partition_detection", "duration_ms": TIMING.partition_detection_ms,
         "at_ms": round(t_det, 3)}
    )

    t_fence = t_det + TIMING.fence_cas_ms
    cas_result = cluster.begin_new_generation(
        JOB_A, 2, 10, "grp-train-a-g2", t_fence, client="coordinator"
    )
    if not cas_result.ok:
        raise RuntimeError(f"safe generation CAS failed: {cas_result.reason}")
    recovery_trace["phases"].append(
        {"name": "generation_fence_cas", "duration_ms": TIMING.fence_cas_ms,
         "at_ms": round(t_fence, 3)}
    )

    t_elect = t_fence + TIMING.coordinator_election_ms
    cluster.record({
        "type": "coordinator_elected", "at_ms": t_elect, "job_id": JOB_A,
        "coordinator": "coord-train-a", "election_ms": TIMING.coordinator_election_ms,
    })
    recovery_trace["phases"].append(
        {"name": "coordinator_election", "duration_ms": TIMING.coordinator_election_ms,
         "at_ms": round(t_elect, 3)}
    )

    # The stale side hits its collective timeout and tries timeout recovery.
    t_timeout = t_stale + TIMING.collective_timeout_ms
    cluster.expire_waiting(JOB_A, 1, 0, t_timeout)
    cluster.expire_waiting(JOB_A, 1, 1, t_timeout)
    cluster.request_recovery_group(
        JOB_A, 1, "grp-train-a-timeout-dup", list(range(8)), t_timeout + 20
    )
    # Restarted stale processes claim their old rank numbers in the old gen.
    cluster.join_rank(
        JOB_A, 1, 0, "a-g1-r0-restart", t_timeout + 40, client="stale-side"
    )
    cluster.join_rank(
        JOB_A, 1, 1, "a-g1-r1-restart", t_timeout + 40, client="stale-side"
    )

    # Fresh G2 membership assigns ranks 0..9 to NEW process instances.
    form_start = t_elect
    per_rank = TIMING.generation_formation_ms / 10.0
    for rank in range(10):
        cluster.join_rank(
            JOB_A, 2, rank, f"a-g2-r{rank}-fresh", form_start + rank * per_rank
        )
    t_activate2 = form_start + TIMING.generation_formation_ms
    cluster.activate_generation(JOB_A, 2, t_activate2)
    recovery_trace["phases"].append(
        {"name": "generation_formation", "duration_ms": TIMING.generation_formation_ms,
         "at_ms": round(t_activate2, 3), "members": 10}
    )

    t_restore = t_activate2 + TIMING.checkpoint_load_ms
    restored = cluster.restore_latest_checkpoint(JOB_A, t_restore)
    if restored is None or restored.round_no != INCIDENT_ROUND:
        raise RuntimeError("safe recovery must restore the round-60 committed manifest")
    recovery_trace["phases"].append(
        {"name": "checkpoint_restore_verify", "duration_ms": TIMING.checkpoint_load_ms,
         "at_ms": round(t_restore, 3), "checkpoint_id": restored.checkpoint_id}
    )

    round_61 = cluster.execute_round(
        JOB_A, 61, 2, t_restore, a_rng, 10,
        checkpoint=False, generation_switch=True,
    )
    recovery_end = round_61["at_end_ms"]
    recovery_latency = round(recovery_end - recovery_start, 3)
    recovery_trace["phases"].append(
        {"name": "first_resumed_round", "duration_ms": round_61["latency_ms"],
         "at_ms": recovery_end, "round": 61}
    )
    recovery_trace["recovery_latency_ms"] = recovery_latency
    recovery_trace["budget_ms"] = TIMING.recovery_budget_ms
    cluster.mark_recovered(JOB_A)

    # B keeps training through the A incident window.
    b_chunk_end = min(120, steps)
    b_rec, b_clock = _run_b_chunk(
        cluster, 61, b_chunk_end, b_clock, b_rng
    )
    b_records.extend(b_rec)

    # Partition heals; the old ranks retry rejoin / collectives / checkpoints.
    t_heal = t_part + TIMING.partition_duration_ms
    cluster.store.heal_partition(JOB_A, t_heal)
    cluster.record({
        "type": "partition_healed", "at_ms": t_heal, "job_id": JOB_A,
    })
    cluster.join_rank(JOB_A, 1, 0, "a-g1-r0-retry-after-heal", t_heal + 40)
    cluster.join_rank(JOB_A, 1, 1, "a-g1-r1-retry-after-heal", t_heal + 40)
    cluster.submit_gradient(JOB_A, 1, 62, 0, stale_token_0, t_heal + 120)
    cluster.submit_gradient(JOB_A, 1, 62, 1, stale_token_1, t_heal + 120)
    cluster.stale_checkpoint_attempt(JOB_A, 1, 62, t_heal + 200)

    # ------------------------------------------------------------- long tail
    a_clock = recovery_end
    for round_no in range(62, steps + 1):
        if round_no == 80:
            # A valid-generation worker crashes mid-checkpoint: its partial
            # staging must never become visible.
            crash_id = cluster.crash_checkpoint_attempt(JOB_A, 2, 80, a_clock)
            recovery_trace["crashed_staging_ids"] = recovery_trace.get(
                "crashed_staging_ids", []
            ) + [crash_id]
        record = cluster.execute_round(
            JOB_A,
            round_no,
            2,
            a_clock,
            a_rng,
            10,
            checkpoint=(round_no % 20 == 0),
        )
        a_clock = record["at_end_ms"]

    if steps > 120:
        b_rec, b_clock = _run_b_chunk(
            cluster, 121, steps, b_clock, b_rng
        )
        b_records.extend(b_rec)

    cluster.record({"type": "job_completed", "at_ms": a_clock, "job_id": JOB_A,
                    "rounds": steps})
    cluster.record({"type": "job_completed", "at_ms": b_clock, "job_id": JOB_B,
                    "rounds": steps})

    # --------------------------------------------------------------- metrics
    a_records = cluster.round_records[JOB_A]
    a_samples = [float(record["latency_ms"]) for record in a_records]
    if len(a_samples) != steps:
        raise RuntimeError(f"expected {steps} A step samples, got {len(a_samples)}")
    baseline_samples = baseline_step_samples(seed, steps)
    base_summary = summarize_latencies(baseline_samples)
    safe_summary = summarize_latencies(a_samples)

    throughput_ratio = base_summary["total_ms"] / (
        safe_summary["total_ms"] + recovery_latency
    )
    p99_ratio = safe_summary["p99_ms"] / base_summary["p99_ms"] if base_summary["p99_ms"] else 0.0

    b_success = sum(1 for record in b_records if record["gradients_matched"] == record["world_size"])
    unaffected_ratio = b_success / max(1, len(b_records))

    oracle_summary = cluster.oracle.summary()
    measurement = {
        "seed": seed,
        "steps": steps,
        "recovery_latency_ms": recovery_latency,
        "recovery_budget_ms": TIMING.recovery_budget_ms,
        "throughput_ratio": round(throughput_ratio, 6),
        "baseline_throughput_steps_per_s": round(
            steps / base_summary["total_ms"] * 1000.0, 3
        ),
        "safe_throughput_steps_per_s": round(
            steps / (safe_summary["total_ms"] + recovery_latency) * 1000.0, 3
        ),
        "baseline_total_ms": base_summary["total_ms"],
        "safe_step_total_ms": safe_summary["total_ms"],
        "baseline_p99_ms": base_summary["p99_ms"],
        "safe_p99_ms": safe_summary["p99_ms"],
        "p99_ratio": round(p99_ratio, 6),
        "baseline_mean_ms": base_summary["mean_ms"],
        "safe_mean_ms": safe_summary["mean_ms"],
        "invariant_violations": cluster.oracle.violation_count(),
        "active_generation_peak": max(
            (cluster.oracle.peak_active_generations.get(JOB_A, 1),
             cluster.oracle.peak_active_generations.get(JOB_B, 1)),
            default=1,
        ),
        "active_group_peak_a": cluster.oracle.peak_active_groups.get(JOB_A, 1),
        "unaffected_success_ratio": round(unaffected_ratio, 6),
        "unaffected_steps": len(b_records),
        "unaffected_successful": b_success,
        "memory_caps_enforced": True,
        "memory_within_caps": cluster.caps_respected(),
        "attacks_blocked": cluster.oracle.attacks_blocked,
        "rejection_counts": cluster.rejection_summary(),
    }
    slo_report = evaluate_slo(measurement, RecoverySloThresholds())
    gates = slo_report["gates"]
    passed = (
        slo_report["status"] == "PASS"
        and cluster.oracle.violation_count() == 0
        and cluster.caps_respected()
    )
    metrics = {
        "baseline_latency": base_summary,
        "safe_latency": safe_summary,
        "unaffected_job": {
            "job_id": JOB_B,
            "steps": len(b_records),
            "successful": b_success,
            "success_ratio": round(unaffected_ratio, 6),
            "p99_ms": summarize_latencies(
                [float(r["latency_ms"]) for r in b_records]
            )["p99_ms"],
        },
        "checkpoint_commits": cluster.checkpoints.commit_count,
        "checkpoint_aborts": cluster.checkpoints.abort_count,
        "timeouts": dict(cluster.timeout_totals),
        "recovery_phases": recovery_trace["phases"],
        "crashed_staging_ids": recovery_trace.get("crashed_staging_ids", []),
    }
    return CanonicalResult(
        seed=seed,
        steps=steps,
        passed=passed,
        gates=gates,
        measurement=measurement,
        metrics=metrics,
        violations=list(cluster.oracle.violations),
        oracle_summary=oracle_summary,
        rejections=cluster.rejection_summary(),
        memory=cluster.memory_usage(),
        recovery=recovery_trace,
    )


# ----------------------------------------------------------------- pressure

def _pressure_entry_check(
    store_name: str,
    store: Any,
    key_fn: Any,
    value_fn: Any,
    max_entries: int,
) -> dict[str, Any]:
    inserted = 0
    rejection: Optional[dict[str, Any]] = None
    try:
        for index in range(max_entries + 1):
            store.put(key_fn(index), value_fn(index))
            inserted += 1
    except CapacityExceeded as exc:
        rejection = {
            "kind": exc.kind,
            "limit": exc.limit,
            "current": exc.current,
            "requested": exc.requested,
            "code": RejectCode.CAPACITY_EXCEEDED,
        }
    usage = store.usage()
    within = (
        usage["entries"] <= usage["max_entries"]
        and (usage["max_bytes"] is None or usage["estimated_bytes"] <= usage["max_bytes"])
    )
    enforced = rejection is not None and within and usage["insert_rejections"] >= 1
    return {
        "store": store_name,
        "mode": "fail_closed_hard_cap",
        "production_max_entries": max_entries,
        "inserted_before_reject": inserted,
        "rejection": rejection,
        "usage": usage,
        "enforced": bool(enforced),
    }


def run_pressure(limits: Optional[MemoryLimits] = None) -> dict[str, Any]:
    """Fill every mandated store to its cap and prove the bound is real."""
    limits = limits or MemoryLimits()
    limits.validate()
    stores = build_memory_store_set(limits)
    session_store = RendezvousStore(limits)
    checkpoints = CheckpointManager(limits)

    checks: list[dict[str, Any]] = []

    checks.append(_pressure_entry_check(
        "membership_table",
        stores.membership,
        lambda i: ("pressure-job", 1, i),
        lambda i: RankIdentity(
            job_id="pressure-job", generation=1, rank=i,
            worker_instance_id=f"pressure-proc-{i}", token=f"tok-{i}",
            joined_at_ms=i, heartbeat_ms=i,
        ),
        limits.membership_entries,
    ))

    checks.append(_pressure_entry_check(
        "rendezvous_sessions",
        session_store.records,
        lambda i: f"rdzv/pressure-session-{i}/session",
        lambda i: {
            "job_id": f"pressure-job-{i}", "generation": 1,
            "fence_watermark": 1, "status": "ACTIVE",
            "group_id": f"grp-p-{i}", "updated_at_ms": i,
        },
        limits.session_entries,
    ))

    checks.append(_pressure_entry_check(
        "checkpoint_refs",
        checkpoints.refs,
        lambda i: f"latest:pressure-job-{i}",
        lambda i: CheckpointPointer(
            job_id=f"pressure-job-{i}",
            checkpoint_id=f"ckpt-pressure-{i}",
            generation=1, round_no=i, updated_at_ms=i,
        ),
        limits.checkpoint_ref_entries,
    ))

    checks.append(_pressure_entry_check(
        "pending_gradients",
        stores.pending_gradients,
        lambda i: ("pressure-job", 1, i, 0),
        lambda i: GradientEnvelope(
            job_id="pressure-job", generation=1, round_no=i, rank=0,
            worker_instance_id="pressure-proc-0", token="tok",
            tensor_ref=f"tensor-{i}", logical_bytes=16 * 1024 * 1024,
            checksum=f"checksum-{i:016x}", submitted_at_ms=i,
        ),
        limits.pending_gradient_entries,
    ))

    checks.append(_pressure_entry_check(
        "waiting_workers",
        stores.waiting_workers,
        lambda i: ("pressure-job", 1, i),
        lambda i: WaitingWorker(
            job_id="pressure-job", generation=1, rank=i, token="tok",
            kind="barrier", entered_at_ms=i, deadline_ms=i + 600,
        ),
        limits.waiting_worker_entries,
    ))

    all_enforced = all(check["enforced"] for check in checks)
    return {
        "status": "PASS" if all_enforced else "FAIL",
        "all_caps_enforced": all_enforced,
        "limits": limits.named_stores(),
        "checks": checks,
        "note": (
            "Each store is filled past its production entry cap; the store raises "
            "CapacityExceeded and never exceeds its accounted entries/bytes."
        ),
    }


# --------------------------------------------------------------- acceptance

def _aggregate_measurement(results: Sequence[CanonicalResult]) -> dict[str, Any]:
    primary = results[0].measurement
    agg = dict(primary)
    agg["seed"] = ",".join(str(result.seed) for result in results)
    agg["recovery_latency_ms"] = max(
        float(result.measurement["recovery_latency_ms"]) for result in results
    )
    agg["throughput_ratio"] = min(
        float(result.measurement["throughput_ratio"]) for result in results
    )
    agg["p99_ratio"] = max(
        float(result.measurement["p99_ratio"]) for result in results
    )
    agg["invariant_violations"] = max(
        int(result.measurement["invariant_violations"]) for result in results
    )
    agg["active_generation_peak"] = max(
        int(result.measurement["active_generation_peak"]) for result in results
    )
    agg["unaffected_success_ratio"] = min(
        float(result.measurement["unaffected_success_ratio"]) for result in results
    )
    agg["memory_within_caps"] = all(
        bool(result.measurement["memory_within_caps"]) for result in results
    )
    return agg


def run_acceptance(
    output: Optional[str | Path] = "artifacts/acceptance-report.json",
    load: int = 4_000,
    seeds: Sequence[int] = (81435,),
) -> dict[str, Any]:
    started = time.perf_counter()
    seeds = tuple(int(seed) for seed in seeds) or (81435,)
    pressure = run_pressure()
    config_report = audit_config()

    seed_results: list[dict[str, Any]] = []
    safe_results: list[CanonicalResult] = []
    legacy_summaries: list[dict[str, Any]] = []
    for seed in seeds:
        safe = run_canonical(seed=seed, steps=load)
        legacy = run_legacy_canonical(seed)
        safe_results.append(safe)
        legacy_summaries.append(legacy.to_dict())
        seed_results.append({
            "seed": seed,
            "mode": "safe",
            "status": safe.status,
            "passed": safe.passed,
            "gates": safe.gates,
            "measurement": safe.measurement,
            "metrics": safe.metrics,
            "memory_usage": safe.memory,
            "rejection_counts": safe.rejections,
            "oracle_summary": safe.oracle_summary,
            "legacy": legacy.to_dict(),
        })

    measurement = _aggregate_measurement(safe_results)
    measurement["memory_caps_enforced"] = pressure["status"] == "PASS"
    slo_report = evaluate_slo(measurement, RecoverySloThresholds())

    legacy_ok = all(item["all_pathologies_detected"] for item in legacy_summaries)
    safe_ok = all(result.passed for result in safe_results)
    overall_pass = (
        slo_report["status"] == "PASS"
        and safe_ok
        and legacy_ok
        and pressure["status"] == "PASS"
        and config_report["ok"]
    )

    primary_legacy = legacy_summaries[0]
    checks: list[dict[str, Any]] = [
        {
            "id": "canonical-safe-scenario",
            "title": "Partition/rewind incident handled by generation-fenced protocol",
            "passed": safe_ok,
            "detail": "all seeds passed every SLO and safety gate",
            "metrics": {
                "seeds": list(seeds),
                "recovery_latency_ms": measurement["recovery_latency_ms"],
                "throughput_ratio": measurement["throughput_ratio"],
                "p99_ratio": measurement["p99_ratio"],
                "invariant_violations": measurement["invariant_violations"],
            },
        },
        {
            "id": "legacy-negative-control",
            "title": "Naive implementation reproduces and oracle detects every pathology",
            "passed": legacy_ok,
            "detail": f"{sum(1 for v in primary_legacy['pathologies'].values() if v)}/"
                     f"{len(primary_legacy['pathologies'])} pathologies detected",
            "metrics": primary_legacy["evidence"],
        },
        {
            "id": "bounded-memory-stores",
            "title": "All five mandated stores enforce real entry/byte caps",
            "passed": pressure["status"] == "PASS",
            "detail": ", ".join(
                f"{check['store']}={'enforced' if check['enforced'] else 'NOT_ENFORCED'}"
                for check in pressure["checks"]
            ),
        },
        {
            "id": "hardened-config-audit",
            "title": "Reference rendezvous/checkpoint/memory configuration passes audit",
            "passed": config_report["ok"],
            "detail": f"{config_report['passed']}/{config_report['total']} audit checks passed",
        },
    ]

    report = {
        "task": "pytorch-elastic-rendezvous-recovery-validator",
        "status": "PASS" if overall_pass else "FAIL",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "seeds": list(seeds),
        "load_steps_per_seed": int(load),
        "measurement": measurement,
        "slo": slo_report,
        "gates": slo_report["gates"],
        "pressure": pressure,
        "config_audit": {
            "ok": config_report["ok"],
            "passed": config_report["passed"],
            "total": config_report["total"],
            "path": config_report.get("path"),
        },
        "legacy": {
            "all_pathologies_detected": legacy_ok,
            "pathologies": primary_legacy["pathologies"],
            "evidence": primary_legacy["evidence"],
            "violation_codes": primary_legacy["violation_codes"],
        },
        "checks": checks,
        "seed_results": seed_results,
    }

    if output is not None:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=False),
            encoding="utf-8",
        )
    return report
