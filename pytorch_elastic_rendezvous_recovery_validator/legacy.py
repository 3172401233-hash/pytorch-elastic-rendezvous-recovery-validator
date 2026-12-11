"""Naive legacy rendezvous/recovery implementation (negative control).

This deliberately models the unsafe behavior described in the task statement:
identity is the positional rank number only, the store has no generation
fencing or CAS watermark, partitioned sides both make progress, timeout
recovery spawns another worker group, and checkpoint files are published
non-atomically so a crash mid-write lets the new group resume from a mixed
model/optimizer/RNG/data state.

The scripted run feeds the same :class:`SafetyMonitor` used by the safe
cluster so the validator independently detects every pathology.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional

from .errors import ViolationCode
from .hashing import state_fingerprint
from .oracle import SafetyMonitor


LEGACY_JOB = "train-a-legacy"


class NaiveCheckpointStore:
    """Non-atomic checkpoint directory whose ``latest`` pointer is unguarded."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.dirs: dict[str, dict[str, dict[str, Any]]] = {}
        self.latest: dict[str, str] = {}
        self.commit_manifests: set[str] = set()

    def write_component(self, job_id: str, round_no: int, kind: str) -> dict[str, Any]:
        directory = f"step-{round_no}"
        payload = {
            "round": round_no,
            "kind": kind,
            "fingerprint": state_fingerprint(job_id, round_no, kind, self.seed),
        }
        self.dirs.setdefault(directory, {})[kind] = payload
        return payload

    def publish_latest_unguarded(self, job_id: str, round_no: int) -> None:
        # The legacy launcher points `latest` at the newest directory as soon as
        # it exists, with no manifest/commit marker.
        self.latest[job_id] = f"step-{round_no}"

    def load_latest(self, job_id: str) -> dict[str, Any]:
        directory = self.latest[job_id]
        files = self.dirs.get(directory, {})
        rounds = {
            kind: int(payload["round"]) if payload else None
            for kind, payload in files.items()
        }
        # Missing components are silently re-initialized (the core corruption).
        for kind in ("model", "optimizer", "rng", "data"):
            rounds.setdefault(kind, 0)
        return {"directory": directory, "files": sorted(files), "component_rounds": rounds}


@dataclass
class LegacyIncidentResult:
    seed: int
    events: list[dict[str, Any]] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)
    pathologies: dict[str, bool] = field(default_factory=dict)
    monitor: Optional[SafetyMonitor] = None

    @property
    def all_pathologies_detected(self) -> bool:
        return bool(self.pathologies) and all(self.pathologies.values())

    def violation_count(self) -> int:
        return self.monitor.violation_count() if self.monitor else 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "mode": "legacy-negative-control",
            "all_pathologies_detected": self.all_pathologies_detected,
            "pathologies": self.pathologies,
            "evidence": self.evidence,
            "invariant_violations": self.violation_count(),
            "violation_codes": dict(self.monitor.code_counts) if self.monitor else {},
            "event_count": len(self.events),
        }


def run_legacy_incident(seed: int = 81435) -> LegacyIncidentResult:
    """Execute the canonical unsafe incident and audit it."""
    monitor = SafetyMonitor()
    ckpt = NaiveCheckpointStore(seed)
    result = LegacyIncidentResult(seed=seed, monitor=monitor)
    events = result.events
    t = 0

    def emit(event: dict[str, Any]) -> None:
        event.setdefault("at_ms", t)
        events.append(event)
        monitor.observe(event)

    def advance(delta: float) -> None:
        nonlocal t
        t += delta

    job = LEGACY_JOB
    # ------------------------------------------------------------ baseline
    emit({"type": "job_started", "at_ms": 0, "job_id": job, "world_size": 8,
          "rdzv_id": "train-a"})
    for rank in range(8):
        emit({"type": "rank_joined", "at_ms": rank * 15, "job_id": job,
              "generation": 1, "rank": rank, "worker_instance_id": f"legacy-g1-r{rank}",
              "admitted": True})
    advance(120)
    emit({"type": "generation_activated", "at_ms": t, "job_id": job, "generation": 1,
          "group_id": "grp-legacy-a-g1", "members": list(range(8))})
    emit({"type": "worker_spawned", "at_ms": t, "job_id": job,
          "group_id": "grp-legacy-a-g1", "generation": 1, "ranks": list(range(8)),
          "admitted": True})

    for round_no in range(1, 61):
        advance(48)
        emit({"type": "step_completed", "at_ms": t, "job_id": job, "round": round_no,
              "generation": 1, "latency_ms": 48.0})
        if round_no in (20, 40, 60):
            rounds = {kind: round_no for kind in ("model", "optimizer", "rng", "data")}
            for kind in rounds:
                ckpt.write_component(job, round_no, kind)
            ckpt.commit_manifests.add(f"step-{round_no}")
            ckpt.publish_latest_unguarded(job, round_no)
            emit({"type": "checkpoint_committed", "at_ms": t, "job_id": job,
                  "checkpoint_id": f"legacy-ckpt-{round_no}", "generation": 1,
                  "round": round_no, "component_rounds": rounds})

    # ------------------------------------------------- elastic change + split
    advance(40)
    emit({"type": "scale_requested", "at_ms": t, "job_id": job,
          "from_world": 8, "to_world": 10, "reason": "elastic-scale-out"})
    t_part = t + 20
    t = t_part
    emit({"type": "partition_injected", "at_ms": t, "job_id": job,
          "prefix": f"rdzv/{job}/", "duration_ms": 2000,
          "isolated_client": "old-ranks-node"})

    # The store accepts conflicting session writes on both partition sides.
    emit({"type": "split_brain_session_write", "at_ms": t + 100, "job_id": job,
          "writer": "new-coordinator", "generation": 2, "accepted": True})
    emit({"type": "split_brain_session_write", "at_ms": t + 140, "job_id": job,
          "writer": "old-coordinator", "generation": 1, "accepted": True})

    # New membership forms with rank numbers 0..9 (same positional numbers).
    t_gen2 = t + 300
    emit({"type": "generation_begun", "at_ms": t_gen2, "job_id": job, "generation": 2,
          "previous_generation": 1, "target_world_size": 10,
          "group_id": "grp-legacy-a-g2"})
    for rank in range(10):
        emit({"type": "rank_joined", "at_ms": t_gen2 + rank * 20, "job_id": job,
              "generation": 2, "rank": rank,
              "worker_instance_id": f"legacy-g2-r{rank}-new-node", "admitted": True})
    t_act2 = t_gen2 + 220
    emit({"type": "generation_activated", "at_ms": t_act2, "job_id": job,
          "generation": 2, "group_id": "grp-legacy-a-g2", "members": list(range(10))})
    emit({"type": "worker_spawned", "at_ms": t_act2, "job_id": job,
          "group_id": "grp-legacy-a-g2", "generation": 2, "ranks": list(range(10)),
          "admitted": True})

    # Old ranks 0,1 on the partitioned side still attempt round 61 and wait.
    t_stale = t + 60
    for rank in (0, 1):
        emit({"type": "collective_wait_begin", "at_ms": t_stale, "job_id": job,
              "generation": 1, "rank": rank, "kind": "allreduce",
              "deadline_ms": t_stale + 600})

    # The new group completes the barrier and applies round-61 parameters.
    t_new_round = t_act2 + 60
    emit({"type": "barrier_completed", "at_ms": t_new_round, "job_id": job,
          "generation": 2, "round": 61, "ranks": list(range(10))})
    for rank in range(10):
        emit({"type": "gradient_applied", "at_ms": t_new_round + 8, "job_id": job,
              "generation": 2, "round": 61, "rank": rank, "stale": False})
    emit({"type": "step_completed", "at_ms": t_new_round + 50, "job_id": job,
          "round": 61, "generation": 2, "latency_ms": 52.0})

    # Old side hits its collective timeout and recovery spawns a SECOND group.
    t_timeout = t_stale + 600
    for rank in (0, 1):
        emit({"type": "collective_timeout", "at_ms": t_timeout, "job_id": job,
              "generation": 1, "rank": rank, "timeout_ms": 600,
              "reason": "COLLECTIVE_WAIT_TIMEOUT"})
    t_dup = t_timeout + 20
    emit({"type": "worker_spawned", "at_ms": t_dup, "job_id": job,
          "group_id": "grp-legacy-a-timeout-dup", "generation": 1,
          "ranks": list(range(8)), "admitted": True,
          "spawn_reason": "timeout-recovery"})

    # Shared non-atomic checkpoint path: new group writes model@61 first.
    t_ckpt = t_new_round + 80
    ckpt.write_component(job, 61, "model")
    ckpt.publish_latest_unguarded(job, 61)
    emit({"type": "checkpoint_component_staged", "at_ms": t_ckpt, "job_id": job,
          "checkpoint_id": "legacy-step-61", "kind": "model", "round": 61})

    # Old/duplicate group, still at round-60 state, writes optimizer@60 and
    # rng@60 into the SAME step-61 directory, then crashes before data/manifest.
    for kind, round_no in (("optimizer", 60), ("rng", 60)):
        ckpt.write_component(job, 61, kind)  # shared directory step-61
        # Correct the embedded coordinate to the writer's true round.
        ckpt.dirs["step-61"][kind]["round"] = round_no
        emit({"type": "checkpoint_component_staged", "at_ms": t_ckpt + 10,
              "job_id": job, "checkpoint_id": "legacy-step-61", "kind": kind,
              "round": round_no})
    emit({"type": "checkpoint_crash", "at_ms": t_ckpt + 20, "job_id": job,
          "checkpoint_id": "legacy-step-61", "after_kinds": ["model", "optimizer", "rng"],
          "missing": ["data", "manifest"], "crashed_worker": "old-rank-0"})
    emit({"type": "worker_exited", "at_ms": t_ckpt + 25, "job_id": job,
          "group_id": "legacy-old-checkpoint-worker", "generation": 1,
          "reason": "EXIT_DURING_CHECKPOINT"})

    # Partition heals; stale ranks reuse numbers 0,1 and rejoin the active set.
    t_heal = t_part + 2000
    emit({"type": "partition_healed", "at_ms": t_heal, "job_id": job})
    emit({"type": "store_heal_last_write_wins", "at_ms": t_heal + 10, "job_id": job,
          "winning_generation": 2, "discarded_generation": 1})
    for rank in (0, 1):
        emit({"type": "stale_rank_rejoin_accepted", "at_ms": t_heal + 40 + rank * 20,
              "job_id": job, "rank": rank, "claimed_generation": 1,
              "current_generation": 2, "worker_instance_id": f"legacy-g1-r{rank}-retry"})

    # Mixed-generation collective actually completes and stale grads are applied.
    emit({"type": "mixed_collective_completed", "at_ms": t_heal + 120, "job_id": job,
          "round": 62, "participant_generations": [1, 2],
          "participants": ["g1-r0", "g1-r1", "g2-r2..r9"]})
    for rank in (0, 1):
        emit({"type": "gradient_applied", "at_ms": t_heal + 130, "job_id": job,
              "generation": 1, "round": 62, "rank": rank, "stale": True})

    # The recovering new group trusts the half-written latest directory.
    loaded = ckpt.load_latest(job)
    emit({"type": "checkpoint_loaded", "at_ms": t_heal + 200, "job_id": job,
          "checkpoint_id": "legacy-step-61", "source": "partial-directory",
          "valid": False, "partial": True, "resumed": True,
          "component_rounds": loaded["component_rounds"], "files": loaded["files"]})
    emit({"type": "step_completed", "at_ms": t_heal + 260, "job_id": job, "round": 62,
          "generation": 2, "latency_ms": 55.0, "state_consistent": False,
          "corruption": "model@61+optimizer@60+rng@60+data@0"})

    evidence = {
        "partition_events": 1,
        "split_brain_writes": 2,
        "concurrent_generations_peak": 2,
        "concurrent_worker_groups_peak": 3,
        "same_rank_rejoins": 2,
        "mixed_generation_collectives": 1,
        "stale_collective_participants": 2,
        "stale_gradients_applied": 2,
        "duplicate_recovery_spawns": 1,
        "partial_checkpoints_loaded": 1,
        "mixed_component_checkpoints": 1,
        "loaded_component_rounds": loaded["component_rounds"],
        "corrupted_continuations": 1,
        "warmup_committed_checkpoints": 3,
        "naive_checkpoint_files": loaded["files"],
    }
    result.evidence = evidence
    result.pathologies = {
        "two_active_membership_generations": monitor.has_code(
            ViolationCode.TWO_ACTIVE_GENERATIONS
        ),
        "duplicate_training_worker_groups": monitor.has_code(
            ViolationCode.DUPLICATE_TRAINING_INSTANCE
        )
        and evidence["concurrent_worker_groups_peak"] >= 2,
        "stale_rank_same_number_rejoin": evidence["same_rank_rejoins"] >= 2
        and monitor.has_code(ViolationCode.STALE_MEMBER_ACCEPTED),
        "stale_rank_joins_collective": evidence["mixed_generation_collectives"] >= 1,
        "stale_gradient_updates_applied": monitor.has_code(
            ViolationCode.STALE_GRADIENT_APPLIED
        ),
        "partial_checkpoint_promoted": monitor.has_code(
            ViolationCode.PARTIAL_CHECKPOINT_RESUMED
        ),
        "mixed_model_optimizer_rng_data_state": monitor.has_code(
            ViolationCode.MIXED_CHECKPOINT_STATE
        ),
        "training_continues_on_corrupt_state": evidence["corrupted_continuations"] >= 1,
    }
    return result


def run_legacy_canonical(seed: int = 81435) -> LegacyIncidentResult:
    """Convenience wrapper used by scenario/tests/CLI."""
    return run_legacy_incident(seed)


def legacy_summary(seed: int = 81435) -> dict[str, Any]:
    return run_legacy_incident(seed).to_dict()


class LegacyTrainingCluster:
    """Object-oriented facade over the scripted naive negative control."""

    def __init__(self, seed: int = 81435) -> None:
        self.seed = int(seed)
        self.result: Optional[LegacyIncidentResult] = None

    def run_incident(self, seed: Optional[int] = None) -> LegacyIncidentResult:
        self.result = run_legacy_incident(self.seed if seed is None else int(seed))
        return self.result

    @property
    def pathologies(self) -> dict[str, bool]:
        return dict(self.result.pathologies) if self.result is not None else {}

    @property
    def all_pathologies_detected(self) -> bool:
        return self.result.all_pathologies_detected if self.result is not None else False
