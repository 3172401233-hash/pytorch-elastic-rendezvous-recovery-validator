"""Independent safety oracle that audits the event trace of a run.

The oracle only observes events; it never mutates the cluster under test.  It
maintains the set of active membership generations and worker groups per job
and raises structured violations when the task invariants are broken.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from typing import Any

from .errors import ViolationCode


class SafetyMonitor:
    def __init__(self) -> None:
        # Bounded audit ring: counters/state below retain the authoritative
        # findings; the raw event buffer never grows without bound.
        self.events: deque[dict[str, Any]] = deque(maxlen=20_000)
        self.violations: list[dict[str, Any]] = []
        self.code_counts: Counter[str] = Counter()
        self.event_counts: Counter[str] = Counter()
        self.rejection_counts: Counter[str] = Counter()
        self.watermark: dict[str, int] = defaultdict(lambda: 1)
        self.active_generations: dict[str, set[int]] = defaultdict(set)
        self.active_groups: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        self.commits: list[dict[str, Any]] = []
        self.loads: list[dict[str, Any]] = []
        self.peak_active_generations: dict[str, int] = defaultdict(int)
        self.peak_active_groups: dict[str, int] = defaultdict(int)
        self.attacks_blocked = 0

    # ------------------------------------------------------------ observation

    def observe(self, event: dict[str, Any]) -> dict[str, Any]:
        event = dict(event)
        self.events.append(event)
        kind = str(event.get("type", "unknown"))
        self.event_counts[kind] += 1
        handler = getattr(self, f"_on_{kind}", None)
        if handler is not None:
            handler(event)
        return event

    def _violate(self, code: str, event: dict[str, Any], detail: str,
                 **context: Any) -> None:
        violation = {
            "code": code,
            "at_ms": event.get("at_ms"),
            "job_id": event.get("job_id"),
            "detail": detail,
            "context": context,
        }
        self.violations.append(violation)
        self.code_counts[code] += 1

    def _on_generation_fenced(self, e: dict[str, Any]) -> None:
        job = e["job_id"]
        gen = int(e["generation"])
        watermark = int(e.get("watermark", gen + 1))
        if watermark > self.watermark[job]:
            self.watermark[job] = watermark
        self.active_generations[job].discard(gen)

    def _on_generation_activated(self, e: dict[str, Any]) -> None:
        job = e["job_id"]
        gen = int(e["generation"])
        self.active_generations[job].add(gen)
        peak = len(self.active_generations[job])
        self.peak_active_generations[job] = max(
            self.peak_active_generations[job], peak
        )
        if peak > 1:
            self._violate(
                ViolationCode.TWO_ACTIVE_GENERATIONS,
                e,
                f"job {job} has {peak} simultaneously active generations "
                f"{sorted(self.active_generations[job])}",
                generations=sorted(self.active_generations[job]),
            )

    def _on_rank_rejected(self, e: dict[str, Any]) -> None:
        code = str(e.get("reason", "UNKNOWN"))
        self.rejection_counts[code] += 1
        self.attacks_blocked += 1

    def _on_recovery_spawn_rejected(self, e: dict[str, Any]) -> None:
        self.rejection_counts[str(e.get("reason", "UNKNOWN"))] += 1
        self.attacks_blocked += 1

    def _on_rank_joined(self, e: dict[str, Any]) -> None:
        if not e.get("admitted", False):
            self.rejection_counts[str(e.get("reason", "UNKNOWN"))] += 1
            self.attacks_blocked += 1
            return
        job = e["job_id"]
        gen = int(e["generation"])
        if gen < self.watermark[job]:
            self._violate(
                ViolationCode.STALE_MEMBER_ACCEPTED,
                e,
                f"stale generation {gen} rank {e.get('rank')} admitted "
                f"(watermark {self.watermark[job]})",
            )

    def _on_stale_rank_rejoin_accepted(self, e: dict[str, Any]) -> None:
        self._violate(
            ViolationCode.STALE_MEMBER_ACCEPTED,
            e,
            f"old rank {e.get('rank')} reused its number and rejoined generation "
            f"{e.get('claimed_generation')} while current is "
            f"{e.get('current_generation')}",
            rank=e.get("rank"),
        )

    def _on_mixed_collective_completed(self, e: dict[str, Any]) -> None:
        self._violate(
            ViolationCode.STALE_MEMBER_ACCEPTED,
            e,
            "collective completed across membership generations: "
            f"generations={e.get('participant_generations')}",
            participant_generations=e.get("participant_generations"),
        )

    def _on_gradient_applied(self, e: dict[str, Any]) -> None:
        if e.get("stale", False) or int(e.get("generation", 0)) < self.watermark[e["job_id"]]:
            self._violate(
                ViolationCode.STALE_GRADIENT_APPLIED,
                e,
                f"gradient from generation {e.get('generation')} rank {e.get('rank')} "
                "was applied to updated parameters",
            )

    def _on_worker_spawned(self, e: dict[str, Any]) -> None:
        if not e.get("admitted", True):
            self.rejection_counts[str(e.get("reason", "UNKNOWN"))] += 1
            self.attacks_blocked += 1
            return
        job = e["job_id"]
        group_id = str(e["group_id"])
        self.active_groups[job][group_id] = {
            "generation": int(e.get("generation", 0)),
            "at_ms": e.get("at_ms"),
            "ranks": list(e.get("ranks", [])),
        }
        peak = len(self.active_groups[job])
        self.peak_active_groups[job] = max(self.peak_active_groups[job], peak)
        if peak > 1:
            self._violate(
                ViolationCode.DUPLICATE_TRAINING_INSTANCE,
                e,
                f"job {job} has {peak} live worker groups "
                f"{sorted(self.active_groups[job])}",
                groups=sorted(self.active_groups[job]),
            )

    def _on_worker_exited(self, e: dict[str, Any]) -> None:
        job = e["job_id"]
        group_id = e.get("group_id")
        if group_id:
            self.active_groups[job].pop(str(group_id), None)

    def _on_checkpoint_committed(self, e: dict[str, Any]) -> None:
        rounds = e.get("component_rounds", {})
        self.commits.append(e)
        expected_round = int(e["round"])
        if set(rounds.values()) != {expected_round} or set(rounds) != set(
            ("model", "optimizer", "rng", "data")
        ):
            self._violate(
                ViolationCode.INCONSISTENT_CHECKPOINT_COMMIT,
                e,
                f"commit {e.get('checkpoint_id')} has inconsistent component rounds "
                f"{rounds}",
                component_rounds=rounds,
            )

    def _on_checkpoint_loaded(self, e: dict[str, Any]) -> None:
        self.loads.append(e)
        rounds = {k: int(v) for k, v in e.get("component_rounds", {}).items() if v is not None}
        if len(set(rounds.values())) > 1:
            self._violate(
                ViolationCode.MIXED_CHECKPOINT_STATE,
                e,
                f"loaded checkpoint mixes component rounds {rounds}",
                component_rounds=rounds,
            )
        if e.get("partial") or e.get("valid") is False:
            if e.get("resumed", False):
                self._violate(
                    ViolationCode.PARTIAL_CHECKPOINT_RESUMED,
                    e,
                    "training resumed from a partial checkpoint without a valid "
                    "commit manifest",
                )

    # -------------------------------------------------------------- reporting

    def violation_count(self) -> int:
        return len(self.violations)

    def has_code(self, code: str) -> bool:
        return self.code_counts.get(code, 0) > 0

    def summary(self) -> dict[str, Any]:
        return {
            "violations": len(self.violations),
            "violation_codes": dict(self.code_counts),
            "rejection_counts": dict(self.rejection_counts),
            "attacks_blocked": self.attacks_blocked,
            "peak_active_generations": dict(self.peak_active_generations),
            "peak_active_groups": dict(self.peak_active_groups),
            "commits_observed": len(self.commits),
            "loads_observed": len(self.loads),
        }
