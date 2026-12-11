"""Safe reference protocol: one fenced generation per job at a time.

The cluster is an in-process deterministic state machine.  It combines:

* a monotonic generation fence watermark backed by CAS on the rendezvous
  session;
* rank identities that include the generation and a per-process token (the
  positional rank number is never identity);
* bounded pending-gradient and waiting-worker stores drained every round;
* atomic four-component checkpoint commits;
* coordinator single-flight recovery that rejects stale duplicate groups.

The scenario script drives a concrete partition/rewind incident against these
primitives; the independent :class:`~pytorch_elastic_rendezvous_recovery_validator.oracle.SafetyMonitor`
audits the emitted event stream.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Optional

from .bounded import BoundedMap, MemoryLimits
from .checkpoint import CheckpointManager
from .errors import RejectCode
from .hashing import SplitMix64, canonical_json, state_fingerprint
from .models import (
    COMPONENT_KINDS,
    CheckpointComponentKind,
    JobRuntime,
    JobSpec,
    JobStatus,
    GenerationStatus,
    RankIdentity,
    RendezvousSession,
    WorkerState,
    build_memory_store_set,
)
from .oracle import SafetyMonitor
from .store import RendezvousStore
from .timing import TIMING, StepTiming, step_latency


def step_stream_seed(seed: int, job_index: int = 0) -> int:
    return (int(seed) * 0x9E3779B97F4A7C15 + job_index * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF


COMPONENT_LOGICAL_BYTES = {
    "model": 64 * 1024 * 1024,
    "optimizer": 64 * 1024 * 1024,
    "rng": 256 * 1024,
    "data": 4 * 1024 * 1024,
}


class SafeTrainingCluster:
    """The correct rendezvous/recovery reference implementation."""

    def __init__(self, seed: int = 81435, limits: Optional[MemoryLimits] = None) -> None:
        self.seed = int(seed)
        self.limits = limits or MemoryLimits()
        self.limits.validate()
        self.stores = build_memory_store_set(self.limits)
        self.store = RendezvousStore(self.limits)
        self.checkpoints = CheckpointManager(self.limits)
        self.oracle = SafetyMonitor()
        self.jobs: dict[str, JobRuntime] = {}
        self.sessions = BoundedMap(
            "rendezvous_session_index",
            self.limits.session_entries,
            self.limits.session_bytes,
            entry_size=lambda key, value: value.memory_size() + len(repr(key)),
            evict_on_full=True,
        )
        self.session_versions: dict[str, int] = {}
        self.round_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.restored_round: dict[str, int] = {}
        self.rejection_totals: Counter[str] = Counter()
        self.timeout_totals: Counter[str] = Counter()
        self.rng = SplitMix64(self.seed ^ 0x5EED_1234)
        self._step_rng: dict[str, SplitMix64] = {}

    # ------------------------------------------------------------- event bus

    def record(self, event: dict[str, Any]) -> dict[str, Any]:
        return self.oracle.observe(event)

    def step_rng(self, job_id: str, job_index: int = 0) -> SplitMix64:
        if job_id not in self._step_rng:
            self._step_rng[job_id] = SplitMix64(step_stream_seed(self.seed, job_index))
        return self._step_rng[job_id]

    def _reject(self, code: str, at_ms: float, job_id: str, **fields: Any) -> dict[str, Any]:
        self.rejection_totals[code] += 1
        event = {
            "type": "rank_rejected",
            "at_ms": round(float(at_ms), 3),
            "job_id": job_id,
            "reason": code,
            "code": code,
            **fields,
        }
        return self.record(event)

    def _mint_token(self, job_id: str, generation: int, rank: int, instance_id: str) -> str:
        nonce = self.rng.next_u64()
        return f"fence-{job_id}-g{generation}-r{rank}-{instance_id}-{nonce:016x}"

    # ------------------------------------------------------------------ jobs

    def add_job(self, spec: JobSpec, at_ms: float, group_id: Optional[str] = None) -> JobRuntime:
        rt = JobRuntime(spec=spec, created_at_ms=at_ms)
        self.jobs[spec.job_id] = rt
        initial_group = group_id or f"grp-{spec.job_id}-g1"
        value = {
            "job_id": spec.job_id,
            "generation": 1,
            "fence_watermark": 1,
            "status": GenerationStatus.FORMING.value,
            "target_world_size": spec.world_size,
            "group_id": initial_group,
            "created_at_ms": at_ms,
        }
        record = self.store.put(
            RendezvousStore.session_key(spec.job_id), value, at_ms, owner="coordinator"
        )
        self.session_versions[spec.job_id] = record.version
        self.sessions[(spec.job_id, 1)] = RendezvousSession(
            job_id=spec.job_id,
            generation=1,
            session_id=f"rdzv-{spec.job_id}-g1",
            target_world_size=spec.world_size,
            coordinator_instance=f"coord-{spec.job_id}",
            created_at_ms=at_ms,
            status=GenerationStatus.FORMING,
            group_id=initial_group,
        )
        self.sessions.pinned.add((spec.job_id, 1))
        self.record(
            {
                "type": "job_started",
                "at_ms": at_ms,
                "job_id": spec.job_id,
                "world_size": spec.world_size,
                "seed": spec.seed,
            }
        )
        return rt

    # ------------------------------------------------------------- membership

    def join_rank(
        self,
        job_id: str,
        generation: int,
        rank: int,
        instance_id: str,
        at_ms: float,
        client: str = "coordinator",
    ) -> Optional[RankIdentity]:
        rt = self.jobs[job_id]
        if generation < rt.fence_watermark:
            self._reject(
                RejectCode.STALE_GENERATION_FENCED,
                at_ms,
                job_id,
                generation_claimed=generation,
                fence_watermark=rt.fence_watermark,
                rank=rank,
                worker_instance_id=instance_id,
                client=client,
            )
            self.record(
                {
                    "type": "rank_joined",
                    "at_ms": at_ms,
                    "job_id": job_id,
                    "generation": generation,
                    "rank": rank,
                    "worker_instance_id": instance_id,
                    "admitted": False,
                    "reason": RejectCode.STALE_GENERATION_FENCED,
                }
            )
            return None

        key = (job_id, generation, rank)
        existing = self.stores.membership.get(key)
        if existing is not None and existing.worker_instance_id != instance_id:
            self._reject(
                RejectCode.RANK_SLOT_TAKEN,
                at_ms,
                job_id,
                generation_claimed=generation,
                rank=rank,
                worker_instance_id=instance_id,
                existing_instance=existing.worker_instance_id,
            )
            return None

        if existing is not None:
            identity = existing
            identity.heartbeat_ms = at_ms
            identity.state = WorkerState.READY
        else:
            token = self._mint_token(job_id, generation, rank, instance_id)
            identity = RankIdentity(
                job_id=job_id,
                generation=generation,
                rank=rank,
                worker_instance_id=instance_id,
                token=token,
                joined_at_ms=at_ms,
                heartbeat_ms=at_ms,
                state=WorkerState.JOINING,
            )
            self.stores.membership.put(key, identity)
            session = self.sessions[(job_id, generation)]
            if rank not in session.member_ranks:
                session.member_ranks.append(rank)
                session.member_ranks.sort()
            session.tokens[rank] = token
        identity.state = WorkerState.READY
        self.record(
            {
                "type": "rank_joined",
                "at_ms": at_ms,
                "job_id": job_id,
                "generation": generation,
                "rank": rank,
                "worker_instance_id": instance_id,
                "admitted": True,
                "token": identity.token,
            }
        )
        return identity

    def activate_generation(self, job_id: str, generation: int, at_ms: float) -> RendezvousSession:
        rt = self.jobs[job_id]
        session = self.sessions[(job_id, generation)]
        session.status = GenerationStatus.ACTIVE
        session.activated_at_ms = at_ms
        rt.current_generation = generation
        rt.status = JobStatus.RUNNING
        self.record(
            {
                "type": "generation_activated",
                "at_ms": at_ms,
                "job_id": job_id,
                "generation": generation,
                "target_world_size": session.target_world_size,
                "members": list(session.member_ranks),
                "group_id": session.group_id,
            }
        )
        self.record(
            {
                "type": "worker_spawned",
                "at_ms": at_ms,
                "job_id": job_id,
                "group_id": session.group_id,
                "generation": generation,
                "ranks": list(session.member_ranks),
                "admitted": True,
            }
        )
        return session

    def begin_new_generation(
        self,
        job_id: str,
        new_generation: int,
        target_world_size: int,
        new_group_id: str,
        at_ms: float,
        client: str = "coordinator",
    ) -> Any:
        """Coordinator single-flight generation bump via store CAS."""
        rt = self.jobs[job_id]
        old_generation = rt.current_generation
        key = RendezvousStore.session_key(job_id)
        value = {
            "job_id": job_id,
            "generation": new_generation,
            "fence_watermark": new_generation,
            "status": GenerationStatus.FORMING.value,
            "target_world_size": target_world_size,
            "group_id": new_group_id,
            "updated_at_ms": at_ms,
        }
        result = self.store.cas(
            key,
            self.session_versions[job_id],
            value,
            at_ms,
            client=client,
            owner=f"coordinator-g{new_generation}",
        )
        if not result.ok:
            self.rejection_totals[RejectCode.STORE_CAS_CONFLICT] += 1
            self.record(
                {
                    "type": "generation_bump_rejected",
                    "at_ms": at_ms,
                    "job_id": job_id,
                    "reason": result.reason,
                    "cas_version": result.version,
                }
            )
            return result

        self.session_versions[job_id] = result.version
        rt.current_generation = new_generation
        rt.fence_watermark = new_generation
        rt.status = JobStatus.SCALING
        rt.active_group_id = new_group_id
        rt.recovery_in_flight = True
        rt.recovery_owner = "coordinator"
        self.sessions[(job_id, new_generation)] = RendezvousSession(
            job_id=job_id,
            generation=new_generation,
            session_id=f"rdzv-{job_id}-g{new_generation}",
            target_world_size=target_world_size,
            coordinator_instance=f"coord-{job_id}",
            created_at_ms=at_ms,
            status=GenerationStatus.FORMING,
            group_id=new_group_id,
        )
        self.sessions.pinned.discard((job_id, old_generation))
        self.sessions.pinned.add((job_id, new_generation))
        self.record(
            {
                "type": "generation_begun",
                "at_ms": at_ms,
                "job_id": job_id,
                "generation": new_generation,
                "previous_generation": old_generation,
                "target_world_size": target_world_size,
                "group_id": new_group_id,
            }
        )
        self.record(
            {
                "type": "generation_fenced",
                "at_ms": at_ms,
                "job_id": job_id,
                "generation": old_generation,
                "watermark": new_generation,
            }
        )
        for (member_job, member_gen, rank), identity in list(self.stores.membership.items()):
            if member_job == job_id and member_gen == old_generation:
                identity.state = WorkerState.FENCED
                self.stores.membership.put((member_job, member_gen, rank), identity)
        old_session = self.sessions.get((job_id, old_generation))
        old_group = old_session.group_id if old_session is not None else f"grp-{job_id}-g{old_generation}"
        self.record(
            {
                "type": "worker_exited",
                "at_ms": at_ms,
                "job_id": job_id,
                "group_id": old_group,
                "generation": old_generation,
                "reason": "FENCED_BY_NEW_GENERATION",
            }
        )
        return result

    def mark_recovered(self, job_id: str) -> None:
        rt = self.jobs[job_id]
        rt.recovery_in_flight = False
        rt.status = JobStatus.RUNNING

    # ------------------------------------------------------- collective path

    def stale_collective_wait(
        self,
        job_id: str,
        generation: int,
        rank: int,
        token: str,
        at_ms: float,
        timeout_ms: float = TIMING.collective_timeout_ms,
        kind: str = "collective",
    ) -> Any:
        from .models import WaitingWorker

        deadline = at_ms + timeout_ms
        waiter = WaitingWorker(
            job_id=job_id,
            generation=generation,
            rank=rank,
            token=token,
            kind=kind,
            entered_at_ms=at_ms,
            deadline_ms=deadline,
        )
        self.stores.waiting_workers.put(waiter.key, waiter)
        self.record(
            {
                "type": "collective_wait_begin",
                "at_ms": at_ms,
                "job_id": job_id,
                "generation": generation,
                "rank": rank,
                "kind": kind,
                "deadline_ms": round(deadline, 3),
            }
        )
        return waiter

    def expire_waiting(self, job_id: str, generation: int, rank: int, at_ms: float) -> bool:
        key = (job_id, generation, rank)
        waiter = self.stores.waiting_workers.get(key)
        if waiter is None:
            return False
        self.stores.waiting_workers.delete(key)
        self.timeout_totals[RejectCode.COLLECTIVE_WAIT_TIMEOUT] += 1
        self.record(
            {
                "type": "collective_timeout",
                "at_ms": at_ms,
                "job_id": job_id,
                "generation": generation,
                "rank": rank,
                "timeout_ms": round(at_ms - waiter.entered_at_ms, 3),
                "reason": RejectCode.COLLECTIVE_WAIT_TIMEOUT,
            }
        )
        return True

    def request_recovery_group(
        self,
        job_id: str,
        claimed_generation: int,
        group_id: str,
        ranks: list[int],
        at_ms: float,
        requester: str = "worker-timeout-runtime",
    ) -> bool:
        """Worker-side timeout recovery must never spawn a second valid group."""
        rt = self.jobs[job_id]
        if claimed_generation < rt.fence_watermark:
            code = RejectCode.DUPLICATE_WORKER_GROUP
        elif rt.recovery_in_flight:
            code = RejectCode.SINGLE_FLIGHT_BUSY
        else:
            code = RejectCode.DUPLICATE_WORKER_GROUP
        self.rejection_totals[code] += 1
        self.record(
            {
                "type": "recovery_spawn_rejected",
                "at_ms": at_ms,
                "job_id": job_id,
                "reason": code,
                "requester": requester,
                "claimed_generation": claimed_generation,
                "fence_watermark": rt.fence_watermark,
                "requested_group_id": group_id,
                "ranks": list(ranks),
            }
        )
        return False

    def submit_gradient(
        self,
        job_id: str,
        generation: int,
        round_no: int,
        rank: int,
        token: str,
        at_ms: float,
    ) -> Optional[Any]:
        from .models import GradientEnvelope

        rt = self.jobs[job_id]
        if generation < rt.fence_watermark or token != self._current_token(job_id, generation, rank):
            code = (
                RejectCode.GRADIENT_STALE_FENCE
                if generation < rt.fence_watermark
                else RejectCode.STALE_TOKEN
            )
            self.rejection_totals[code] += 1
            self.record(
                {
                    "type": "gradient_submitted",
                    "at_ms": at_ms,
                    "job_id": job_id,
                    "generation": generation,
                    "round": round_no,
                    "rank": rank,
                    "accepted": False,
                    "reason": code,
                }
            )
            return None
        if (job_id, generation, rank) not in self.stores.membership:
            self.rejection_totals[RejectCode.GRADIENT_MEMBER_UNKNOWN] += 1
            return None
        tensor_ref = f"tensor:{job_id}:g{generation}:r{round_no}:{rank}"
        checksum = state_fingerprint(job_id, round_no, f"grad-{rank}", self.seed)
        envelope = GradientEnvelope(
            job_id=job_id,
            generation=generation,
            round_no=round_no,
            rank=rank,
            worker_instance_id=self.stores.membership[(job_id, generation, rank)].worker_instance_id,
            token=token,
            tensor_ref=tensor_ref,
            logical_bytes=16 * 1024 * 1024,
            checksum=checksum,
            submitted_at_ms=at_ms,
        )
        self.stores.pending_gradients.put(envelope.key, envelope)
        self.record(
            {
                "type": "gradient_submitted",
                "at_ms": at_ms,
                "job_id": job_id,
                "generation": generation,
                "round": round_no,
                "rank": rank,
                "accepted": True,
                "tensor_ref": tensor_ref,
            }
        )
        return envelope

    def _current_token(self, job_id: str, generation: int, rank: int) -> Optional[str]:
        identity = self.stores.membership.get((job_id, generation, rank))
        return identity.token if identity is not None else None

    def execute_round(
        self,
        job_id: str,
        round_no: int,
        generation: int,
        at_start_ms: float,
        rng: SplitMix64,
        world_size: int,
        *,
        checkpoint: bool = False,
        generation_switch: bool = False,
    ) -> dict[str, Any]:
        timing = step_latency(
            rng,
            world_size=world_size,
            safe=True,
            checkpoint_round=checkpoint,
            generation_switch=generation_switch,
        )
        ranks = list(range(world_size))

        for rank in ranks:
            token = self._current_token(job_id, generation, rank) or f"missing-{rank}"
            self.stale_collective_wait(
                job_id, generation, rank, token, at_start_ms,
                timeout_ms=max(timing.barrier_ms, 1.0), kind="barrier",
            )
        self.record(
            {
                "type": "barrier_completed",
                "at_ms": round(at_start_ms + timing.barrier_ms, 3),
                "job_id": job_id,
                "generation": generation,
                "round": round_no,
                "wait_ms": round(timing.barrier_ms, 3),
                "ranks": ranks,
            }
        )
        for rank in ranks:
            token = self._current_token(job_id, generation, rank) or ""
            self.submit_gradient(job_id, generation, round_no, rank, token, at_start_ms)

        matched = 0
        for rank in ranks:
            key = (job_id, generation, round_no, rank)
            envelope = self.stores.pending_gradients.get(key)
            if envelope is None:
                continue
            envelope.accepted = True
            self.record(
                {
                    "type": "gradient_applied",
                    "at_ms": round(at_start_ms + timing.allreduce_ms, 3),
                    "job_id": job_id,
                    "generation": generation,
                    "round": round_no,
                    "rank": rank,
                    "stale": False,
                }
            )
            self.stores.pending_gradients.delete(key)
            matched += 1

        for rank in ranks:
            self.stores.waiting_workers.delete((job_id, generation, rank))

        end_ms = round(at_start_ms + timing.total_ms, 3)
        record = {
            "round": round_no,
            "at_start_ms": round(at_start_ms, 3),
            "at_end_ms": end_ms,
            "generation": generation,
            "world_size": world_size,
            "timing": timing.as_dict(),
            "latency_ms": round(timing.total_ms, 3),
            "gradients_matched": matched,
        }
        self.round_records[job_id].append(record)
        self.record(
            {
                "type": "step_completed",
                "at_ms": end_ms,
                "job_id": job_id,
                "round": round_no,
                "generation": generation,
                "latency_ms": round(timing.total_ms, 3),
                "world_size": world_size,
            }
        )
        rt = self.jobs[job_id]
        rt.steps_committed = round_no
        if checkpoint:
            self.commit_round_checkpoint(job_id, round_no, generation, end_ms)
        return record

    # ------------------------------------------------------------ checkpoints

    @staticmethod
    def data_cursor(round_no: int, batch_size: int = 64, samples_per_epoch: int = 1024) -> dict[str, Any]:
        seen = int(round_no) * batch_size
        return {
            "epoch": seen // samples_per_epoch,
            "batch_in_epoch": (seen % samples_per_epoch) // batch_size,
            "samples_seen": seen,
            "batch_size": batch_size,
        }

    def commit_round_checkpoint(
        self, job_id: str, round_no: int, generation: int, at_ms: float
    ) -> Any:
        area = self.checkpoints.begin_staging(job_id, generation, round_no, at_ms)
        self.record(
            {
                "type": "checkpoint_staging_started",
                "at_ms": at_ms,
                "job_id": job_id,
                "checkpoint_id": area.checkpoint_id,
                "generation": generation,
                "round": round_no,
            }
        )
        for kind in COMPONENT_KINDS:
            fingerprint = state_fingerprint(job_id, round_no, kind, self.seed)
            payload = canonical_json(
                {"job": job_id, "round": round_no, "kind": kind, "fingerprint": fingerprint}
            )
            ref = self.checkpoints.stage_component(
                area,
                kind,
                round_no,
                generation,
                payload,
                logical_bytes=COMPONENT_LOGICAL_BYTES[kind],
            )
            self.record(
                {
                    "type": "checkpoint_component_staged",
                    "at_ms": at_ms,
                    "job_id": job_id,
                    "checkpoint_id": area.checkpoint_id,
                    "kind": kind,
                    "round": round_no,
                    "checksum": ref.checksum,
                    "logical_bytes": ref.logical_bytes,
                }
            )
        manifest = self.checkpoints.commit(
            area,
            self.data_cursor(round_no),
            at_ms,
            keep_versions=self.jobs[job_id].spec.ckpt_keep,
        )
        self.jobs[job_id].last_checkpoint_id = manifest.checkpoint_id
        self.record(
            {
                "type": "checkpoint_committed",
                "at_ms": at_ms,
                "job_id": job_id,
                "checkpoint_id": manifest.checkpoint_id,
                "generation": generation,
                "round": round_no,
                "component_rounds": manifest.component_rounds(),
                "commit_checksum": manifest.commit_checksum,
            }
        )
        return manifest

    def crash_checkpoint_attempt(
        self, job_id: str, generation: int, round_no: int, at_ms: float
    ) -> str:
        """Stage three components then die before data + manifest commit."""
        area = self.checkpoints.begin_staging(job_id, generation, round_no, at_ms)
        after: list[str] = []
        for kind in (CheckpointComponentKind.MODEL.value,
                     CheckpointComponentKind.OPTIMIZER.value,
                     CheckpointComponentKind.RNG.value):
            payload = canonical_json(
                {"fingerprint": state_fingerprint(job_id, round_no, kind, self.seed)}
            )
            ref = self.checkpoints.stage_component(area, kind, round_no, generation, payload)
            after.append(kind)
            self.record(
                {
                    "type": "checkpoint_component_staged",
                    "at_ms": at_ms,
                    "job_id": job_id,
                    "checkpoint_id": area.checkpoint_id,
                    "kind": kind,
                    "round": round_no,
                    "checksum": ref.checksum,
                }
            )
        self.record(
            {
                "type": "checkpoint_crash",
                "at_ms": at_ms,
                "job_id": job_id,
                "checkpoint_id": area.checkpoint_id,
                "after_kinds": after,
                "missing": ["data"],
            }
        )
        self.checkpoints.abort_staging(area.checkpoint_id)
        return area.checkpoint_id

    def stale_checkpoint_attempt(
        self, job_id: str, generation: int, round_no: int, at_ms: float
    ) -> Optional[str]:
        rt = self.jobs[job_id]
        if generation < rt.fence_watermark:
            code = RejectCode.STALE_GENERATION_FENCED
            self.rejection_totals[code] += 1
            self.record(
                {
                    "type": "checkpoint_rejected",
                    "at_ms": at_ms,
                    "job_id": job_id,
                    "reason": code,
                    "claimed_generation": generation,
                    "round": round_no,
                }
            )
            return None
        return self.crash_checkpoint_attempt(job_id, generation, round_no, at_ms)

    def restore_latest_checkpoint(self, job_id: str, at_ms: float) -> Optional[Any]:
        manifest = self.checkpoints.load_latest(job_id)
        if manifest is None:
            return None
        self.restored_round[job_id] = manifest.round_no
        self.record(
            {
                "type": "checkpoint_loaded",
                "at_ms": at_ms,
                "job_id": job_id,
                "checkpoint_id": manifest.checkpoint_id,
                "source": "committed",
                "valid": True,
                "partial": False,
                "resumed": True,
                "generation": manifest.generation,
                "round": manifest.round_no,
                "component_rounds": manifest.component_rounds(),
            }
        )
        return manifest

    # -------------------------------------------------------------- reporting

    def memory_usage(self) -> dict[str, Any]:
        usage = {
            "membership_table": self.stores.membership.usage(),
            "rendezvous_sessions": self.store.records.usage(),
            "rendezvous_session_index": self.sessions.usage(),
            "checkpoint_refs": self.checkpoints.refs.usage(),
            "pending_gradients": self.stores.pending_gradients.usage(),
            "waiting_workers": self.stores.waiting_workers.usage(),
        }
        usage["checkpoint_blobs"] = self.checkpoints.blobs.usage()
        return usage

    def caps_respected(self) -> bool:
        for name, info in self.memory_usage().items():
            if info["entries"] > info["max_entries"]:
                return False
            if info["max_bytes"] is not None and info["estimated_bytes"] > info["max_bytes"]:
                return False
        return True

    def rejection_summary(self) -> dict[str, int]:
        return dict(self.rejection_totals)
