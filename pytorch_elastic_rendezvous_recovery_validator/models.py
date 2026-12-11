"""Domain models for generations, ranks, collectives and checkpoints."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from .bounded import BoundedMap, MemoryLimits, estimate_bytes


COMPONENT_KINDS: tuple[str, ...] = ("model", "optimizer", "rng", "data")


class WorkerState(str, Enum):
    JOINING = "JOINING"
    READY = "READY"
    WAITING = "WAITING_BARRIER"
    COMPUTING = "COMPUTING"
    COLLECTIVE = "COLLECTIVE"
    CHECKPOINTING = "CHECKPOINTING"
    FENCED = "FENCED"
    EXITED = "EXITED"
    DEAD = "DEAD"


class GenerationStatus(str, Enum):
    FORMING = "FORMING"
    ACTIVE = "ACTIVE"
    FENCED = "FENCED"
    CLOSED = "CLOSED"


class JobStatus(str, Enum):
    INIT = "INIT"
    RUNNING = "RUNNING"
    SCALING = "SCALING"
    RECOVERING = "RECOVERING"
    HEALTHY = "HEALTHY"
    FAILED = "FAILED"
    STOPPED = "STOPPED"


class CheckpointComponentKind(str, Enum):
    MODEL = "model"
    OPTIMIZER = "optimizer"
    RNG = "rng"
    DATA = "data"


@dataclass(frozen=True)
class JobSpec:
    job_id: str
    world_size: int = 8
    seed: int = 81435
    steps: int = 4_000
    ckpt_every: int = 20
    ckpt_keep: int = 8
    scale_to: Optional[int] = 10


@dataclass
class RankIdentity:
    """A rank in ONE membership generation.

    ``rank`` is only a positional index and is reused across generations; the
    unique identity is the ``(job_id, generation, rank, worker_instance_id,
    token)`` tuple.  Every collective/gradient/checkpoint operation must
    present a token whose generation is at or above the job fence watermark.
    """

    job_id: str
    generation: int
    rank: int
    worker_instance_id: str
    token: str
    joined_at_ms: int
    heartbeat_ms: int
    state: WorkerState = WorkerState.READY

    @property
    def member_key(self) -> tuple[str, int, int]:
        return (self.job_id, self.generation, self.rank)

    def memory_size(self) -> int:
        return estimate_bytes(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "generation": self.generation,
            "rank": self.rank,
            "worker_instance_id": self.worker_instance_id,
            "token": self.token,
            "joined_at_ms": self.joined_at_ms,
            "heartbeat_ms": self.heartbeat_ms,
            "state": self.state.value,
        }


@dataclass
class RendezvousSession:
    """Logical rendezvous session for one job generation."""

    job_id: str
    generation: int
    session_id: str
    target_world_size: int
    coordinator_instance: str
    created_at_ms: int
    status: GenerationStatus = GenerationStatus.FORMING
    activated_at_ms: Optional[int] = None
    member_ranks: list[int] = field(default_factory=list)
    tokens: dict[int, str] = field(default_factory=dict)
    group_id: Optional[str] = None

    @property
    def session_key(self) -> tuple[str, int]:
        return (self.job_id, self.generation)

    def memory_size(self) -> int:
        return estimate_bytes(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "generation": self.generation,
            "session_id": self.session_id,
            "target_world_size": self.target_world_size,
            "coordinator_instance": self.coordinator_instance,
            "created_at_ms": self.created_at_ms,
            "status": self.status.value,
            "activated_at_ms": self.activated_at_ms,
            "member_ranks": list(self.member_ranks),
            "group_id": self.group_id,
        }


@dataclass
class JobRuntime:
    spec: JobSpec
    current_generation: int = 1
    fence_watermark: int = 1
    status: JobStatus = JobStatus.INIT
    active_group_id: Optional[str] = None
    recovery_in_flight: bool = False
    recovery_owner: Optional[str] = None
    steps_committed: int = 0
    last_checkpoint_id: Optional[str] = None
    created_at_ms: int = 0

    @property
    def job_id(self) -> str:
        return self.spec.job_id

    def token_valid(self, generation: int) -> bool:
        return generation >= self.fence_watermark


@dataclass
class GradientEnvelope:
    """A pending gradient shard waiting for the matching allreduce."""

    job_id: str
    generation: int
    round_no: int
    rank: int
    worker_instance_id: str
    token: str
    tensor_ref: str
    logical_bytes: int
    checksum: str
    submitted_at_ms: int
    accepted: bool = False

    @property
    def key(self) -> tuple[str, int, int, int]:
        return (self.job_id, self.generation, self.round_no, self.rank)

    def memory_size(self) -> int:
        return estimate_bytes(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "generation": self.generation,
            "round": self.round_no,
            "rank": self.rank,
            "tensor_ref": self.tensor_ref,
            "logical_bytes": self.logical_bytes,
            "checksum": self.checksum,
            "submitted_at_ms": self.submitted_at_ms,
            "accepted": self.accepted,
        }


@dataclass
class WaitingWorker:
    """A rank blocked inside a barrier / collective / join deadline."""

    job_id: str
    generation: int
    rank: int
    token: str
    kind: str
    entered_at_ms: int
    deadline_ms: int

    @property
    def key(self) -> tuple[str, int, int]:
        return (self.job_id, self.generation, self.rank)

    def memory_size(self) -> int:
        return estimate_bytes(self)

    def timed_out(self, at_ms: int) -> bool:
        return at_ms >= self.deadline_ms


@dataclass
class ComponentRef:
    kind: str
    round_no: int
    generation: int
    checksum: str
    blob_ref: str
    logical_bytes: int

    def memory_size(self) -> int:
        return estimate_bytes(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "round": self.round_no,
            "generation": self.generation,
            "checksum": self.checksum,
            "blob_ref": self.blob_ref,
            "logical_bytes": self.logical_bytes,
        }


@dataclass
class CheckpointManifest:
    """Immutable commit manifest binding all four state components."""

    checkpoint_id: str
    job_id: str
    generation: int
    round_no: int
    created_at_ms: int
    components: dict[str, ComponentRef] = field(default_factory=dict)
    data_cursor: dict[str, Any] = field(default_factory=dict)
    commit_checksum: str = ""

    def component_rounds(self) -> dict[str, int]:
        return {kind: ref.round_no for kind, ref in self.components.items()}

    def is_complete(self) -> bool:
        return all(kind in self.components for kind in COMPONENT_KINDS)

    def is_consistent(self) -> bool:
        if not self.is_complete():
            return False
        rounds = {ref.round_no for ref in self.components.values()}
        generations = {ref.generation for ref in self.components.values()}
        return rounds == {self.round_no} and generations == {self.generation}

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "job_id": self.job_id,
            "generation": self.generation,
            "round": self.round_no,
            "components": {
                kind: ref.to_dict() for kind, ref in sorted(self.components.items())
            },
            "data_cursor": self.data_cursor,
        }

    def memory_size(self) -> int:
        return estimate_bytes(self)

    def to_dict(self) -> dict[str, Any]:
        payload = self.canonical_payload()
        payload["created_at_ms"] = self.created_at_ms
        payload["commit_checksum"] = self.commit_checksum
        return payload


@dataclass
class CheckpointPointer:
    """The atomic ``latest`` reference for one job."""

    job_id: str
    checkpoint_id: str
    generation: int
    round_no: int
    updated_at_ms: int

    @property
    def ref_key(self) -> str:
        return f"latest:{self.job_id}"

    def memory_size(self) -> int:
        return estimate_bytes(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "latest_pointer",
            "job_id": self.job_id,
            "checkpoint_id": self.checkpoint_id,
            "generation": self.generation,
            "round": self.round_no,
            "updated_at_ms": self.updated_at_ms,
        }


@dataclass
class MemoryStoreSet:
    """The three cluster-owned bounded stores (the other two live in the
    rendezvous store and checkpoint manager)."""

    limits: MemoryLimits
    membership: BoundedMap[tuple[str, int, int], RankIdentity]
    pending_gradients: BoundedMap[tuple[str, int, int, int], GradientEnvelope]
    waiting_workers: BoundedMap[tuple[str, int, int], WaitingWorker]

    def usage(self) -> dict[str, dict[str, Any]]:
        return {
            "membership_table": self.membership.usage(),
            "pending_gradients": self.pending_gradients.usage(),
            "waiting_workers": self.waiting_workers.usage(),
        }


def build_memory_store_set(limits: Optional[MemoryLimits] = None) -> MemoryStoreSet:
    limits = limits or MemoryLimits()
    limits.validate()
    return MemoryStoreSet(
        limits=limits,
        membership=BoundedMap(
            "membership_table",
            limits.membership_entries,
            limits.membership_bytes,
            entry_size=lambda key, value: value.memory_size() + len(repr(key)),
            evict_on_full=False,
        ),
        pending_gradients=BoundedMap(
            "pending_gradients",
            limits.pending_gradient_entries,
            limits.pending_gradient_bytes,
            entry_size=lambda key, value: value.memory_size() + len(repr(key)),
            evict_on_full=False,
        ),
        waiting_workers=BoundedMap(
            "waiting_workers",
            limits.waiting_worker_entries,
            limits.waiting_worker_bytes,
            entry_size=lambda key, value: value.memory_size() + len(repr(key)),
            evict_on_full=False,
        ),
    )
