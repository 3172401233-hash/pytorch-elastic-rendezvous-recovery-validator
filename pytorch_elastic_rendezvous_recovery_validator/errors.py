"""Error types and stable rejection / violation codes."""

from __future__ import annotations


class RendezvousValidatorError(Exception):
    """Base class for validator errors."""

    def __init__(self, code: str = "VALIDATOR_ERROR", message: str = "",
                 **context: object) -> None:
        self.code = code
        self.context = context
        super().__init__(f"[{code}] {message}" if message else code)


class ProtocolRejected(RendezvousValidatorError):
    """Raised when a protocol operation is rejected by fencing or validation."""

    def __init__(self, code: str, message: str, **context: object) -> None:
        self.code = code
        self.context = context
        super().__init__(code, message, **context)


class CheckpointConsistencyError(RendezvousValidatorError):
    """Raised when a checkpoint set is incomplete or cross-generation."""

    def __init__(self, code: str, message: str, **context: object) -> None:
        self.code = code
        self.context = context
        super().__init__(code, message, **context)


class RejectCode:
    """Stable string codes used in traces, metrics and tests."""

    STALE_GENERATION_FENCED = "STALE_GENERATION_FENCED"
    STALE_TOKEN = "STALE_FENCE_TOKEN"
    RANK_SLOT_REUSED = "RANK_NUMBER_REUSED_IN_NEW_GENERATION"
    RANK_SLOT_TAKEN = "RANK_SLOT_ALREADY_RESERVED"
    DUPLICATE_WORKER_GROUP = "DUPLICATE_WORKER_GROUP_REJECTED"
    SINGLE_FLIGHT_BUSY = "RECOVERY_SINGLE_FLIGHT_BUSY"
    COLLECTIVE_WAIT_TIMEOUT = "COLLECTIVE_WAIT_TIMEOUT"
    COLLECTIVE_MEMBER_MISMATCH = "COLLECTIVE_MEMBER_SET_MISMATCH"
    GRADIENT_STALE_FENCE = "GRADIENT_FENCE_TOKEN_STALE"
    GRADIENT_MEMBER_UNKNOWN = "GRADIENT_RANK_NOT_MEMBER"
    STORE_PARTITIONED_WRITE = "RENDEZVOUS_STORE_PARTITIONED_WRITE"
    STORE_CAS_CONFLICT = "RENDEZVOUS_CAS_CONFLICT"
    CHECKPOINT_INCOMPLETE = "CHECKPOINT_INCOMPLETE_COMMIT"
    CHECKPOINT_ROUND_MISMATCH = "CHECKPOINT_COMPONENT_ROUND_MISMATCH"
    CHECKPOINT_GENERATION_MISMATCH = "CHECKPOINT_COMPONENT_GENERATION_MISMATCH"
    CHECKPOINT_CHECKSUM_MISMATCH = "CHECKPOINT_CHECKSUM_MISMATCH"
    CHECKPOINT_PARTIAL_VISIBILITY = "CHECKPOINT_PARTIAL_VISIBILITY"
    CHECKPOINT_NO_MANIFEST = "CHECKPOINT_NO_COMMIT_MANIFEST"
    CAPACITY_EXCEEDED = "MEMORY_CAPACITY_EXCEEDED"
    JOB_UNKNOWN = "UNKNOWN_TRAINING_JOB"
    CONFIG_INVALID = "INVALID_RENDEZVOUS_CONFIG"


class ViolationCode:
    """Safety invariant breach codes emitted by the independent oracle."""

    TWO_ACTIVE_GENERATIONS = "TWO_ACTIVE_MEMBERSHIP_GENERATIONS"
    DUPLICATE_TRAINING_INSTANCE = "DUPLICATE_TRAINING_INSTANCE"
    STALE_MEMBER_ACCEPTED = "STALE_RANK_ACCEPTED_IN_NEW_GENERATION"
    STALE_GRADIENT_APPLIED = "STALE_GRADIENT_APPLIED"
    MIXED_CHECKPOINT_STATE = "MIXED_CHECKPOINT_COMPONENT_STATE"
    PARTIAL_CHECKPOINT_RESUMED = "PARTIAL_CHECKPOINT_RESUMED"
    INCONSISTENT_CHECKPOINT_COMMIT = "INCONSISTENT_CHECKPOINT_COMMIT"
    CROSS_JOB_INTERFERENCE = "CROSS_JOB_STATE_INTERFERENCE"
    MEMORY_CAP_BREACH = "MEMORY_CAP_BREACH"
