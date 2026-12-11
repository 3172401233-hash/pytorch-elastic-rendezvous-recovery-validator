"""Deterministic PyTorch elastic rendezvous recovery safety validator.

The package is a stdlib-only, in-process reference validator for the failure
mode described in the task: a rendezvous store partition during elastic
scale-out/in lets stale ranks reuse their rank numbers, duplicate worker
groups form, and a half-written checkpoint mixes model/optimizer/RNG/data
state.

It provides:

* :class:`SafeTrainingCluster` -- the correct generation-fenced, atomic
  checkpoint protocol reference;
* :class:`LegacyTrainingCluster` -- a naive negative control reproducing the
  incident;
* :class:`SafetyMonitor` -- an independent trace oracle;
* bounded control-plane stores with real entry/byte caps;
* deterministic scenario, SLO and CLI entry points.
"""

from .bounded import BoundedMap, BoundedQueue, CapacityExceeded, MemoryLimits
from .checkpoint import CheckpointManager, FileCheckpointCommitter, build_manifest, validate_manifest
from .config_audit import audit_config
from .errors import RejectCode, RendezvousValidatorError
from .models import (
    CheckpointComponentKind,
    JobSpec,
    MemoryStoreSet,
    RendezvousSession,
    WorkerState,
)
from .oracle import SafetyMonitor
from .protocol import SafeTrainingCluster
from .legacy import LegacyTrainingCluster
from .scenario import (
    CanonicalResult,
    run_acceptance,
    run_canonical,
    run_legacy_canonical,
    run_pressure,
)
from .slo import RecoverySloThresholds, evaluate_slo
from .store import RendezvousStore

__version__ = "0.1.0"

__all__ = [
    "BoundedMap",
    "BoundedQueue",
    "CapacityExceeded",
    "MemoryLimits",
    "CheckpointManager",
    "FileCheckpointCommitter",
    "build_manifest",
    "validate_manifest",
    "audit_config",
    "RejectCode",
    "RendezvousValidatorError",
    "CheckpointComponentKind",
    "JobSpec",
    "MemoryStoreSet",
    "RendezvousSession",
    "WorkerState",
    "SafetyMonitor",
    "SafeTrainingCluster",
    "LegacyTrainingCluster",
    "CanonicalResult",
    "run_acceptance",
    "run_canonical",
    "run_legacy_canonical",
    "run_pressure",
    "RecoverySloThresholds",
    "evaluate_slo",
    "RendezvousStore",
    "__version__",
]
