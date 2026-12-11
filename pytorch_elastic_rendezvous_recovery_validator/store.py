"""Deterministic in-process rendezvous store with CAS and partition views.

This models the ``c10d``/etcd-style rendezvous key-value store used by
PyTorch elastic launchers.  It is deliberately deterministic (all time is
passed explicitly in logical milliseconds) and adds the semantics the safe
protocol relies on:

* monotonic generation fencing via compare-and-swap on the session record;
* lease/heartbeat metadata;
* an explicit network partition that gives an isolated client a stale view
  and rejects its writes while the canonical side keeps advancing;
* a hard bounded KV map that accounts for the rendezvous-session memory cap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .bounded import BoundedMap, MemoryLimits, estimate_bytes
from .errors import RejectCode, RendezvousValidatorError


SESSION_KEY_PREFIX = "rdzv/"


class PartitionedWriteError(RendezvousValidatorError):
    """Raised when an isolated partition client attempts a store write."""

    def __init__(self, key: str) -> None:
        self.code = RejectCode.STORE_PARTITIONED_WRITE
        self.key = key
        super().__init__(
            RejectCode.STORE_PARTITIONED_WRITE,
            f"write to {key} rejected while rendezvous store is partitioned",
        )


@dataclass
class KVRecord:
    key: str
    value: dict[str, Any]
    version: int
    updated_at_ms: int
    owner: str = "coordinator"

    def memory_size(self) -> int:
        return estimate_bytes(self)


@dataclass
class Partition:
    job_id: str
    prefix: str
    isolated_client: str
    started_at_ms: int
    duration_ms: int
    stale_snapshot: Optional[dict[str, Any]] = None

    def active(self, at_ms: int) -> bool:
        return at_ms < self.started_at_ms + self.duration_ms


@dataclass
class CasResult:
    ok: bool
    key: str
    version: int
    reason: Optional[str] = None
    current: Optional[dict[str, Any]] = None
    partitioned: bool = False


class RendezvousStore:
    """Key-value rendezvous store with CAS and fault injection."""

    def __init__(self, limits: Optional[MemoryLimits] = None) -> None:
        self.limits = limits or MemoryLimits()
        self.records = BoundedMap(
            "rendezvous_sessions",
            self.limits.session_entries,
            self.limits.session_bytes,
            entry_size=lambda key, value: value.memory_size() + len(key),
            evict_on_full=False,
        )
        self.partitions: dict[str, Partition] = {}
        self.write_count = 0
        self.cas_conflicts = 0
        self.partitioned_write_rejects = 0

    # ------------------------------------------------------------------ keys

    @staticmethod
    def session_key(job_id: str) -> str:
        return f"{SESSION_KEY_PREFIX}{job_id}/session"

    def usage(self) -> dict[str, Any]:
        return self.records.usage()

    def _partition_for(self, key: str, client: str, at_ms: int) -> Optional[Partition]:
        for partition in self.partitions.values():
            if not partition.active(at_ms):
                continue
            if key.startswith(partition.prefix) and client == partition.isolated_client:
                return partition
        return None

    def inject_partition(
        self,
        job_id: str,
        at_ms: int,
        duration_ms: int,
        isolated_client: str = "stale-side",
    ) -> Partition:
        key = self.session_key(job_id)
        current = self.records.get(key)
        snapshot = dict(current.value) if current is not None else None
        partition = Partition(
            job_id=job_id,
            prefix=f"{SESSION_KEY_PREFIX}{job_id}/",
            isolated_client=isolated_client,
            started_at_ms=at_ms,
            duration_ms=duration_ms,
            stale_snapshot=snapshot,
        )
        self.partitions[job_id] = partition
        return partition

    def heal_partition(self, job_id: str, at_ms: int) -> Optional[Partition]:
        partition = self.partitions.pop(job_id, None)
        if partition is not None and partition.started_at_ms + partition.duration_ms > at_ms:
            partition.duration_ms = max(0, at_ms - partition.started_at_ms)
        return partition

    def partition_active(self, job_id: str, at_ms: int) -> bool:
        partition = self.partitions.get(job_id)
        return partition is not None and partition.active(at_ms)

    # ------------------------------------------------------------- operations

    def get(
        self, key: str, at_ms: int = 0, client: str = "coordinator"
    ) -> tuple[Optional[dict[str, Any]], bool]:
        """Return ``(value, partitioned_stale_view)``."""
        partition = self._partition_for(key, client, at_ms)
        if partition is not None and partition.stale_snapshot is not None:
            return dict(partition.stale_snapshot), True
        record = self.records.get(key)
        return (dict(record.value) if record is not None else None), False

    def get_session(
        self, job_id: str, at_ms: int = 0, client: str = "coordinator"
    ) -> tuple[Optional[dict[str, Any]], bool]:
        return self.get(self.session_key(job_id), at_ms, client)

    def put(
        self,
        key: str,
        value: dict[str, Any],
        at_ms: int,
        client: str = "coordinator",
        owner: str = "coordinator",
    ) -> KVRecord:
        partition = self._partition_for(key, client, at_ms)
        if partition is not None:
            self.partitioned_write_rejects += 1
            raise PartitionedWriteError(key)
        existing = self.records.get(key)
        version = existing.version + 1 if existing is not None else 1
        record = KVRecord(key=key, value=dict(value), version=version,
                          updated_at_ms=at_ms, owner=owner)
        self.records.put(key, record)
        self.write_count += 1
        return record

    def cas(
        self,
        key: str,
        expected_version: int,
        value: dict[str, Any],
        at_ms: int,
        client: str = "coordinator",
        owner: str = "coordinator",
    ) -> CasResult:
        partition = self._partition_for(key, client, at_ms)
        if partition is not None:
            self.partitioned_write_rejects += 1
            return CasResult(
                ok=False,
                key=key,
                version=expected_version,
                reason=RejectCode.STORE_PARTITIONED_WRITE,
                current=dict(partition.stale_snapshot) if partition.stale_snapshot else None,
                partitioned=True,
            )
        existing = self.records.get(key)
        current_version = existing.version if existing is not None else 0
        if current_version != expected_version:
            self.cas_conflicts += 1
            return CasResult(
                ok=False,
                key=key,
                version=current_version,
                reason=RejectCode.STORE_CAS_CONFLICT,
                current=dict(existing.value) if existing is not None else None,
            )
        record = KVRecord(
            key=key,
            value=dict(value),
            version=expected_version + 1,
            updated_at_ms=at_ms,
            owner=owner,
        )
        self.records.put(key, record)
        self.write_count += 1
        return CasResult(ok=True, key=key, version=record.version)

    def cas_session_generation(
        self,
        job_id: str,
        expected_version: int,
        generation: int,
        fence_watermark: int,
        status: str,
        group_id: str,
        at_ms: int,
        client: str = "coordinator",
    ) -> CasResult:
        value = {
            "job_id": job_id,
            "generation": generation,
            "fence_watermark": fence_watermark,
            "status": status,
            "group_id": group_id,
            "updated_at_ms": at_ms,
        }
        return self.cas(
            self.session_key(job_id),
            expected_version,
            value,
            at_ms,
            client=client,
            owner=f"coordinator-g{generation}",
        )

    def snapshot_versions(self) -> dict[str, int]:
        return {key: self.records[key].version for key in self.records.keys()}
