"""Real bounded in-memory stores for every control-plane structure.

The task explicitly requires hard, observable memory caps for the membership
table, rendezvous sessions, checkpoint references, pending gradient envelopes
and workers waiting at collectives/barriers.  :class:`BoundedMap` and
:class:`BoundedQueue` enforce both an entry count and an estimated byte budget
with per-key accounting; safety-critical stores fail closed with
:class:`CapacityExceeded` instead of growing without bound.
"""

from __future__ import annotations

import sys
from collections import OrderedDict, deque
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Callable, Generic, Iterator, Optional, TypeVar

from .errors import RejectCode, RendezvousValidatorError

K = TypeVar("K")
V = TypeVar("V")


def estimate_bytes(value: Any, seen: Optional[set[int]] = None) -> int:
    """Best-effort recursive byte estimate used for byte-cap accounting."""
    if seen is None:
        seen = set()
    value_id = id(value)
    if value_id in seen:
        return 0
    seen.add(value_id)

    if is_dataclass(value) and not isinstance(value, type):
        total = sys.getsizeof(value)
        for item in fields(value):
            try:
                total += estimate_bytes(getattr(value, item.name), seen)
            except Exception:
                total += sys.getsizeof(None)
        return total
    if isinstance(value, (str, bytes, bytearray)):
        return sys.getsizeof(value)
    if isinstance(value, dict):
        total = sys.getsizeof(value)
        for key, item in value.items():
            total += estimate_bytes(key, seen) + estimate_bytes(item, seen)
        return total
    if isinstance(value, (list, tuple, set, frozenset, deque)):
        total = sys.getsizeof(value)
        for item in value:
            total += estimate_bytes(item, seen)
        return total
    return sys.getsizeof(value)


class CapacityExceeded(RendezvousValidatorError):
    def __init__(self, store: str, limit: int | None, current: int, requested: int,
                 kind: str = "entries") -> None:
        self.store = store
        self.limit = limit
        self.current = current
        self.requested = requested
        self.kind = kind
        super().__init__(
            RejectCode.CAPACITY_EXCEEDED,
            f"{store} {kind} cap exceeded: current={current} requested={requested} limit={limit}",
            store=store,
        )


@dataclass(frozen=True)
class MemoryLimits:
    """Production caps for the five mandated stores plus blob accounting.

    Byte limits cover the actual Python objects retained by the validator
    process (records, strings, hashes and small simulated payloads).
    """

    membership_entries: int = 4_096
    membership_bytes: int = 8 * 1024 * 1024

    session_entries: int = 256
    session_bytes: int = 4 * 1024 * 1024

    checkpoint_ref_entries: int = 512
    checkpoint_ref_bytes: int = 16 * 1024 * 1024

    checkpoint_blob_bytes: int = 64 * 1024 * 1024

    pending_gradient_entries: int = 32_768
    pending_gradient_bytes: int = 64 * 1024 * 1024

    waiting_worker_entries: int = 4_096
    waiting_worker_bytes: int = 8 * 1024 * 1024

    event_ring_entries: int = 20_000
    event_ring_bytes: int = 32 * 1024 * 1024

    def validate(self) -> None:
        for name, value in vars(self).items():
            if isinstance(value, int) and value <= 0:
                raise ValueError(f"memory limit {name} must be positive")

    def named_stores(self) -> dict[str, tuple[int, Optional[int]]]:
        """The five stores named by the task statement."""
        return {
            "membership_table": (self.membership_entries, self.membership_bytes),
            "rendezvous_sessions": (self.session_entries, self.session_bytes),
            "checkpoint_refs": (self.checkpoint_ref_entries, self.checkpoint_ref_bytes),
            "pending_gradients": (
                self.pending_gradient_entries,
                self.pending_gradient_bytes,
            ),
            "waiting_workers": (
                self.waiting_worker_entries,
                self.waiting_worker_bytes,
            ),
        }


class BoundedMap(Generic[K, V]):
    """Ordered map with hard entry/byte caps and optional LRU eviction."""

    def __init__(
        self,
        name: str,
        max_entries: int,
        max_bytes: Optional[int] = None,
        entry_size: Optional[Callable[[K, V], int]] = None,
        evict_on_full: bool = False,
        pinned: Optional[set[K]] = None,
    ) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        if max_bytes is not None and max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.name = name
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.entry_size = entry_size or (lambda key, value: estimate_bytes((key, value)))
        self.evict_on_full = evict_on_full
        self.pinned = pinned or set()
        self._data: OrderedDict[K, V] = OrderedDict()
        self._entry_bytes: dict[K, int] = {}
        self._bytes = 0
        self.insert_rejections = 0
        self.evictions = 0
        self.peak_entries = 0
        self.peak_bytes = 0

    def _size(self, key: K, value: V) -> int:
        try:
            return max(0, int(self.entry_size(key, value)))
        except Exception:
            return estimate_bytes((key, value))

    def put(self, key: K, value: V) -> None:
        new_size = self._size(key, value)
        if key in self._data:
            old_size = self._entry_bytes[key]
            candidate_bytes = self._bytes - old_size + new_size
            if self.max_bytes is not None and candidate_bytes > self.max_bytes:
                self.insert_rejections += 1
                raise CapacityExceeded(
                    self.name, self.max_bytes, self._bytes, new_size, kind="bytes"
                )
            self._data[key] = value
            self._data.move_to_end(key)
            self._entry_bytes[key] = new_size
            self._bytes = candidate_bytes
            self._update_peaks()
            return

        candidate_bytes = self._bytes + new_size
        if self.max_bytes is not None and candidate_bytes > self.max_bytes:
            if not self.evict_on_full:
                self.insert_rejections += 1
                raise CapacityExceeded(
                    self.name, self.max_bytes, self._bytes, new_size, kind="bytes"
                )
            while self._data and self._bytes + new_size > self.max_bytes:
                self._evict_oldest()

        if len(self._data) >= self.max_entries:
            if not self.evict_on_full:
                self.insert_rejections += 1
                raise CapacityExceeded(
                    self.name, self.max_entries, len(self._data), 1, kind="entries"
                )
            while len(self._data) >= self.max_entries:
                self._evict_oldest()

        self._data[key] = value
        self._data.move_to_end(key)
        self._entry_bytes[key] = new_size
        self._bytes += new_size
        self._update_peaks()

    def __setitem__(self, key: K, value: V) -> None:
        self.put(key, value)

    def get(self, key: K, default: Optional[V] = None) -> Optional[V]:
        return self._data.get(key, default)

    def __getitem__(self, key: K) -> V:
        return self._data[key]

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)

    def __iter__(self) -> Iterator[K]:
        return iter(self._data)

    def keys(self):
        return self._data.keys()

    def values(self):
        return self._data.values()

    def items(self):
        return self._data.items()

    def delete(self, key: K) -> bool:
        if key not in self._data:
            return False
        self._data.pop(key)
        self._bytes -= self._entry_bytes.pop(key)
        return True

    def pop(self, key: K, default: Any = None) -> Any:
        if key not in self._data:
            return default
        value = self._data.pop(key)
        self._bytes -= self._entry_bytes.pop(key)
        self._entry_bytes.pop(key, None)
        return value

    def clear(self) -> None:
        self._data.clear()
        self._entry_bytes.clear()
        self._bytes = 0

    def oldest_key(self) -> Optional[K]:
        return next(iter(self._data), None)

    def _evict_oldest(self) -> None:
        for key in list(self._data.keys()):
            if key not in self.pinned:
                self._data.pop(key)
                self._bytes -= self._entry_bytes.pop(key)
                self.evictions += 1
                return
        # Everything is pinned: bounded growth cannot continue safely.
        raise CapacityExceeded(
            self.name, self.max_entries, len(self._data), 1, kind="pinned_entries"
        )

    def touch(self, key: K) -> None:
        if key in self._data:
            self._data.move_to_end(key)

    def _update_peaks(self) -> None:
        self.peak_entries = max(self.peak_entries, len(self._data))
        self.peak_bytes = max(self.peak_bytes, self._bytes)

    def memory_bytes(self) -> int:
        return max(0, self._bytes)

    def usage(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "entries": len(self._data),
            "max_entries": self.max_entries,
            "estimated_bytes": self.memory_bytes(),
            "max_bytes": self.max_bytes,
            "insert_rejections": self.insert_rejections,
            "evictions": self.evictions,
            "peak_entries": self.peak_entries,
            "peak_bytes": self.peak_bytes,
            "evict_on_full": self.evict_on_full,
        }


class BoundedQueue(Generic[V]):
    """FIFO queue with item-count and byte caps."""

    def __init__(self, name: str, max_items: int, max_bytes: Optional[int] = None,
                 item_size: Optional[Callable[[V], int]] = None) -> None:
        self.name = name
        self.max_items = max_items
        self.max_bytes = max_bytes
        self.item_size = item_size or estimate_bytes
        self._items: deque[V] = deque()
        self._bytes = 0
        self.rejected = 0
        self.peak_items = 0
        self.peak_bytes = 0

    def _size(self, item: V) -> int:
        try:
            return max(0, int(self.item_size(item)))
        except Exception:
            return estimate_bytes(item)

    def enqueue(self, item: V) -> None:
        size = self._size(item)
        if len(self._items) >= self.max_items or (
            self.max_bytes is not None and self._bytes + size > self.max_bytes
        ):
            self.rejected += 1
            raise CapacityExceeded(
                self.name,
                self.max_items if len(self._items) >= self.max_items else self.max_bytes,
                len(self._items) if len(self._items) >= self.max_items else self._bytes,
                size,
                kind="entries" if len(self._items) >= self.max_items else "bytes",
            )
        self._items.append(item)
        self._bytes += size
        self.peak_items = max(self.peak_items, len(self._items))
        self.peak_bytes = max(self.peak_bytes, self._bytes)

    def dequeue(self) -> Optional[V]:
        if not self._items:
            return None
        item = self._items.popleft()
        self._bytes -= self._size(item)
        return item

    def __len__(self) -> int:
        return len(self._items)

    def usage(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "entries": len(self._items),
            "max_entries": self.max_items,
            "estimated_bytes": self._bytes,
            "max_bytes": self.max_bytes,
            "insert_rejections": self.rejected,
            "evictions": 0,
            "peak_entries": self.peak_items,
            "peak_bytes": self.peak_bytes,
        }
