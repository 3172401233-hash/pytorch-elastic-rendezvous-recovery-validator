"""Deterministic hashing and small PRNG helpers (stdlib only)."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_json(value: Any) -> bytes:
    """Serialize a value canonically so fingerprints are stable."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_json_default,
    ).encode("utf-8")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=repr)
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    raise TypeError(f"not JSON serializable: {type(obj)!r}")


def checksum_bytes(data: bytes, digest_size: int = 16) -> str:
    """Return a compact deterministic blake2b checksum."""
    return hashlib.blake2b(data, digest_size=digest_size).hexdigest()


def checksum_json(value: Any, digest_size: int = 16) -> str:
    return checksum_bytes(canonical_json(value), digest_size=digest_size)


def state_fingerprint(job_id: str, round_no: int, kind: str, seed: int) -> str:
    """Deterministic fingerprint of a simulated training component state.

    Real deployments hash serialized tensors / optimizer tensors / RNG state
    and the dataloader cursor. Here the fingerprint binds the same logical
    coordinates so cross-round mixing is detectable.
    """
    return checksum_json(
        {
            "job": job_id,
            "round": int(round_no),
            "kind": kind,
            "seed": int(seed),
        }
    )


class SplitMix64:
    """Tiny deterministic PRNG used for latency jitter and synthetic payloads."""

    def __init__(self, seed: int) -> None:
        self.state = int(seed) & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return z ^ (z >> 31)

    def uniform(self) -> float:
        return self.next_u64() / float(1 << 64)

    def uniform_range(self, low: float, high: float) -> float:
        return low + (high - low) * self.uniform()
