"""Atomic, consistency-bound checkpoint commits.

A valid checkpoint is a *single commit* binding all four state components
(model, optimizer, RNG, dataloader/data progress) at the same training round
and membership generation, plus a manifest with per-component checksums and a
commit checksum.  Components are staged privately; the commit becomes visible
only when the manifest is published through an atomic pointer swap.  A crash
mid-staging therefore leaves the previous committed checkpoint as the only
loadable state.

The in-memory :class:`CheckpointManager` is used by the deterministic
simulation; :class:`FileCheckpointCommitter` implements the same protocol with
real files and ``os.replace`` atomic renames for crash tests.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections import deque
from pathlib import Path
from typing import Any, Optional

from .bounded import BoundedMap, MemoryLimits
from .errors import CheckpointConsistencyError, RejectCode
from .hashing import checksum_bytes, checksum_json
from .models import COMPONENT_KINDS, CheckpointManifest, CheckpointPointer, ComponentRef


def build_manifest(
    job_id: str,
    generation: int,
    round_no: int,
    created_at_ms: int,
    components: dict[str, ComponentRef],
    data_cursor: dict[str, Any],
    checkpoint_id: Optional[str] = None,
) -> CheckpointManifest:
    manifest = CheckpointManifest(
        checkpoint_id=checkpoint_id or f"ckpt-{job_id}-g{generation}-r{round_no}",
        job_id=job_id,
        generation=generation,
        round_no=round_no,
        created_at_ms=created_at_ms,
        components=dict(components),
        data_cursor=dict(data_cursor),
    )
    manifest.commit_checksum = checksum_json(manifest.canonical_payload())
    return manifest


def validate_manifest(manifest: CheckpointManifest) -> bool:
    """Raise :class:`CheckpointConsistencyError` unless the commit is valid."""
    missing = [kind for kind in COMPONENT_KINDS if kind not in manifest.components]
    if missing:
        raise CheckpointConsistencyError(
            RejectCode.CHECKPOINT_INCOMPLETE,
            f"checkpoint {manifest.checkpoint_id} missing components {missing}",
            checkpoint_id=manifest.checkpoint_id,
            missing=missing,
        )
    rounds = {ref.round_no for ref in manifest.components.values()}
    if rounds != {manifest.round_no}:
        raise CheckpointConsistencyError(
            RejectCode.CHECKPOINT_ROUND_MISMATCH,
            f"checkpoint {manifest.checkpoint_id} component rounds {sorted(rounds)} "
            f"do not match commit round {manifest.round_no}",
            checkpoint_id=manifest.checkpoint_id,
            component_rounds=manifest.component_rounds(),
        )
    generations = {ref.generation for ref in manifest.components.values()}
    if generations != {manifest.generation}:
        raise CheckpointConsistencyError(
            RejectCode.CHECKPOINT_GENERATION_MISMATCH,
            f"checkpoint {manifest.checkpoint_id} component generations "
            f"{sorted(generations)} do not match generation {manifest.generation}",
            checkpoint_id=manifest.checkpoint_id,
        )
    expected = checksum_json(manifest.canonical_payload())
    if manifest.commit_checksum and manifest.commit_checksum != expected:
        raise CheckpointConsistencyError(
            RejectCode.CHECKPOINT_CHECKSUM_MISMATCH,
            f"manifest {manifest.checkpoint_id} commit checksum mismatch",
            checkpoint_id=manifest.checkpoint_id,
        )
    return True


def manifest_from_dict(data: dict[str, Any]) -> CheckpointManifest:
    components = {
        kind: ComponentRef(
            kind=item["kind"],
            round_no=int(item["round"]),
            generation=int(item["generation"]),
            checksum=item["checksum"],
            blob_ref=item["blob_ref"],
            logical_bytes=int(item.get("logical_bytes", 0)),
        )
        for kind, item in data["components"].items()
    }
    return CheckpointManifest(
        checkpoint_id=data["checkpoint_id"],
        job_id=data["job_id"],
        generation=int(data["generation"]),
        round_no=int(data["round"]),
        created_at_ms=int(data.get("created_at_ms", 0)),
        components=components,
        data_cursor=dict(data.get("data_cursor", {})),
        commit_checksum=data.get("commit_checksum", ""),
    )


class StagingArea:
    def __init__(self, manifest_seed: CheckpointManifest) -> None:
        self.manifest_seed = manifest_seed
        self.checkpoint_id = manifest_seed.checkpoint_id
        self.job_id = manifest_seed.job_id
        self.generation = manifest_seed.generation
        self.round_no = manifest_seed.round_no
        self.created_at_ms = manifest_seed.created_at_ms
        self.components: dict[str, ComponentRef] = {}
        self.payloads: dict[str, bytes] = {}
        self.aborted = False


class CheckpointManager:
    """In-memory atomic checkpoint commit protocol used by the simulator."""

    def __init__(self, limits: Optional[MemoryLimits] = None) -> None:
        self.limits = limits or MemoryLimits()
        self.refs = BoundedMap(
            "checkpoint_refs",
            self.limits.checkpoint_ref_entries,
            self.limits.checkpoint_ref_bytes,
            entry_size=lambda key, value: value.memory_size() + len(key),
            evict_on_full=False,
        )
        self.blobs = BoundedMap(
            "checkpoint_blobs",
            self.limits.checkpoint_ref_entries * 4,
            self.limits.checkpoint_blob_bytes,
            entry_size=lambda key, value: len(value) + len(key),
            evict_on_full=False,
        )
        self.staging: dict[str, StagingArea] = {}
        self.job_commits: dict[str, list[str]] = {}
        self.commit_log: deque[dict[str, Any]] = deque(maxlen=20_000)
        self.commit_count = 0
        self.abort_count = 0
        self.reject_count = 0
        self._seq = 0

    def usage(self) -> dict[str, Any]:
        return {
            "checkpoint_refs": self.refs.usage(),
            "checkpoint_blobs": self.blobs.usage(),
        }

    def all_store_usage(self) -> dict[str, dict[str, Any]]:
        return {"checkpoint_refs": self.refs.usage()}

    def _new_id(self, job_id: str, generation: int, round_no: int) -> str:
        self._seq += 1
        return f"ckpt-{job_id}-g{generation}-r{round_no}-{self._seq:06d}"

    def begin_staging(
        self, job_id: str, generation: int, round_no: int, at_ms: int
    ) -> StagingArea:
        checkpoint_id = self._new_id(job_id, generation, round_no)
        seed = CheckpointManifest(
            checkpoint_id=checkpoint_id,
            job_id=job_id,
            generation=generation,
            round_no=round_no,
            created_at_ms=at_ms,
        )
        area = StagingArea(seed)
        self.staging[checkpoint_id] = area
        return area

    def stage_component(
        self,
        area: StagingArea,
        kind: str,
        round_no: int,
        generation: int,
        payload: bytes,
        logical_bytes: Optional[int] = None,
    ) -> ComponentRef:
        if kind not in COMPONENT_KINDS:
            self.reject_count += 1
            raise CheckpointConsistencyError(
                RejectCode.CHECKPOINT_INCOMPLETE, f"unknown checkpoint component {kind!r}"
            )
        if round_no != area.round_no:
            self.reject_count += 1
            raise CheckpointConsistencyError(
                RejectCode.CHECKPOINT_ROUND_MISMATCH,
                f"component {kind} targets round {round_no} but staging commit is "
                f"round {area.round_no}",
                component=kind,
            )
        if generation != area.generation:
            self.reject_count += 1
            raise CheckpointConsistencyError(
                RejectCode.CHECKPOINT_GENERATION_MISMATCH,
                f"component {kind} targets generation {generation} but staging commit "
                f"is generation {area.generation}",
                component=kind,
            )
        checksum = checksum_bytes(payload)
        blob_ref = f"blob:{checksum}"
        if blob_ref not in self.blobs:
            self.blobs.put(blob_ref, payload)
        area.payloads[kind] = payload
        ref = ComponentRef(
            kind=kind,
            round_no=round_no,
            generation=generation,
            checksum=checksum,
            blob_ref=blob_ref,
            logical_bytes=logical_bytes if logical_bytes is not None else len(payload),
        )
        area.components[kind] = ref
        return ref

    def commit(
        self, area: StagingArea, data_cursor: dict[str, Any], at_ms: int,
        keep_versions: int = 8,
    ) -> CheckpointManifest:
        if area.checkpoint_id not in self.staging or area.aborted:
            raise CheckpointConsistencyError(
                RejectCode.CHECKPOINT_NO_MANIFEST,
                f"staging area {area.checkpoint_id} is not active",
            )
        if len(area.components) < len(COMPONENT_KINDS):
            missing = [k for k in COMPONENT_KINDS if k not in area.components]
            self.reject_count += 1
            raise CheckpointConsistencyError(
                RejectCode.CHECKPOINT_INCOMPLETE,
                f"cannot commit {area.checkpoint_id}: missing {missing}",
            )
        manifest = build_manifest(
            job_id=area.job_id,
            generation=area.generation,
            round_no=area.round_no,
            created_at_ms=at_ms,
            components=area.components,
            data_cursor=data_cursor,
            checkpoint_id=area.checkpoint_id,
        )
        validate_manifest(manifest)

        self.refs.put(manifest.checkpoint_id, manifest)
        pointer = CheckpointPointer(
            job_id=manifest.job_id,
            checkpoint_id=manifest.checkpoint_id,
            generation=manifest.generation,
            round_no=manifest.round_no,
            updated_at_ms=at_ms,
        )
        self.refs.put(pointer.ref_key, pointer)

        history = self.job_commits.setdefault(manifest.job_id, [])
        history.append(manifest.checkpoint_id)
        self._retain(manifest.job_id, keep_versions)

        self.staging.pop(area.checkpoint_id, None)
        self.commit_count += 1
        record = {
            "checkpoint_id": manifest.checkpoint_id,
            "job_id": manifest.job_id,
            "generation": manifest.generation,
            "round": manifest.round_no,
            "at_ms": at_ms,
            "component_rounds": manifest.component_rounds(),
            "commit_checksum": manifest.commit_checksum,
        }
        self.commit_log.append(record)
        return manifest

    def _retain(self, job_id: str, keep_versions: int) -> None:
        history = self.job_commits.get(job_id, [])
        while len(history) > keep_versions:
            old_id = history.pop(0)
            self.refs.delete(old_id)
            # Component blobs are content-addressed and may be shared; the blob
            # map has its own byte cap and is bounded independently.

    def abort_staging(self, checkpoint_id: str) -> bool:
        area = self.staging.pop(checkpoint_id, None)
        if area is None:
            return False
        area.aborted = True
        self.abort_count += 1
        return True

    def latest_pointer(self, job_id: str) -> Optional[CheckpointPointer]:
        pointer = self.refs.get(f"latest:{job_id}")
        return pointer if isinstance(pointer, CheckpointPointer) else None

    def load_latest(self, job_id: str) -> Optional[CheckpointManifest]:
        pointer = self.latest_pointer(job_id)
        if pointer is None:
            return None
        manifest = self.refs.get(pointer.checkpoint_id)
        if not isinstance(manifest, CheckpointManifest):
            raise CheckpointConsistencyError(
                RejectCode.CHECKPOINT_NO_MANIFEST,
                f"latest pointer {pointer.ref_key} points at missing "
                f"{pointer.checkpoint_id}",
            )
        validate_manifest(manifest)
        return manifest

    def get_manifest(self, checkpoint_id: str) -> Optional[CheckpointManifest]:
        manifest = self.refs.get(checkpoint_id)
        return manifest if isinstance(manifest, CheckpointManifest) else None


class FileCheckpointCommitter:
    """Filesystem-backed atomic checkpoint protocol used by crash tests."""

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)
        self.staging_root = self.root / "staging"
        self.committed_root = self.root / "committed"
        self.staging_root.mkdir(parents=True, exist_ok=True)
        self.committed_root.mkdir(parents=True, exist_ok=True)

    def begin_staging(self, job_id: str, generation: int, round_no: int) -> Path:
        path = self.staging_root / f"{job_id}-g{generation}-r{round_no}-{os.getpid()}-{len(list(self.staging_root.iterdir()))}"
        path.mkdir(parents=True, exist_ok=False)
        return path

    def write_component(self, stage_dir: Path, kind: str, payload: bytes) -> Path:
        if kind not in COMPONENT_KINDS:
            raise ValueError(kind)
        target = stage_dir / f"{kind}.bin"
        tmp = stage_dir / f"{kind}.bin.tmp"
        with open(tmp, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
        return target

    def commit(self, stage_dir: Path, manifest: CheckpointManifest) -> Path:
        validate_manifest(manifest)
        committed_dir = self.committed_root / manifest.checkpoint_id
        if committed_dir.exists():
            raise FileExistsError(committed_dir)
        committed_dir.mkdir(parents=True, exist_ok=False)
        for kind in COMPONENT_KINDS:
            source = stage_dir / f"{kind}.bin"
            if not source.exists():
                raise CheckpointConsistencyError(
                    RejectCode.CHECKPOINT_INCOMPLETE, f"missing {kind}.bin"
                )
            os.replace(source, committed_dir / f"{kind}.bin")
        manifest_path = committed_dir / "MANIFEST.json"
        tmp_manifest = committed_dir / "MANIFEST.json.tmp"
        with open(tmp_manifest, "w", encoding="utf-8") as handle:
            json.dump(manifest.to_dict(), handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_manifest, manifest_path)

        pointer_path = self.root / f"latest-{manifest.job_id}.json"
        tmp_pointer = self.root / f"latest-{manifest.job_id}.json.tmp"
        with open(tmp_pointer, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "checkpoint_id": manifest.checkpoint_id,
                    "generation": manifest.generation,
                    "round": manifest.round_no,
                },
                handle,
                sort_keys=True,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_pointer, pointer_path)
        # The staging directory has been drained into the committed commit;
        # remove it so only abandoned (crashed) staging areas remain.
        shutil.rmtree(stage_dir, ignore_errors=True)
        return committed_dir

    def abandon_staging(self, stage_dir: Path) -> None:
        # Simulate a worker crash: staging files are left on disk but no
        # MANIFEST.json / latest pointer is ever published.
        return None

    def load_latest(self, job_id: str) -> Optional[CheckpointManifest]:
        pointer_path = self.root / f"latest-{job_id}.json"
        if not pointer_path.exists():
            return None
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        manifest_path = self.committed_root / pointer["checkpoint_id"] / "MANIFEST.json"
        if not manifest_path.exists():
            raise CheckpointConsistencyError(
                RejectCode.CHECKPOINT_NO_MANIFEST, f"missing {manifest_path}"
            )
        manifest = manifest_from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
        validate_manifest(manifest)
        self.verify_component_files(manifest)
        return manifest

    def verify_component_files(self, manifest: CheckpointManifest) -> None:
        base = self.committed_root / manifest.checkpoint_id
        for kind, ref in manifest.components.items():
            path = base / f"{kind}.bin"
            if not path.exists():
                raise CheckpointConsistencyError(
                    RejectCode.CHECKPOINT_INCOMPLETE, f"missing committed {path}"
                )
            actual = checksum_bytes(path.read_bytes())
            if actual != ref.checksum:
                raise CheckpointConsistencyError(
                    RejectCode.CHECKPOINT_CHECKSUM_MISMATCH,
                    f"{kind} checksum mismatch in {manifest.checkpoint_id}",
                )

    def staging_dirs(self, job_id: str) -> list[Path]:
        if not self.staging_root.exists():
            return []
        return [p for p in self.staging_root.iterdir() if p.is_dir() and p.name.startswith(f"{job_id}-")]


def temporary_checkpoint_root() -> tempfile.TemporaryDirectory[str]:
    return tempfile.TemporaryDirectory(prefix="rdzv-ckpt-")


def remove_path(path: str | os.PathLike[str]) -> None:
    shutil.rmtree(path, ignore_errors=True)
