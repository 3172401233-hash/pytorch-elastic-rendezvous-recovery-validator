import json
import tempfile
import unittest
from pathlib import Path

from pytorch_elastic_rendezvous_recovery_validator.bounded import MemoryLimits
from pytorch_elastic_rendezvous_recovery_validator.checkpoint import (
    CheckpointManager,
    FileCheckpointCommitter,
    build_manifest,
    validate_manifest,
)
from pytorch_elastic_rendezvous_recovery_validator.errors import (
    CheckpointConsistencyError,
    RejectCode,
)
from pytorch_elastic_rendezvous_recovery_validator.hashing import checksum_bytes
from pytorch_elastic_rendezvous_recovery_validator.models import COMPONENT_KINDS, ComponentRef


def _commit_round(manager: CheckpointManager, job: str = "train-a",
                  generation: int = 1, round_no: int = 20, at_ms: float = 100.0,
                  kinds=COMPONENT_KINDS) -> object:
    area = manager.begin_staging(job, generation, round_no, at_ms)
    for kind in kinds:
        payload = f"{kind}-state-round-{round_no}".encode()
        manager.stage_component(area, kind, round_no, generation, payload,
                                 logical_bytes=len(payload))
    return manager.commit(area, {"epoch": 0, "samples_seen": round_no * 64}, at_ms)


class InMemoryCheckpointTests(unittest.TestCase):
    def test_complete_commit_binds_all_four_components(self) -> None:
        manager = CheckpointManager(MemoryLimits())
        manifest = _commit_round(manager)
        self.assertTrue(manifest.is_complete())
        self.assertTrue(manifest.is_consistent())
        self.assertEqual(set(manifest.components), set(COMPONENT_KINDS))
        loaded = manager.load_latest("train-a")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.checkpoint_id, manifest.checkpoint_id)
        validate_manifest(loaded)

    def test_missing_component_cannot_commit_and_no_latest(self) -> None:
        manager = CheckpointManager(MemoryLimits())
        _commit_round(manager, round_no=20)
        area = manager.begin_staging("train-a", 1, 40, 200.0)
        for kind in ("model", "optimizer", "rng"):
            manager.stage_component(area, kind, 40, 1, b"partial")
        with self.assertRaises(CheckpointConsistencyError) as ctx:
            manager.commit(area, {}, 210.0)
        self.assertEqual(ctx.exception.code, RejectCode.CHECKPOINT_INCOMPLETE)
        latest = manager.load_latest("train-a")
        self.assertEqual(latest.round_no, 20)

    def test_cross_round_component_rejected_at_stage(self) -> None:
        manager = CheckpointManager(MemoryLimits())
        area = manager.begin_staging("train-a", 1, 40, 100.0)
        with self.assertRaises(CheckpointConsistencyError) as ctx:
            manager.stage_component(area, "model", 61, 1, b"mixed")
        self.assertEqual(ctx.exception.code, RejectCode.CHECKPOINT_ROUND_MISMATCH)

    def test_cross_generation_component_rejected_at_stage(self) -> None:
        manager = CheckpointManager(MemoryLimits())
        area = manager.begin_staging("train-a", 2, 80, 100.0)
        with self.assertRaises(CheckpointConsistencyError) as ctx:
            manager.stage_component(area, "model", 80, 1, b"stale-gen")
        self.assertEqual(ctx.exception.code, RejectCode.CHECKPOINT_GENERATION_MISMATCH)

    def test_checksum_tamper_detected(self) -> None:
        manager = CheckpointManager(MemoryLimits())
        manifest = _commit_round(manager)
        manifest.commit_checksum = "0" * 32
        with self.assertRaises(CheckpointConsistencyError) as ctx:
            validate_manifest(manifest)
        self.assertEqual(ctx.exception.code, RejectCode.CHECKPOINT_CHECKSUM_MISMATCH)

    def test_crash_mid_staging_keeps_previous_commit(self) -> None:
        manager = CheckpointManager(MemoryLimits())
        good = _commit_round(manager, round_no=20)
        area = manager.begin_staging("train-a", 1, 40, 200.0)
        for kind in ("model", "optimizer", "rng"):
            manager.stage_component(area, kind, 40, 1, f"{kind}@40".encode())
        crashed_id = area.checkpoint_id
        self.assertTrue(manager.abort_staging(crashed_id))
        self.assertEqual(manager.abort_count, 1)
        self.assertIsNone(manager.get_manifest(crashed_id))
        latest = manager.load_latest("train-a")
        self.assertEqual(latest.checkpoint_id, good.checkpoint_id)
        self.assertEqual(latest.round_no, 20)

    def test_retention_keeps_only_bounded_versions(self) -> None:
        manager = CheckpointManager(MemoryLimits())
        last = None
        for round_no in (20, 40, 60, 80, 100):
            area = manager.begin_staging("train-a", 1, round_no, float(round_no))
            for kind in COMPONENT_KINDS:
                manager.stage_component(area, kind, round_no, 1, f"{kind}-{round_no}".encode())
            last = manager.commit(area, {}, float(round_no), keep_versions=3)
        history = manager.job_commits["train-a"]
        self.assertEqual(len(history), 3)
        self.assertEqual(history[-1], last.checkpoint_id)
        self.assertEqual(manager.load_latest("train-a").round_no, 100)


class FileCheckpointCommitterTests(unittest.TestCase):
    def _manifest_for_files(self, committer: FileCheckpointCommitter,
                            stage: Path, job: str, generation: int, round_no: int) -> object:
        components = {}
        for kind in COMPONENT_KINDS:
            payload = f"{kind}@{round_no}".encode()
            committer.write_component(stage, kind, payload)
            checksum = checksum_bytes(payload)
            components[kind] = ComponentRef(
                kind=kind, round_no=round_no, generation=generation,
                checksum=checksum, blob_ref=f"blob:{checksum}",
                logical_bytes=len(payload),
            )
        return build_manifest(job, generation, round_no, float(round_no), components,
                              {"samples_seen": round_no * 64})

    def test_atomic_commit_and_reload(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            committer = FileCheckpointCommitter(root)
            stage = committer.begin_staging("train-a", 1, 20)
            manifest = self._manifest_for_files(committer, stage, "train-a", 1, 20)
            committed_dir = committer.commit(stage, manifest)
            self.assertTrue((committed_dir / "MANIFEST.json").exists())
            loaded = committer.load_latest("train-a")
            self.assertEqual(loaded.round_no, 20)
            self.assertEqual(loaded.generation, 1)
            self.assertEqual(set(loaded.components), set(COMPONENT_KINDS))

    def test_crash_after_partial_components_does_not_publish(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            committer = FileCheckpointCommitter(root)
            good_stage = committer.begin_staging("train-a", 1, 20)
            good = self._manifest_for_files(committer, good_stage, "train-a", 1, 20)
            committer.commit(good_stage, good)

            crash_stage = committer.begin_staging("train-a", 1, 40)
            for kind in ("model", "optimizer", "rng"):
                committer.write_component(crash_stage, kind, f"{kind}@40".encode())
            committer.abandon_staging(crash_stage)

            loaded = committer.load_latest("train-a")
            self.assertEqual(loaded.round_no, 20)
            staging = committer.staging_dirs("train-a")
            self.assertEqual(len(staging), 1)
            self.assertFalse((staging[0] / "MANIFEST.json").exists())

    def test_tampered_component_file_fails_verification(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            committer = FileCheckpointCommitter(root)
            stage = committer.begin_staging("train-a", 1, 20)
            manifest = self._manifest_for_files(committer, stage, "train-a", 1, 20)
            committer.commit(stage, manifest)
            model_path = committer.committed_root / manifest.checkpoint_id / "model.bin"
            with open(model_path, "ab") as handle:
                handle.write(b"\x00tampered")
            with self.assertRaises(CheckpointConsistencyError) as ctx:
                committer.load_latest("train-a")
            self.assertEqual(ctx.exception.code, RejectCode.CHECKPOINT_CHECKSUM_MISMATCH)

    def test_manifest_json_is_valid_and_complete(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            committer = FileCheckpointCommitter(root)
            stage = committer.begin_staging("train-a", 2, 80)
            manifest = self._manifest_for_files(committer, stage, "train-a", 2, 80)
            committer.commit(stage, manifest)
            raw = json.loads(
                (committer.committed_root / manifest.checkpoint_id / "MANIFEST.json")
                .read_text(encoding="utf-8")
            )
            self.assertEqual(set(raw["components"]), set(COMPONENT_KINDS))
            self.assertEqual(raw["round"], 80)


if __name__ == "__main__":
    unittest.main()
