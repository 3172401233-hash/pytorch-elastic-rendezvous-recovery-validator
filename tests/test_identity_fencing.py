import unittest

from pytorch_elastic_rendezvous_recovery_validator.bounded import MemoryLimits
from pytorch_elastic_rendezvous_recovery_validator.errors import RejectCode
from pytorch_elastic_rendezvous_recovery_validator.models import JobSpec
from pytorch_elastic_rendezvous_recovery_validator.protocol import SafeTrainingCluster
from pytorch_elastic_rendezvous_recovery_validator.scenario import run_canonical
from pytorch_elastic_rendezvous_recovery_validator.store import RendezvousStore


class GenerationFencingUnitTests(unittest.TestCase):
    def _boot_one_generation(self, seed: int = 1) -> SafeTrainingCluster:
        cluster = SafeTrainingCluster(seed=seed)
        cluster.add_job(JobSpec(job_id="j", world_size=4, seed=seed), at_ms=0.0)
        for rank in range(4):
            cluster.join_rank("j", 1, rank, f"g1-r{rank}", at_ms=rank * 10)
        cluster.activate_generation("j", 1, 50.0)
        return cluster

    def test_new_generation_bump_is_cas_guarded_and_fences_old(self) -> None:
        cluster = self._boot_one_generation()
        result = cluster.begin_new_generation(
            "j", 2, 4, "grp-j-g2", at_ms=100.0
        )
        self.assertTrue(result.ok, msg=result.reason)
        self.assertEqual(cluster.jobs["j"].fence_watermark, 2)

        # Old rank numbers cannot rejoin under the old generation/token.
        self.assertIsNone(
            cluster.join_rank("j", 1, 0, "old-r0-restart", at_ms=120.0)
        )
        self.assertIsNone(
            cluster.join_rank("j", 1, 1, "old-r1-restart", at_ms=120.0)
        )
        self.assertGreaterEqual(
            cluster.rejection_summary().get(RejectCode.STALE_GENERATION_FENCED, 0), 2
        )

        # Fresh processes may occupy the same positional ranks in generation 2.
        for rank in range(4):
            identity = cluster.join_rank(
                "j", 2, rank, f"g2-r{rank}-fresh", at_ms=130.0 + rank * 5
            )
            self.assertIsNotNone(identity)
            self.assertNotEqual(identity.generation, 1)
        cluster.activate_generation("j", 2, 160.0)

        self.assertEqual(cluster.oracle.peak_active_generations["j"], 1)
        self.assertEqual(cluster.oracle.peak_active_groups["j"], 1)
        self.assertEqual(cluster.oracle.violation_count(), 0)

    def test_stale_gradient_and_duplicate_group_are_rejected(self) -> None:
        cluster = self._boot_one_generation()
        cluster.begin_new_generation("j", 2, 4, "grp-j-g2", at_ms=100.0)
        stale_token = cluster._current_token("j", 1, 0)
        envelope = cluster.submit_gradient("j", 1, 61, 0, stale_token, 110.0)
        self.assertIsNone(envelope)
        self.assertEqual(
            cluster.rejection_summary().get(RejectCode.GRADIENT_STALE_FENCE), 1
        )
        admitted = cluster.request_recovery_group(
            "j", 1, "grp-j-timeout-dup", [0, 1, 2, 3], 120.0
        )
        self.assertFalse(admitted)
        self.assertEqual(
            cluster.rejection_summary().get(RejectCode.DUPLICATE_WORKER_GROUP), 1
        )

    def test_same_generation_rank_slot_cannot_be_taken_twice(self) -> None:
        cluster = SafeTrainingCluster(seed=2)
        cluster.add_job(JobSpec(job_id="j", world_size=2), at_ms=0.0)
        first = cluster.join_rank("j", 1, 0, "proc-a", at_ms=1.0)
        self.assertIsNotNone(first)
        second = cluster.join_rank("j", 1, 0, "proc-b", at_ms=2.0)
        self.assertIsNone(second)
        self.assertEqual(
            cluster.rejection_summary().get(RejectCode.RANK_SLOT_TAKEN), 1
        )


class RendezvousStorePartitionTests(unittest.TestCase):
    def test_cas_linearizes_generation_bumps(self) -> None:
        store = RendezvousStore(MemoryLimits())
        key = RendezvousStore.session_key("j")
        first = store.put(key, {"generation": 1}, at_ms=0)
        ok = store.cas(key, first.version, {"generation": 2}, at_ms=10)
        self.assertTrue(ok.ok)
        conflict = store.cas(key, first.version, {"generation": 3}, at_ms=20)
        self.assertFalse(conflict.ok)
        self.assertEqual(conflict.reason, RejectCode.STORE_CAS_CONFLICT)

    def test_partition_clients_see_stale_view_and_cannot_write(self) -> None:
        store = RendezvousStore(MemoryLimits())
        key = RendezvousStore.session_key("j")
        store.put(key, {"generation": 1, "status": "ACTIVE"}, at_ms=0)
        store.inject_partition("j", at_ms=100, duration_ms=1_000,
                              isolated_client="stale-side")
        stale_value, is_stale = store.get_session("j", at_ms=105, client="stale-side")
        self.assertTrue(is_stale)
        self.assertEqual(stale_value["generation"], 1)

        cas = store.cas_session_generation(
            "j", expected_version=1, generation=2, fence_watermark=2,
            status="FORMING", group_id="g2", at_ms=110, client="stale-side",
        )
        self.assertFalse(cas.ok)
        self.assertEqual(cas.reason, RejectCode.STORE_PARTITIONED_WRITE)

        # Coordinator side still advances the authoritative session.
        canonical, partitioned = store.get_session("j", at_ms=110, client="coordinator")
        self.assertFalse(partitioned)
        self.assertEqual(canonical["generation"], 1)
        cas_ok = store.cas_session_generation(
            "j", expected_version=1, generation=2, fence_watermark=2,
            status="FORMING", group_id="g2", at_ms=120, client="coordinator",
        )
        self.assertTrue(cas_ok.ok)

        store.heal_partition("j", at_ms=1_200)
        healed, is_stale = store.get_session("j", at_ms=1_200, client="stale-side")
        self.assertFalse(is_stale)
        self.assertEqual(healed["generation"], 2)


class CanonicalFencingEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.result = run_canonical(seed=81435, steps=300)

    def test_all_stale_attack_classes_are_blocked(self) -> None:
        self.assertTrue(self.result.passed)
        codes = self.result.rejections
        self.assertGreaterEqual(codes.get(RejectCode.STALE_GENERATION_FENCED, 0), 3)
        self.assertGreaterEqual(
            codes.get(RejectCode.DUPLICATE_WORKER_GROUP, 0), 1
        )
        self.assertGreaterEqual(codes.get(RejectCode.GRADIENT_STALE_FENCE, 0), 1)
        self.assertGreaterEqual(self.result.measurement["attacks_blocked"], 8)

    def test_no_two_generations_or_groups_ever_coexist(self) -> None:
        self.assertEqual(self.result.measurement["active_generation_peak"], 1)
        self.assertEqual(self.result.measurement["active_group_peak_a"], 1)
        self.assertEqual(self.result.violations, [])
        self.assertEqual(self.result.oracle_summary["violations"], 0)


if __name__ == "__main__":
    unittest.main()
