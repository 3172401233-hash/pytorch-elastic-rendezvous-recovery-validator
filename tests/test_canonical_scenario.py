import unittest

from pytorch_elastic_rendezvous_recovery_validator.scenario import (
    run_canonical,
    run_legacy_canonical,
)


class CanonicalSafeScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.safe = run_canonical(seed=81435, steps=600)
        cls.legacy = run_legacy_canonical(seed=81435)

    def test_safe_all_gates_pass(self) -> None:
        self.assertTrue(self.safe.passed)
        failed = [gate for gate in self.safe.gates if not gate["passed"]]
        self.assertEqual(failed, [], msg=str(failed))
        self.assertEqual(self.safe.status, "PASS")

    def test_task_slo_thresholds(self) -> None:
        m = self.safe.measurement
        self.assertLessEqual(m["recovery_latency_ms"], 5_000.0)
        self.assertGreaterEqual(m["throughput_ratio"], 0.75)
        self.assertLessEqual(m["p99_ratio"], 1.15)
        self.assertEqual(m["invariant_violations"], 0)
        self.assertEqual(m["active_generation_peak"], 1)
        self.assertGreaterEqual(m["unaffected_success_ratio"], 0.999)
        self.assertTrue(m["memory_within_caps"])

    def test_recovery_is_just_over_one_second(self) -> None:
        recovery = self.safe.recovery
        self.assertGreater(recovery["recovery_latency_ms"], 500.0)
        self.assertLess(recovery["recovery_latency_ms"], 5_000.0)
        phase_names = [phase["name"] for phase in recovery["phases"]]
        self.assertIn("partition_detection", phase_names)
        self.assertIn("generation_fence_cas", phase_names)
        self.assertIn("generation_formation", phase_names)
        self.assertIn("checkpoint_restore_verify", phase_names)

    def test_unaffected_job_runs_all_rounds(self) -> None:
        unaffected = self.safe.metrics["unaffected_job"]
        self.assertEqual(unaffected["steps"], 600)
        self.assertEqual(unaffected["successful"], 600)
        self.assertEqual(unaffected["success_ratio"], 1.0)

    def test_checkpoint_commits_and_crash_abort_counts(self) -> None:
        metrics = self.safe.metrics
        # Both jobs commit every 20 rounds; one deliberate mid-checkpoint crash
        # is injected at round 80 and must be aborted, not committed.
        self.assertGreaterEqual(metrics["checkpoint_commits"], 50)
        self.assertEqual(metrics["checkpoint_aborts"], 1)
        self.assertEqual(len(metrics["crashed_staging_ids"]), 1)

    def test_every_memory_store_stays_within_caps(self) -> None:
        for name, usage in self.safe.memory.items():
            self.assertLessEqual(usage["entries"], usage["max_entries"], msg=name)
            if usage["max_bytes"] is not None:
                self.assertLessEqual(
                    usage["estimated_bytes"], usage["max_bytes"], msg=name
                )

    def test_legacy_negative_control_detects_every_pathology(self) -> None:
        self.assertTrue(self.legacy.all_pathologies_detected)
        for name, detected in self.legacy.pathologies.items():
            self.assertTrue(detected, msg=f"pathology not detected: {name}")
        self.assertGreater(self.legacy.violation_count(), 0)
        evidence = self.legacy.evidence
        self.assertGreaterEqual(evidence["concurrent_worker_groups_peak"], 2)
        self.assertEqual(evidence["same_rank_rejoins"], 2)
        self.assertEqual(
            evidence["loaded_component_rounds"],
            {"model": 61, "optimizer": 60, "rng": 60, "data": 0},
        )

    def test_multiple_seeds_remain_safe(self) -> None:
        for seed in (7, 42, 101):
            result = run_canonical(seed=seed, steps=300)
            self.assertTrue(result.passed, msg=f"seed {seed} failed: {result.gates}")
            self.assertLessEqual(result.measurement["recovery_latency_ms"], 5_000.0)
            self.assertGreaterEqual(result.measurement["throughput_ratio"], 0.75)
            self.assertLessEqual(result.measurement["p99_ratio"], 1.15)
            self.assertEqual(result.measurement["invariant_violations"], 0)
            legacy = run_legacy_canonical(seed)
            self.assertTrue(legacy.all_pathologies_detected, msg=f"seed {seed} legacy")


if __name__ == "__main__":
    unittest.main()
