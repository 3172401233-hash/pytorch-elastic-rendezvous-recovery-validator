import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from pytorch_elastic_rendezvous_recovery_validator.cli import main
from pytorch_elastic_rendezvous_recovery_validator.slo import RecoverySloThresholds, evaluate_slo

ROOT = Path(__file__).resolve().parents[1]


GOOD_MEASUREMENT = {
    "recovery_latency_ms": 1171.0,
    "throughput_ratio": 0.9789,
    "p99_ratio": 1.0143,
    "invariant_violations": 0,
    "active_generation_peak": 1,
    "unaffected_success_ratio": 1.0,
    "memory_caps_enforced": True,
    "memory_within_caps": True,
}


class SloEvaluatorTests(unittest.TestCase):
    def test_good_measurement_passes_all_gates(self) -> None:
        report = evaluate_slo(GOOD_MEASUREMENT, RecoverySloThresholds())
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(len(report["gates"]), 7)

    def test_each_violation_fails_its_gate(self) -> None:
        bad = dict(GOOD_MEASUREMENT)
        bad.update({
            "recovery_latency_ms": 6_000.0,
            "throughput_ratio": 0.70,
            "p99_ratio": 1.30,
            "invariant_violations": 2,
            "active_generation_peak": 2,
            "unaffected_success_ratio": 0.90,
            "memory_caps_enforced": False,
            "memory_within_caps": False,
        })
        report = evaluate_slo(bad)
        self.assertEqual(report["status"], "FAIL")
        failed = {gate["name"] for gate in report["gates"] if not gate["passed"]}
        self.assertEqual(
            failed,
            {
                "failure_recovery_within_5s",
                "throughput_at_least_75pct_baseline",
                "p99_latency_increase_at_most_15pct",
                "safety_invariants_clean",
                "single_active_membership_generation",
                "unaffected_training_jobs_continue",
                "real_bounded_memory_caps",
            },
        )

    def test_boundary_values(self) -> None:
        boundary = dict(GOOD_MEASUREMENT)
        boundary.update({
            "recovery_latency_ms": 5_000.0,
            "throughput_ratio": 0.75,
            "p99_ratio": 1.15,
        })
        report = evaluate_slo(boundary)
        self.assertEqual(report["status"], "PASS")


class CliTests(unittest.TestCase):
    def test_demo_json_exit_zero(self) -> None:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            rc = main(["demo", "--load", "200", "--seed", "81435", "--json"])
        self.assertEqual(rc, 0, msg=buffer.getvalue()[:2000])
        payload = json.loads(buffer.getvalue())
        self.assertTrue(payload["safe"]["passed"])
        self.assertTrue(payload["legacy"]["all_pathologies_detected"])

    def test_acceptance_writes_pass_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "report.json"
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                rc = main([
                    "acceptance", "--output", str(output),
                    "--load", "200", "--seeds", "81435", "--quiet",
                ])
            self.assertEqual(rc, 0, msg=buffer.getvalue()[:2000])
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["seeds"], [81435])
            self.assertEqual(len(report["seed_results"]), 1)

    def test_pressure_cli(self) -> None:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            rc = main(["pressure", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buffer.getvalue())
        self.assertEqual(payload["status"], "PASS")

    def test_check_slo_example_file(self) -> None:
        example = ROOT / "examples" / "slo-measurement.json"
        self.assertTrue(example.exists())
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            rc = main(["check-slo", "--input", str(example)])
        self.assertEqual(rc, 0, msg=buffer.getvalue()[:2000])

    def test_audit_shipped_config(self) -> None:
        config = ROOT / "configs" / "pytorch-elastic-rendezvous-safe.conf"
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            rc = main(["audit-config", "--input", str(config)])
        self.assertEqual(rc, 0, msg=buffer.getvalue()[:2000])

    def test_audit_bad_config_fails(self) -> None:
        bad = """
[job]
job_id = bad
rdzv_backend = weird
job_scoped_endpoint = false
[rendezvous]
fencing_enabled = false
generation_key =
monotonic_generation_cas = false
fence_watermark_on_new_generation = false
lease_heartbeat_ms = 99999
partition_detection_ms = 99999
[elastic]
single_flight_recovery = false
stale_rank_rejoin = admit_same_rank
max_duplicate_groups = 5
target_world_size = 0
[collective]
validate_fence_token = false
collective_timeout_ms = 99999
[checkpoint]
atomic_commit = false
manifest_required = false
components = model
same_round_required = false
publish_mode = loose_copy
keep_last_versions = 0
[recovery]
budget_ms = 9000
target_recovery_ms = 8000
[slo]
min_throughput_ratio = 0.5
max_p99_ratio = 2.0
max_recovery_ms = 9000
min_unaffected_success_ratio = 0.5
[memory_caps]
membership_table_entries = 0
membership_table_bytes = 0
rendezvous_sessions_entries = 1
rendezvous_sessions_bytes = 1
checkpoint_refs_entries = 1
checkpoint_refs_bytes = 1
pending_gradients_entries = 1
pending_gradients_bytes = 1
waiting_workers_entries = 1
waiting_workers_bytes = 1
"""
        with tempfile.NamedTemporaryFile("w", suffix=".conf", delete=False) as handle:
            handle.write(bad)
            path = handle.name
        try:
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                rc = main(["audit-config", "--input", path])
            self.assertEqual(rc, 1)
            report = json.loads(buffer.getvalue())
            self.assertFalse(report["ok"])
            self.assertLess(report["passed"], report["total"])
        finally:
            Path(path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
