"""Audit a hardened PyTorch elastic rendezvous configuration.

The shipped INI file encodes the protocol knobs the validator relies on
(generation fencing, single-flight recovery, atomic four-component
checkpoints, the 5 s recovery budget, SLO ratios and the five memory caps).
"""

from __future__ import annotations

import configparser
from pathlib import Path
from typing import Any, Optional, Union

from .errors import RejectCode


CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "pytorch-elastic-rendezvous-safe.conf"


def _check(checks: list[dict[str, Any]], check_id: str, title: str,
           passed: bool, detail: str, *, expected: Any = None, actual: Any = None) -> None:
    checks.append({
        "id": check_id,
        "title": title,
        "passed": bool(passed),
        "detail": detail,
        "expected": expected,
        "actual": actual,
    })


def audit_config_text(text: str) -> dict[str, Any]:
    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read_string(text)
    except configparser.Error as exc:
        return {
            "ok": False,
            "error_code": RejectCode.CONFIG_INVALID,
            "error": str(exc),
            "checks": [],
        }
    return audit_parser(parser)


def audit_config(path: Union[str, Path, None] = None) -> dict[str, Any]:
    config_path = Path(path) if path is not None else CONFIG_PATH
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        return {
            "ok": False,
            "error_code": RejectCode.CONFIG_INVALID,
            "error": f"cannot read config {config_path}: {exc}",
            "checks": [],
            "path": str(config_path),
        }
    report = audit_config_text(text)
    report["path"] = str(config_path)
    return report


def audit_parser(cfg: configparser.ConfigParser) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def section(name: str) -> configparser.SectionProxy:
        return cfg[name] if cfg.has_section(name) else {}  # type: ignore[return-value]

    job = section("job")
    rdzv = section("rendezvous")
    elastic = section("elastic")
    collective = section("collective")
    ckpt = section("checkpoint")
    recovery = section("recovery")
    slo = section("slo")
    memory = section("memory_caps")

    _check(checks, "job-id-present", "Stable per-job rendezvous id is configured",
           bool(job.get("job_id", "").strip()), f"job_id={job.get('job_id')!r}",
           expected="non-empty", actual=job.get("job_id"))
    backend = job.get("rdzv_backend", "")
    _check(checks, "rdzv-backend-supported", "Rendezvous backend supports CAS/leases",
           backend in {"c10d", "etcd", "static"}, f"rdzv_backend={backend!r}",
           expected="c10d|etcd|static", actual=backend)
    _check(checks, "job-scoped-endpoint", "Each training job uses an isolated rendezvous endpoint",
           job.getboolean("job_scoped_endpoint", fallback=False),
           f"job_scoped_endpoint={job.get('job_scoped_endpoint')!r}", expected=True,
           actual=job.getboolean("job_scoped_endpoint", fallback=False))

    _check(checks, "fencing-enabled", "Generation fencing tokens are enforced",
           rdzv.getboolean("fencing_enabled", fallback=False),
           f"fencing_enabled={rdzv.get('fencing_enabled')!r}", expected=True,
           actual=rdzv.getboolean("fencing_enabled", fallback=False))
    _check(checks, "generation-key", "Session records carry a monotonic generation key",
           bool(rdzv.get("generation_key", "").strip()),
           f"generation_key={rdzv.get('generation_key')!r}", expected="epoch/generation",
           actual=rdzv.get("generation_key"))
    _check(checks, "cas-generation", "Generation bumps use compare-and-swap",
           rdzv.getboolean("monotonic_generation_cas", fallback=False),
           f"monotonic_generation_cas={rdzv.get('monotonic_generation_cas')!r}",
           expected=True, actual=rdzv.getboolean("monotonic_generation_cas", fallback=False))
    _check(checks, "fence-watermark", "New generation raises the fence watermark",
           rdzv.getboolean("fence_watermark_on_new_generation", fallback=False),
           f"fence_watermark_on_new_generation={rdzv.get('fence_watermark_on_new_generation')!r}",
           expected=True,
           actual=rdzv.getboolean("fence_watermark_on_new_generation", fallback=False))
    heartbeat = rdzv.getint("lease_heartbeat_ms", fallback=0)
    _check(checks, "heartbeat-lease-bounded", "Heartbeat lease is positive and <= 5 s",
           0 < heartbeat <= 5_000, f"lease_heartbeat_ms={heartbeat}",
           expected="1..5000", actual=heartbeat)
    detection = rdzv.getint("partition_detection_ms", fallback=0)
    _check(checks, "partition-detection-fast", "Partition detection fits the recovery budget",
           0 < detection <= 1_000, f"partition_detection_ms={detection}",
           expected="1..1000", actual=detection)

    _check(checks, "single-flight-recovery", "Only the coordinator may create a new generation group",
           elastic.getboolean("single_flight_recovery", fallback=False),
           f"single_flight_recovery={elastic.get('single_flight_recovery')!r}", expected=True,
           actual=elastic.getboolean("single_flight_recovery", fallback=False))
    stale_policy = elastic.get("stale_rank_rejoin", "")
    _check(checks, "stale-rank-policy", "Stale same-number ranks are rejected as fenced",
           stale_policy == "reject_fenced", f"stale_rank_rejoin={stale_policy!r}",
           expected="reject_fenced", actual=stale_policy)
    dup_groups = elastic.getint("max_duplicate_groups", fallback=-1)
    _check(checks, "max-duplicate-groups-one", "At most one valid worker group per job",
           dup_groups == 1, f"max_duplicate_groups={dup_groups}", expected=1, actual=dup_groups)
    world = elastic.getint("target_world_size", fallback=0)
    _check(checks, "world-size-positive", "Target world size is positive",
           world > 0, f"target_world_size={world}", expected=">0", actual=world)

    _check(checks, "collective-fence-validation", "Collectives verify fence tokens",
           collective.getboolean("validate_fence_token", fallback=False),
           f"validate_fence_token={collective.get('validate_fence_token')!r}", expected=True,
           actual=collective.getboolean("validate_fence_token", fallback=False))
    coll_timeout = collective.getint("collective_timeout_ms", fallback=0)
    _check(checks, "collective-timeout-bounded", "Collective timeout is bounded for fast recovery",
           0 < coll_timeout <= 2_000, f"collective_timeout_ms={coll_timeout}",
           expected="1..2000", actual=coll_timeout)

    _check(checks, "checkpoint-atomic", "Checkpoint commits are atomic",
           ckpt.getboolean("atomic_commit", fallback=False),
           f"atomic_commit={ckpt.get('atomic_commit')!r}", expected=True,
           actual=ckpt.getboolean("atomic_commit", fallback=False))
    _check(checks, "checkpoint-manifest", "Checkpoints require a manifest commit marker",
           ckpt.getboolean("manifest_required", fallback=False),
           f"manifest_required={ckpt.get('manifest_required')!r}", expected=True,
           actual=ckpt.getboolean("manifest_required", fallback=False))
    components = {c.strip() for c in ckpt.get("components", "").split(",") if c.strip()}
    _check(checks, "checkpoint-four-components", "Manifest binds model/optimizer/rng/data",
           components == {"model", "optimizer", "rng", "data"},
           f"components={sorted(components)}", expected=["data", "model", "optimizer", "rng"],
           actual=sorted(components))
    _check(checks, "checkpoint-same-round", "All components must belong to one round",
           ckpt.getboolean("same_round_required", fallback=False),
           f"same_round_required={ckpt.get('same_round_required')!r}", expected=True,
           actual=ckpt.getboolean("same_round_required", fallback=False))
    publish = ckpt.get("publish_mode", "")
    _check(checks, "checkpoint-atomic-publish", "Publication uses atomic rename/pointer swap",
           publish == "atomic_rename", f"publish_mode={publish!r}",
           expected="atomic_rename", actual=publish)
    keep = ckpt.getint("keep_last_versions", fallback=0)
    _check(checks, "checkpoint-retention-bounded", "Checkpoint reference retention is bounded",
           1 <= keep <= 64, f"keep_last_versions={keep}", expected="1..64", actual=keep)

    budget = recovery.getint("budget_ms", fallback=0)
    target = recovery.getint("target_recovery_ms", fallback=0)
    _check(checks, "recovery-budget-5s", "Recovery budget is at most 5000 ms",
           0 < budget <= 5_000, f"budget_ms={budget}", expected="<=5000", actual=budget)
    _check(checks, "recovery-target-within-budget", "Target recovery fits the budget",
           0 < target <= budget, f"target_recovery_ms={target}, budget_ms={budget}",
           expected=f"<= {budget}", actual=target)

    min_tp = slo.getfloat("min_throughput_ratio", fallback=0.0)
    max_p99 = slo.getfloat("max_p99_ratio", fallback=999.0)
    max_rec = slo.getint("max_recovery_ms", fallback=0)
    min_unaffected = slo.getfloat("min_unaffected_success_ratio", fallback=0.0)
    _check(checks, "slo-throughput-75pct", "Throughput floor is 75% of baseline",
           abs(min_tp - 0.75) < 1e-9 or min_tp >= 0.75,
           f"min_throughput_ratio={min_tp}", expected=0.75, actual=min_tp)
    _check(checks, "slo-p99-15pct", "P99 overhead ceiling is 15%",
           max_p99 <= 1.15, f"max_p99_ratio={max_p99}", expected="<=1.15", actual=max_p99)
    _check(checks, "slo-recovery-5s", "SLO recovery ceiling is 5000 ms",
           max_rec <= 5_000, f"max_recovery_ms={max_rec}", expected="<=5000", actual=max_rec)
    _check(checks, "slo-unaffected-999", "Unaffected-job success floor is 0.999",
           min_unaffected >= 0.999, f"min_unaffected_success_ratio={min_unaffected}",
           expected=">=0.999", actual=min_unaffected)

    cap_specs = {
        "membership_table": ("membership_table_entries", "membership_table_bytes"),
        "rendezvous_sessions": ("rendezvous_sessions_entries", "rendezvous_sessions_bytes"),
        "checkpoint_refs": ("checkpoint_refs_entries", "checkpoint_refs_bytes"),
        "pending_gradients": ("pending_gradients_entries", "pending_gradients_bytes"),
        "waiting_workers": ("waiting_workers_entries", "waiting_workers_bytes"),
    }
    for store_name, (entry_key, byte_key) in cap_specs.items():
        entries = memory.getint(entry_key, fallback=0)
        bytes_limit = memory.getint(byte_key, fallback=0)
        _check(
            checks,
            f"memory-cap-{store_name}",
            f"{store_name} has positive entry and byte caps",
            entries > 0 and bytes_limit > 0,
            f"{entry_key}={entries}, {byte_key}={bytes_limit}",
            expected="positive integers",
            actual={"entries": entries, "bytes": bytes_limit},
        )

    return {
        "ok": all(check["passed"] for check in checks),
        "checks": checks,
        "passed": sum(1 for check in checks if check["passed"]),
        "total": len(checks),
    }
