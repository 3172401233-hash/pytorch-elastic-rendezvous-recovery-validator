"""Command line interface for the rendezvous recovery validator."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from .config_audit import audit_config
from .legacy import run_legacy_canonical
from .scenario import run_acceptance, run_canonical, run_pressure
from .slo import evaluate_slo


def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False))


def _parse_seeds(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pytorch-elastic-rendezvous-recovery-validator",
        description=(
            "Deterministic validator for elastic rendezvous partition, generation "
            "fencing and atomic checkpoint recovery safety/SLO."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="Run the canonical incident and negative control.")
    demo.add_argument("--load", type=int, default=300, help="Training rounds per job.")
    demo.add_argument("--seed", type=int, default=81435)
    demo.add_argument("--json", action="store_true", help="Print machine-readable summary.")

    acceptance = subparsers.add_parser("acceptance", help="Run gates, pressure and audit.")
    acceptance.add_argument("--output", default="artifacts/acceptance-report.json")
    acceptance.add_argument("--load", type=int, default=4_000)
    acceptance.add_argument("--seeds", default="81435")
    acceptance.add_argument("--quiet", action="store_true")

    pressure = subparsers.add_parser("pressure", help="Fill all five bounded stores.")
    pressure.add_argument("--json", action="store_true")

    benchmark = subparsers.add_parser("benchmark", help="Compare safe vs baseline timing.")
    benchmark.add_argument("--steps", type=int, default=2_000)
    benchmark.add_argument("--seed", type=int, default=81435)
    benchmark.add_argument("--json", action="store_true")

    check_slo = subparsers.add_parser("check-slo", help="Evaluate an SLO measurement JSON file.")
    check_slo.add_argument("--input", required=True)

    audit = subparsers.add_parser("audit-config", help="Audit a rendezvous config file.")
    audit.add_argument("--input", default=None, help="Config path (default: shipped safe config).")

    return parser


def _cmd_demo(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    safe = run_canonical(seed=args.seed, steps=args.load)
    legacy = run_legacy_canonical(seed=args.seed)
    elapsed = round(time.perf_counter() - started, 3)
    if args.json:
        _print_json({
            "safe": safe.to_dict(),
            "legacy": legacy.to_dict(),
            "elapsed_seconds": elapsed,
        })
    else:
        print("PyTorch elastic rendezvous recovery canonical validation")
        print(f"safe status: {safe.status} ({len(safe.gates)} gates)")
        for gate in safe.gates:
            mark = "PASS" if gate["passed"] else "FAIL"
            print(f"  [{mark}] {gate['name']}: {gate.get('actual_ms', gate.get('actual_ratio', gate.get('actual', '')))}")
        m = safe.measurement
        print(
            f"recovery={m['recovery_latency_ms']}ms (limit 5000) "
            f"throughput_ratio={m['throughput_ratio']:.4f} (floor 0.75) "
            f"p99_ratio={m['p99_ratio']:.4f} (ceiling 1.15) "
            f"violations={m['invariant_violations']} "
            f"unaffected={m['unaffected_success_ratio']:.4f}"
        )
        print(
            f"blocked attacks={m['attacks_blocked']} "
            f"rejections={safe.rejections}"
        )
        print(
            f"legacy negative control: "
            f"{sum(legacy.pathologies.values())}/{len(legacy.pathologies)} pathologies detected, "
            f"violations={legacy.violation_count()}"
        )
        print(f"elapsed wall time: {elapsed}s")
    return 0 if safe.passed and legacy.all_pathologies_detected else 1


def _cmd_acceptance(args: argparse.Namespace) -> int:
    seeds = _parse_seeds(args.seeds)
    report = run_acceptance(output=args.output, load=args.load, seeds=seeds)
    if not args.quiet:
        print(f"Acceptance status: {report['status']} "
              f"(elapsed {report['elapsed_seconds']}s, seeds={report['seeds']}, load={report['load_steps_per_seed']})")
        for gate in report["gates"]:
            mark = "PASS" if gate["passed"] else "FAIL"
            print(f"  [{mark}] {gate['name']}")
        print("checks:")
        for check in report["checks"]:
            mark = "PASS" if check["passed"] else "FAIL"
            print(f"  [{mark}] {check['id']}: {check['detail']}")
        print(f"report written to {args.output}")
    return 0 if report["status"] == "PASS" else 1


def _cmd_pressure(args: argparse.Namespace) -> int:
    report = run_pressure()
    if args.json:
        _print_json(report)
    else:
        print(f"Pressure status: {report['status']}")
        for check in report["checks"]:
            usage = check["usage"]
            rejection = check["rejection"] or {}
            print(
                f"  [{'PASS' if check['enforced'] else 'FAIL'}] {check['store']}: "
                f"entries={usage['entries']}/{usage['max_entries']} "
                f"bytes={usage['estimated_bytes']}/{usage['max_bytes']} "
                f"reject_kind={rejection.get('kind')} "
                f"rejections={usage['insert_rejections']} evictions={usage['evictions']}"
            )
    return 0 if report["status"] == "PASS" else 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    result = run_canonical(seed=args.seed, steps=args.steps)
    if args.json:
        _print_json({
            "seed": args.seed,
            "steps": args.steps,
            "measurement": result.measurement,
            "slo_status": evaluate_slo(result.measurement)["status"],
        })
    else:
        m = result.measurement
        print(f"Benchmark seed={args.seed} steps={args.steps}")
        print(f"  baseline p99={m['baseline_p99_ms']}ms mean={m['baseline_mean_ms']}ms")
        print(f"  safe     p99={m['safe_p99_ms']}ms mean={m['safe_mean_ms']}ms")
        print(f"  p99 ratio={m['p99_ratio']:.4f} (ceiling 1.15)")
        print(f"  throughput ratio={m['throughput_ratio']:.4f} (floor 0.75)")
        print(f"  recovery={m['recovery_latency_ms']}ms (limit 5000)")
        print(f"  status={result.status}")
    return 0 if result.passed else 1


def _cmd_check_slo(args: argparse.Namespace) -> int:
    path = Path(args.input)
    measurement = json.loads(path.read_text(encoding="utf-8"))
    report = evaluate_slo(measurement)
    _print_json(report)
    return 0 if report["status"] == "PASS" else 1


def _cmd_audit_config(args: argparse.Namespace) -> int:
    report = audit_config(args.input)
    _print_json(report)
    return 0 if report["ok"] else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "demo": _cmd_demo,
        "acceptance": _cmd_acceptance,
        "pressure": _cmd_pressure,
        "benchmark": _cmd_benchmark,
        "check-slo": _cmd_check_slo,
        "audit-config": _cmd_audit_config,
    }
    try:
        return handlers[args.command](args)
    except BrokenPipeError:  # pragma: no cover
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI top-level guard
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
