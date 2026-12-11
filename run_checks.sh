#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python3}"

echo "== compileall =="
"$PYTHON_BIN" -m compileall -q pytorch_elastic_rendezvous_recovery_validator tests run_validator.py

echo "== unittest =="
"$PYTHON_BIN" -m unittest discover -s tests -p 'test_*.py' -v

echo "== bounded-memory pressure =="
"$PYTHON_BIN" -m pytorch_elastic_rendezvous_recovery_validator pressure

echo "== acceptance =="
"$PYTHON_BIN" -m pytorch_elastic_rendezvous_recovery_validator acceptance \
  --output artifacts/acceptance-report.json \
  --load 4000 \
  --seeds 81435

echo "== config audit =="
"$PYTHON_BIN" -m pytorch_elastic_rendezvous_recovery_validator audit-config \
  --input configs/pytorch-elastic-rendezvous-safe.conf

echo "== demo smoke =="
"$PYTHON_BIN" -m pytorch_elastic_rendezvous_recovery_validator demo --load 300 --seed 81435

echo "All PyTorch elastic rendezvous recovery validator checks passed."
