#!/usr/bin/env bash
# One-shot setup + smoke test on the Ubuntu test machine.
#   scripts/setup_ubuntu.sh            # from the repo root
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== venv + install"
python3 -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -e .

echo "== synthetic messy scans"
.venv/bin/python tests/make_test_glbs.py tests/scans

echo "== benchmark (expect 6/6 pass, 6/6 deterministic)"
.venv/bin/scan2sim bench tests/scans -o out_synthetic --determinism
sed -n '/## Summary/,$p' out_synthetic/BENCHMARK.md

echo "== real MCP stdio call (expect status: success)"
.venv/bin/python tests/mcp_client_test.py tests/scans/mug.glb 2>/dev/null | tail -20

echo "== point bench/mcp_scan2sim.json at this venv"
sed -i "s#\"command\": \".*\"#\"command\": \"$(pwd)/.venv/bin/python\"#" bench/mcp_scan2sim.json
cat bench/mcp_scan2sim.json

echo "== locating Isaac Sim's python.sh"
ISAAC=$(ls -d ~/isaacsim/python.sh 2>/dev/null || find / -name python.sh -path "*isaac*" 2>/dev/null | head -1 || true)
echo "ISAAC=${ISAAC:-not found}"
echo
echo "Next: put real GLBs in scans_real/ and follow TOMORROW.md step 3."
