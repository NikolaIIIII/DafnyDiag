#!/usr/bin/env bash
# DafnyDiag: Clone and prepare real benchmark projects.
#
# Projects:
#   IronFleet   – distributed systems (Paxos, KV store) – Dafny 3.x syntax
#   DaisyNFS    – crash-safe file system – Dafny 4.x compatible
#   AWS ESDK    – encryption SDK – Dafny 4.x compatible
#   Dafny stdlib – standard libraries + test suite
#
# Usage: bash scripts/collect_benchmarks.sh [--ironfleet] [--daisynfs] [--aws] [--stdlib]

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJ_ROOT="$(dirname "$SCRIPT_DIR")"
BENCH_DIR="$PROJ_ROOT/benchmarks/real"

mkdir -p "$BENCH_DIR"
cd "$BENCH_DIR"

DO_ALL=true
DO_IRONFLEET=false
DO_DAISYNFS=false
DO_AWS=false
DO_STDLIB=false

for arg in "$@"; do
  DO_ALL=false
  case "$arg" in
    --ironfleet) DO_IRONFLEET=true ;;
    --daisynfs)  DO_DAISYNFS=true  ;;
    --aws)       DO_AWS=true       ;;
    --stdlib)    DO_STDLIB=true    ;;
  esac
done

$DO_ALL && DO_IRONFLEET=true DO_DAISYNFS=true DO_AWS=true DO_STDLIB=true

echo "=== DafnyDiag: Collecting Benchmark Projects ==="
echo "Target: $BENCH_DIR"

# ── IronFleet ─────────────────────────────────────────────────────
if $DO_IRONFLEET; then
  echo ""
  echo "[1/4] IronFleet (Microsoft Ironclad)"
  if [ -d "Ironclad/.git" ]; then
    echo "  Already cloned, pulling..."
    cd Ironclad && git pull --quiet && cd ..
  else
    git clone --depth=1 https://github.com/microsoft/Ironclad.git
  fi
  echo "  Dafny files:"
  find Ironclad/ironfleet/src/Dafny -name "*.dfy" | wc -l
  echo ""
  echo "  NOTE: IronFleet targets Dafny 3.4.x."
  echo "  To run with Dafny 4.x, use: --function-syntax:3 --quantifier-syntax:3"
fi

# ── DaisyNFS ──────────────────────────────────────────────────────
if $DO_DAISYNFS; then
  echo ""
  echo "[2/4] DaisyNFS (MIT PDOS)"
  if [ -d "daisy-nfsd/.git" ]; then
    cd daisy-nfsd && git pull --quiet && cd ..
  else
    git clone --depth=1 https://github.com/mit-pdos/daisy-nfsd.git
  fi
  echo "  Dafny files:"
  find daisy-nfsd/src -name "*.dfy" | wc -l
fi

# ── AWS Encryption SDK ────────────────────────────────────────────
if $DO_AWS; then
  echo ""
  echo "[3/4] AWS Encryption SDK for Dafny"
  if [ -d "aws-encryption-sdk/.git" ]; then
    cd aws-encryption-sdk && git pull --quiet && cd ..
  else
    git clone --depth=1 --recursive \
      https://github.com/aws/aws-encryption-sdk.git
  fi
  echo "  Dafny files:"
  find aws-encryption-sdk -name "*.dfy" 2>/dev/null | wc -l
fi

# ── Dafny Standard Library + Test Suite ──────────────────────────
if $DO_STDLIB; then
  echo ""
  echo "[4/4] Dafny official repo (stdlib + tests)"
  if [ -d "dafny-source/.git" ]; then
    cd dafny-source && git pull --quiet && cd ..
  else
    git clone --depth=1 https://github.com/dafny-lang/dafny.git dafny-source
  fi
  echo "  Stdlib files:"
  find dafny-source/Source/DafnyStandardLibraries -name "*.dfy" | wc -l
  echo "  Test files:"
  find dafny-source/Test -name "*.dfy" | wc -l
fi

echo ""
echo "=== Collection complete ==="
echo "Run verification with:"
echo "  bash scripts/run_verification.sh $BENCH_DIR <output_dir> [timeout_secs]"
