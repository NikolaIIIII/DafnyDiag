#!/usr/bin/env bash
# DafnyDiag: One-click runner.
#
# Usage:
#   bash run.sh check                   # Verify environment
#   bash run.sh analyze <file.dfy>      # Analyze single file
#   bash run.sh demo                    # Run on synthetic benchmark (quick demo)
#   bash run.sh evaluate                # Run full evaluation on synthetic dataset
#   bash run.sh ablation [--max N]      # Run ablation study (N samples)
#   bash run.sh collect [--ironfleet..] # Clone & collect real benchmark projects
#   bash run.sh batch   <dir/>          # Batch analyze a directory
#
# LLM options (optional, add to any command):
#   --llm anthropic   (needs ANTHROPIC_API_KEY env var)
#   --llm openai      (needs OPENAI_API_KEY env var)

set -euo pipefail
PROJ="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJ"

# ── Colours ────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
BLUE='\033[0;34m'; BOLD='\033[1m'; NC='\033[0m'

info()    { echo -e "${BLUE}[INFO]${NC}  $*"; }
ok()      { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
err()     { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }
section() { echo -e "\n${BOLD}$*${NC}"; echo -e "${BOLD}$(echo "$*" | tr -c '\n' '=')${NC}"; }

# ── Defaults ───────────────────────────────────────────────────────
CMD="${1:-help}"
shift || true
LLM="none"
TIMEOUT=30
MAX_SAMPLES=""
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --llm)       LLM="$2";           shift 2 ;;
    --timeout)   TIMEOUT="$2";       shift 2 ;;
    --max)       MAX_SAMPLES="$2";   shift 2 ;;
    *)           EXTRA_ARGS="$EXTRA_ARGS $1"; shift ;;
  esac
done

PYTHON="${PYTHON:-python3}"
DAFNY="${DAFNY_PATH:-dafny}"

# ── Commands ───────────────────────────────────────────────────────

check_env() {
  section "Environment Check"
  local ok=true

  echo -n "  Dafny:   "
  if command -v "$DAFNY" &>/dev/null; then
    ok "$($DAFNY --version 2>&1 | head -1)"
  else
    warn "NOT FOUND (install from https://github.com/dafny-lang/dafny/releases)"
    ok=false
  fi

  echo -n "  .NET:    "
  if command -v dotnet &>/dev/null; then
    ok "$(dotnet --version)"
  else
    warn "NOT FOUND (required by Dafny)"
    ok=false
  fi

  echo -n "  Z3:      "
  if command -v z3 &>/dev/null; then
    ok "$(z3 --version | head -1)"
  else
    # Z3 bundled with Dafny
    Z3_BUNDLED=$(find ~/.dotnet -name "z3" -type f 2>/dev/null | head -1)
    if [ -n "$Z3_BUNDLED" ]; then
      ok "bundled with Dafny ($Z3_BUNDLED)"
    else
      warn "NOT FOUND (usually bundled with Dafny)"
    fi
  fi

  echo -n "  Python:  "
  if command -v "$PYTHON" &>/dev/null; then
    ok "$($PYTHON --version)"
  else
    warn "NOT FOUND"
    ok=false
  fi

  echo -n "  Dataset: "
  if [ -f "dataset/full_dataset.json" ]; then
    N=$(python3 -c "import json; d=json.load(open('dataset/full_dataset.json')); print(len(d))")
    ok "$N samples in dataset/full_dataset.json"
  else
    warn "Not found (run: bash run.sh demo)"
  fi

  echo -n "  LLM:     "
  if [ "$LLM" = "none" ]; then
    info "disabled (use --llm anthropic/openai to enable)"
  elif [ "$LLM" = "anthropic" ]; then
    if [ -n "${ANTHROPIC_API_KEY:-}" ]; then
      ok "Anthropic (key set)"
    else
      warn "Anthropic – ANTHROPIC_API_KEY not set"
    fi
  elif [ "$LLM" = "openai" ]; then
    if [ -n "${OPENAI_API_KEY:-}" ]; then
      ok "OpenAI (key set)"
    else
      warn "OpenAI – OPENAI_API_KEY not set"
    fi
  fi

  section "DafnyDiag v1.0 – ready"
}

run_demo() {
  section "DafnyDiag Demo: Synthetic Benchmark"
  info "Analyzing 3 sample files (one per major category)..."

  SAMPLES=(
    "benchmarks/synthetic/cat1_loop_invariant/array_copy.dfy"
    "benchmarks/synthetic/cat2_quantifier_trigger/complex_forall.dfy"
    "benchmarks/synthetic/cat4_missing_lemma/power_lemma.dfy"
  )

  for SAMPLE in "${SAMPLES[@]}"; do
    if [ -f "$SAMPLE" ]; then
      info "Analyzing: $SAMPLE"
      if $PYTHON -m dafnydiag analyze "$SAMPLE" \
        --output-dir "evaluation/demo/$(basename $SAMPLE .dfy)" \
        --timeout "$TIMEOUT" \
        --llm "$LLM" \
        --dafny "$DAFNY"; then
        ok "Analysis completed: $SAMPLE"
      else
        warn "Analysis returned a non-zero status for $SAMPLE; keeping the diagnosis report"
      fi
      echo ""
    fi
  done
  ok "Demo complete. Results in evaluation/demo/"
}

run_evaluate() {
  section "DafnyDiag Full Evaluation"
  info "Running evaluation on synthetic dataset..."

  $PYTHON scripts/evaluate.py \
    --dataset dataset/full_dataset.json \
    --output  evaluation/metrics.json \
    --dafny   "$DAFNY"

  ok "Metrics saved: evaluation/metrics.json"
}

run_ablation() {
  section "DafnyDiag Ablation Study"
  MAX_FLAG=""
  [ -n "$MAX_SAMPLES" ] && MAX_FLAG="--max-samples $MAX_SAMPLES"

  $PYTHON scripts/run_ablation.py \
    --dataset    dataset/full_dataset.json \
    --output-dir evaluation/ablation \
    --llm        "$LLM" \
    --timeout    "$TIMEOUT" \
    --dafny      "$DAFNY" \
    $MAX_FLAG

  ok "Ablation results saved: evaluation/ablation/"
}

run_analyze() {
  local DFY_FILE="${1:-}"
  [ -z "$DFY_FILE" ] && err "Usage: bash run.sh analyze <file.dfy>"
  [ -f "$DFY_FILE" ]  || err "File not found: $DFY_FILE"

  $PYTHON -m dafnydiag analyze "$DFY_FILE" \
    --output-dir "evaluation/analyze_$(basename $DFY_FILE .dfy)" \
    --timeout "$TIMEOUT" \
    --llm "$LLM" \
    --auto-repair \
    --dafny "$DAFNY"
}

run_batch() {
  local DFY_DIR="${1:-}"
  [ -z "$DFY_DIR" ] && err "Usage: bash run.sh batch <dir/>"
  [ -d "$DFY_DIR" ]  || err "Directory not found: $DFY_DIR"

  $PYTHON -m dafnydiag batch "$DFY_DIR" \
    --output-dir "evaluation/batch_$(date +%Y%m%d_%H%M%S)" \
    --timeout "$TIMEOUT" \
    --llm "$LLM" \
    --dafny "$DAFNY"
}

run_collect() {
  section "Collecting Real Benchmark Projects"
  bash scripts/collect_benchmarks.sh $EXTRA_ARGS
}

show_help() {
  cat << 'HELP'
DafnyDiag – Automated Dafny Verification Timeout Diagnosis

USAGE:
  bash run.sh <command> [options]

COMMANDS:
  check               Verify environment (Dafny, .NET, Z3, Python)
  demo                Analyze 3 synthetic samples (fast demo)
  evaluate            Run full evaluation on synthetic dataset
  ablation [--max N]  Run ablation study (optionally limit to N samples)
  analyze <file.dfy>  Analyze a single file (with auto-repair)
  batch   <dir/>      Analyze all .dfy files in a directory
  collect [flags]     Clone real benchmark repos (see below)

OPTIONS:
  --llm anthropic|openai  Enable LLM suggestions (needs API key)
  --timeout N             Seconds per VC (default: 30)
  --max N                 Limit samples for ablation

COLLECT FLAGS:
  --ironfleet  Clone IronFleet (Microsoft Ironclad)
  --daisynfs   Clone DaisyNFS
  --aws        Clone AWS Encryption SDK
  --stdlib     Clone Dafny standard library

ENVIRONMENT:
  ANTHROPIC_API_KEY   Anthropic API key (for --llm anthropic)
  OPENAI_API_KEY      OpenAI API key (for --llm openai)
  DAFNY_PATH          Path to dafny binary (default: dafny)
  PYTHON              Path to python3 (default: python3)

EXAMPLES:
  bash run.sh check
  bash run.sh demo
  bash run.sh analyze benchmarks/synthetic/cat1_loop_invariant/array_copy.dfy
  bash run.sh ablation --max 10
  bash run.sh evaluate
  ANTHROPIC_API_KEY=<your-key> bash run.sh analyze my_file.dfy --llm anthropic
HELP
}

# ── Dispatch ───────────────────────────────────────────────────────

case "$CMD" in
  check)    check_env ;;
  demo)     check_env; run_demo ;;
  evaluate) run_evaluate ;;
  ablation) run_ablation ;;
  analyze)  run_analyze $EXTRA_ARGS ;;
  batch)    run_batch $EXTRA_ARGS ;;
  collect)  run_collect ;;
  help|--help|-h) show_help ;;
  *)        err "Unknown command: $CMD (try: bash run.sh help)" ;;
esac
