#!/usr/bin/env bash
# DafnyDiag: Batch verification script for benchmark collection.
#
# Runs Dafny 4.x on all .dfy files in a directory, exports CSV logs,
# and identifies timeout/failure cases for the DafnyDiag dataset.
#
# Usage:
#   bash scripts/run_verification.sh <input_dir_or_file> <output_dir> [timeout_secs]
#
# Outputs per file (in <output_dir>/<basename>/):
#   results.csv      – machine-readable outcomes (Dafny 4.x --log-format csv)
#   results.txt      – per-assertion detail
#   stdout.txt/stderr.txt – raw output
#   meta.json        – metadata (file, exit_code, elapsed_ms, dafny_version)

set -euo pipefail

INPUT="${1:?Usage: $0 <input_dir_or_file> <output_dir> [timeout_secs]}"
OUTPUT_DIR="${2:?Usage: $0 <input_dir_or_file> <output_dir> [timeout_secs]}"
TIMEOUT="${3:-30}"

DAFNY="${DAFNY_PATH:-dafny}"
CORES="${CORES:-4}"

mkdir -p "$OUTPUT_DIR"

# Collect .dfy files
if [ -d "$INPUT" ]; then
  DFY_FILES=$(find "$INPUT" -name "*.dfy" -not -name "*_fixed.dfy" | sort)
else
  DFY_FILES="$INPUT"
fi

TOTAL=$(echo "$DFY_FILES" | grep -c ".dfy" || true)
COUNT=0
TIMEOUT_COUNT=0

echo "=== DafnyDiag Batch Verification ==="
echo "  Input:   $INPUT"
echo "  Output:  $OUTPUT_DIR"
echo "  Timeout: ${TIMEOUT}s per VC"
echo "  Dafny:   $($DAFNY --version 2>&1 | head -1)"
echo "  Files:   $TOTAL"
echo ""

for DFY_FILE in $DFY_FILES; do
  COUNT=$((COUNT + 1))
  BASENAME=$(basename "$DFY_FILE" .dfy | tr '/' '_')
  RESULT_DIR="$OUTPUT_DIR/$BASENAME"
  mkdir -p "$RESULT_DIR"

  echo "[$COUNT/$TOTAL] $(basename $DFY_FILE)"

  START_NS=$(date +%s%N 2>/dev/null || date +%s)

  "$DAFNY" verify \
    --verification-time-limit:"$TIMEOUT" \
    --cores:"$CORES" \
    --log-format "csv;LogFileName=$RESULT_DIR/results.csv" \
    --log-format "text;LogFileName=$RESULT_DIR/results.txt" \
    "$DFY_FILE" \
    > "$RESULT_DIR/stdout.txt" 2> "$RESULT_DIR/stderr.txt" || true

  EXIT_CODE=$?

  END_NS=$(date +%s%N 2>/dev/null || date +%s)
  if [ ${#START_NS} -gt 10 ]; then
    ELAPSED_MS=$(( (END_NS - START_NS) / 1000000 ))
  else
    ELAPSED_MS=$(( (END_NS - START_NS) * 1000 ))
  fi

  # Write meta.json
  cat > "$RESULT_DIR/meta.json" << METAEOF
{
  "file": "$DFY_FILE",
  "exit_code": $EXIT_CODE,
  "elapsed_ms": $ELAPSED_MS,
  "timeout_setting": $TIMEOUT,
  "dafny_version": "$($DAFNY --version 2>&1 | head -1 | tr -d '\n')",
  "timestamp": "$(date -Iseconds)"
}
METAEOF

  # Check for failures
  if grep -qi "timed out\|inconclusive\|out of resource\|Error\|error" \
       "$RESULT_DIR/stdout.txt" "$RESULT_DIR/stderr.txt" 2>/dev/null; then
    echo "  [!] FAIL: $DFY_FILE"
    echo "$DFY_FILE" >> "$OUTPUT_DIR/timeout_files.txt"
    TIMEOUT_COUNT=$((TIMEOUT_COUNT + 1))
  fi
done

echo ""
echo "=== Summary ==="
echo "  Total:     $TOTAL"
echo "  With failures: $TIMEOUT_COUNT"
if [ -f "$OUTPUT_DIR/timeout_files.txt" ]; then
  echo "  Failure list: $OUTPUT_DIR/timeout_files.txt"
fi
echo ""
echo "Next: python scripts/collect_dataset.py --results-dir $OUTPUT_DIR"
