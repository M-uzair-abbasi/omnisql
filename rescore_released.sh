#!/usr/bin/env bash
# Re-score the authors' released OmniSQL predictions with the paper's official scorers. CPU only.
#
#   ./rescore_released.sh                            # OmniSQL-7B, all nine benchmarks
#   ./rescore_released.sh 7B 14B 32B                 # all three sizes, plus a side-by-side table
#   BENCHMARKS="ehrsql bird_dev" ./rescore_released.sh 7B    # only some benchmarks
#
# Run ./setup_cpu.sh (or ./setup_gpu.sh) once first: it downloads the databases and scorers.
# Safe to re-run: imported files and finished scores are skipped.
set -euo pipefail
cd "$(dirname "$0")"

PY=".venv/bin/python"
[ -x "$PY" ] || { echo "No .venv yet: run ./setup_cpu.sh first."; exit 1; }
SIZES=("$@")
[ ${#SIZES[@]} -gt 0 ] || SIZES=(7B)
BENCH_ARGS=()
# shellcheck disable=SC2206  # split the list on spaces on purpose
[ -n "${BENCHMARKS:-}" ] && BENCH_ARGS=(--benchmarks $BENCHMARKS)

"$PY" -I scripts/import_released.py --sizes "${SIZES[@]}" "${BENCH_ARGS[@]}"

DIRS=()
for size in "${SIZES[@]}"; do
  printf '\n== scoring OmniSQL-%s (the authors'"'"' predictions)\n' "$size"
  "$PY" -I scripts/run_eval.py score --run-name "OmniSQL-$size-released" "${BENCH_ARGS[@]}"
  DIRS+=("results/OmniSQL-$size-released")
done

"$PY" -I scripts/make_report.py "${DIRS[@]}" --summary results/SUMMARY-released.md >/dev/null
echo
printf 'report -> %s/RESULTS.md\n' "${DIRS[@]}"
echo "side-by-side table -> results/SUMMARY-released.md"
