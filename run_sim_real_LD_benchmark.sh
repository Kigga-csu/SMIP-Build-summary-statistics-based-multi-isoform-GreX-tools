#!/usr/bin/env bash
# run_sim_real_LD_benchmark.sh — end-to-end isoTWAS benchmark on real-LD sim
#
# Usage:
#   bash run_sim_real_LD_benchmark.sh \
#     --geno-path      /path/to/07_final_snp_matrixeqtl_data.txt \
#     --positions-path /path/to/11_snp_positions_final_data.txt \
#     [--out-dir       benchmark/]          \
#     [--n-rep         5]                   \
#     [--cores         1]                   \
#     [--n-tr          1500]                \
#     [--n-te          1000]                \
#     [--sim-source    isotwas|ar]          \
#     [--skip-analysis]
#
# Environment variable overrides (lower priority than CLI flags):
#   GENO_PATH, POSITIONS_PATH, OUT_DIR, N_REP, CORES, N_TR, N_TE, SIM_SOURCE
#
# Parameter grid: FULL FACTORIAL (288 configs) built inside criterion_benchmark.R
#   h2 {0.05,0.10,0.25,0.50} × p_causal {0.005,0.01,0.05,0.10} ×
#   p_share {0,0.5,1} × K {2,5,10} × eqtl_nongenetic_corr {0.10,0.25}.
#   (p fixed at 500.)  Models: IndivEN.5cv, MVSuSiE.fixed, SuSiE.fixed,
#   SuSiE_inf.fixed, UniEN.ebic, SG_explicit{ebic,oracle},
#   SG_decoupled{ebic,oracle}.  MVSuSiE_SR, MRMASHR & MRCE removed.
#   Dep-gated models (MVSuSiE/SuSiE/SuSiE_inf/IndivEN) skip if pkg absent.
#
# NOTE: the parameter grid changed — DELETE any stale checkpoint before a fresh
#   run, else resume (keyed on config id + row count) will mix old/new data:
#     rm -f OUT_DIR/criterion_calibration_v2_partial.csv
#
# Outputs (all under OUT_DIR):
#   1. criterion_benchmark.R   → OUT_DIR/criterion_calibration_v2.csv
#                              + OUT_DIR/criterion_calibration_v2_partial.csv (checkpoint)
#   2. criterion_calibration_analysis.R → OUT_DIR/figs/benchmark_r2_facet.svg
#                                          OUT_DIR/figs/benchmark_f1_facet.svg
#                                          OUT_DIR/figs/per_config/cfgNNN.svg (one per config)
#                                          OUT_DIR/criterion_calibration_metrics.csv
#                                          OUT_DIR/criterion_calibration_report.md
#      (SVG first; falls back to .pdf if svglite / cairo is unavailable.)
#   3. OUT_DIR/benchmark_v2.log  (combined run log)

set -euo pipefail

# ── Defaults (env-var overrides, then CLI overrides) ──────────────────────────
GENO_PATH="${GENO_PATH:-}"
POSITIONS_PATH="${POSITIONS_PATH:-}"
OUT_DIR="${OUT_DIR:-benchmark}"
N_REP="${N_REP:-5}"
CORES="${CORES:-1}"
N_TR="${N_TR:-1500}"
N_TE="${N_TE:-1000}"
SIM_SOURCE="${SIM_SOURCE:-isotwas}"
SKIP_ANALYSIS=0

# ── Parse CLI ─────────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case "$1" in
    --geno-path)       GENO_PATH="$2";       shift 2 ;;
    --positions-path)  POSITIONS_PATH="$2";  shift 2 ;;
    --out-dir)         OUT_DIR="$2";         shift 2 ;;
    --n-rep)           N_REP="$2";           shift 2 ;;
    --cores)           CORES="$2";           shift 2 ;;
    --n-tr)            N_TR="$2";            shift 2 ;;
    --n-te)            N_TE="$2";            shift 2 ;;
    --sim-source)      SIM_SOURCE="$2";      shift 2 ;;
    --skip-analysis)   SKIP_ANALYSIS=1;      shift   ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

# ── Validate required args for isotwas mode ───────────────────────────────────
if [[ "$SIM_SOURCE" == "isotwas" ]]; then
  if [[ -z "$GENO_PATH" ]]; then
    echo "ERROR: --geno-path is required for --sim-source isotwas" >&2
    echo "       (or set env var GENO_PATH)" >&2
    exit 1
  fi
  if [[ -z "$POSITIONS_PATH" ]]; then
    echo "ERROR: --positions-path is required for --sim-source isotwas" >&2
    echo "       (or set env var POSITIONS_PATH)" >&2
    exit 1
  fi
fi

# ── Resolve script directory → project root ───────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$SCRIPT_DIR"

# Walk up to find smipR.R (handles running from a subdir or symlinked location)
while [[ ! -f "$ROOT_DIR/smipR.R" ]] && [[ "$ROOT_DIR" != "/" ]]; do
  ROOT_DIR="$(dirname "$ROOT_DIR")"
done

if [[ ! -f "$ROOT_DIR/smipR.R" ]]; then
  echo "ERROR: could not locate project root (smipR.R not found)" >&2
  exit 1
fi

# Resolve OUT_DIR relative to project root if not absolute
if [[ "$OUT_DIR" != /* ]]; then
  OUT_DIR="$ROOT_DIR/$OUT_DIR"
fi

mkdir -p "$OUT_DIR/figs/per_config"

# ── Log file ──────────────────────────────────────────────────────────────────
LOG="$OUT_DIR/benchmark_v2.log"
echo "=== run_sim_real_LD_benchmark.sh started at $(date) ===" | tee -a "$LOG"
echo "  ROOT:        $ROOT_DIR"                   | tee -a "$LOG"
echo "  OUT_DIR:     $OUT_DIR"                    | tee -a "$LOG"
echo "  SIM_SOURCE:  $SIM_SOURCE"                 | tee -a "$LOG"
echo "  N_REP:       $N_REP"                      | tee -a "$LOG"
echo "  CORES:       $CORES"                      | tee -a "$LOG"
echo "  N_TR:        $N_TR"                       | tee -a "$LOG"
echo "  N_TE:        $N_TE"                       | tee -a "$LOG"
[[ -n "$GENO_PATH"      ]] && echo "  GENO_PATH:   $GENO_PATH"       | tee -a "$LOG"
[[ -n "$POSITIONS_PATH" ]] && echo "  POSITIONS:   $POSITIONS_PATH"  | tee -a "$LOG"

# ── Step 1: criterion_benchmark.R ─────────────────────────────────────────────
BENCH_CSV="$OUT_DIR/criterion_calibration_v2.csv"

echo ""                                                          | tee -a "$LOG"
echo "--- Step 1: criterion_benchmark.R ---"                    | tee -a "$LOG"

BENCH_ARGS=(
  --n-rep        "$N_REP"
  --cores        "$CORES"
  --n-tr         "$N_TR"
  --n-te         "$N_TE"
  --sim-source   "$SIM_SOURCE"
  --out-csv      "$BENCH_CSV"
)

if [[ -n "$GENO_PATH"      ]]; then BENCH_ARGS+=(--geno-path      "$GENO_PATH");      fi
if [[ -n "$POSITIONS_PATH" ]]; then BENCH_ARGS+=(--positions-path "$POSITIONS_PATH"); fi

Rscript "$ROOT_DIR/benchmark/criterion_benchmark.R" "${BENCH_ARGS[@]}" 2>&1 | tee -a "$LOG"

if [[ ! -f "$BENCH_CSV" ]]; then
  echo "ERROR: benchmark CSV not produced at $BENCH_CSV" | tee -a "$LOG"
  exit 1
fi

echo "Step 1 complete: $BENCH_CSV" | tee -a "$LOG"

# ── Step 2: criterion_calibration_analysis.R ──────────────────────────────────
if [[ "$SKIP_ANALYSIS" -eq 1 ]]; then
  echo "Step 2 skipped (--skip-analysis)" | tee -a "$LOG"
else
  echo ""                                                              | tee -a "$LOG"
  echo "--- Step 2: criterion_calibration_analysis.R ---"             | tee -a "$LOG"

  Rscript "$ROOT_DIR/benchmark/criterion_calibration_analysis.R" \
    --csv     "$BENCH_CSV" \
    --out-dir "$OUT_DIR"   \
    2>&1 | tee -a "$LOG"

  echo "Step 2 complete." | tee -a "$LOG"
fi

echo ""                                                                        | tee -a "$LOG"
echo "=== run_sim_real_LD_benchmark.sh finished at $(date) ==="               | tee -a "$LOG"
echo ""
echo "Outputs:"
echo "  CSV:    $BENCH_CSV"
if [[ "$SKIP_ANALYSIS" -eq 0 ]]; then
  echo "  SVG:    $OUT_DIR/figs/benchmark_r2_facet.svg"
  echo "          $OUT_DIR/figs/benchmark_f1_facet.svg"
  echo "  Per-cfg:$OUT_DIR/figs/per_config/cfgNNN.svg (one per config)"
  echo "  (falls back to .pdf if svglite/cairo unavailable)"
  echo "  Report: $OUT_DIR/criterion_calibration_report.md"
fi
echo "  Log:    $LOG"
