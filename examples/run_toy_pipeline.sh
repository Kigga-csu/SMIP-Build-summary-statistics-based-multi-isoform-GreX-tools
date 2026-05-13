#!/usr/bin/env bash
# =============================================================================
# SMIP Rigorous Benchmark Pipeline
#
# Addresses the experimental design flaws identified in prior evaluation:
#   - Both models are tuned by EBIC independently on each dataset (no shared
#     or pre-peeked hyperparameter).
#   - 20 seeds provide mean ± SD statistics instead of a single-run claim.
#   - Two architectures are tested: shared_sparse (favours group lasso) and
#     isoform_specific_sparse (removes SG's structural advantage), allowing
#     architecture-specific conclusions rather than sweeping ones.
#
# Usage:
#   cd /path/to/SMIP
#   bash examples/run_toy_pipeline.sh [OUT_DIR] [N_SEEDS]
#
# Requirements: smip installed, or run from project root with Python ≥ 3.10
# =============================================================================

set -euo pipefail

# ── Configuration ─────────────────────────────────────────────────────────────

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUT_DIR="${1:-benchmark_${TIMESTAMP}}"
N_SEEDS="${2:-20}"

N=500          # individuals
P=50           # SNPs per gene
K=3            # isoforms
H2=0.1         # heritability
P_CAUSAL=0.10  # fraction of causal SNPs

# Hyperparameter grids — same for every seed and architecture
LAMBDA_G_GRID="0.001 0.005 0.01 0.05 0.1 0.2"
LAMBDA_S_GRID="0.0 0.001 0.005"
LAMBDA_R=0.01
LAMBDA_L1_GRID="0.0 0.001 0.005 0.01 0.05 0.1"
LAMBDA_L2_GRID="0.0 0.001 0.01"
GAMMA=0.5      # EBIC complexity weight

ARCHITECTURES="shared_sparse isoform_specific_sparse"

# ── Resolve smip command ───────────────────────────────────────────────────────

# Prefer installed CLI; fall back to module invocation from project root.
if command -v smip &>/dev/null; then
    SMIP="smip"
else
    SMIP="python -m smip.cli"
    echo "[INFO] 'smip' not in PATH — using: $SMIP"
fi

echo ""
echo "============================================================"
echo " SMIP Rigorous Benchmark Pipeline"
echo "============================================================"
echo "  Output directory : $OUT_DIR"
echo "  Seeds            : $N_SEEDS  (0 … $((N_SEEDS - 1)))"
echo "  Architectures    : $ARCHITECTURES"
echo "  n / p / K        : $N / $P / $K"
echo "  Heritability h²  : $H2"
echo "  EBIC γ           : $GAMMA"
echo "============================================================"
echo ""

mkdir -p "$OUT_DIR"

# ── Step 1: Demo (sanity check + equivalence verification) ────────────────────

DEMO_DIR="$OUT_DIR/demo"
echo "--- Step 1: Demo (seed=42, shared sparse) ---"

$SMIP demo \
  --out-dir "$DEMO_DIR" \
  --seed 42 \
  --architecture "shared sparse" \
  --n "$N" --p "$P" --K "$K" \
  --h2 "$H2" --p-causal "$P_CAUSAL" \
  --lambda-g-grid $LAMBDA_G_GRID \
  --lambda-s-grid $LAMBDA_S_GRID \
  --lambda-r "$LAMBDA_R" \
  --lambda-l1-grid $LAMBDA_L1_GRID \
  --lambda-l2-grid $LAMBDA_L2_GRID

echo ""
echo "  Demo outputs:"
ls "$DEMO_DIR"/ | sed 's/^/    /'

# Show the equivalence test result
if [ -f "$DEMO_DIR/equivalence_report.json" ]; then
    echo ""
    echo "  Summary-likelihood equivalence:"
    python3 -c "
import json
r = json.load(open('$DEMO_DIR/equivalence_report.json'))
status = 'PASS ✓' if r['equivalence_pass'] else 'FAIL ✗'
print(f\"    {status}  residual = {r['equivalence_residual']:.2e}\")
"
fi

# ── Step 2: Rigorous benchmark (20 seeds × 2 architectures) ───────────────────

BM_DIR="$OUT_DIR/benchmark"
echo ""
echo "--- Step 2: Rigorous benchmark ---"
echo "    $N_SEEDS seeds × $(echo $ARCHITECTURES | wc -w | tr -d ' ') architectures"
echo "    = $((N_SEEDS * $(echo $ARCHITECTURES | wc -w | tr -d ' '))) (seed, arch) pairs × 2 EBIC grid searches each"
echo ""

$SMIP benchmark \
  --out-dir "$BM_DIR" \
  --n-seeds "$N_SEEDS" \
  --architectures $ARCHITECTURES \
  --n "$N" --p "$P" --K "$K" \
  --h2 "$H2" --p-causal "$P_CAUSAL" \
  --lambda-g-grid $LAMBDA_G_GRID \
  --lambda-s-grid $LAMBDA_S_GRID \
  --lambda-r "$LAMBDA_R" \
  --lambda-l1-grid $LAMBDA_L1_GRID \
  --lambda-l2-grid $LAMBDA_L2_GRID \
  --gamma "$GAMMA"

# ── Step 3: Display final results ─────────────────────────────────────────────

echo ""
echo "============================================================"
echo " Final Results"
echo "============================================================"

if [ -f "$BM_DIR/summary.txt" ]; then
    cat "$BM_DIR/summary.txt"
fi

# Extract key comparison numbers using Python
python3 - "$BM_DIR/benchmark_summary.tsv" <<'PYEOF'
import sys, pandas as pd, numpy as np

path = sys.argv[1]
try:
    df = pd.read_csv(path, sep="\t")
except Exception as e:
    print(f"  Could not read summary table: {e}")
    sys.exit(0)

print("\n  Key metric comparison (SG_EBIC vs Univariate_EBIC):")
print()

for arch in sorted(df["architecture"].unique()):
    sub = df[df["architecture"] == arch]
    sg  = sub[sub["model"] == "SparseGroup_EBIC"]
    uni = sub[sub["model"] == "Univariate_EBIC"]

    if sg.empty or uni.empty:
        continue

    sg_frob  = sg["frobenius_error_mean"].values[0]
    uni_frob = uni["frobenius_error_mean"].values[0]
    sg_f1    = sg["f1_mean"].values[0]
    uni_f1   = uni["f1_mean"].values[0]

    frob_delta_pct = 100 * (uni_frob - sg_frob) / uni_frob
    f1_delta       = sg_f1 - uni_f1

    winner_frob = "SG" if sg_frob < uni_frob else "Uni"
    winner_f1   = "SG" if sg_f1 > uni_f1 else "Uni"

    print(f"  [{arch.replace('_', ' ')}]")
    print(f"    Frobenius error:  SG={sg_frob:.3f}  Uni={uni_frob:.3f}  "
          f"Δ={frob_delta_pct:+.1f}%  → {winner_frob} wins")
    print(f"    F1 support:       SG={sg_f1:.3f}  Uni={uni_f1:.3f}  "
          f"Δ={f1_delta:+.3f}  → {winner_f1} wins")
    print()
PYEOF

# ── Step 4: Summarise outputs ─────────────────────────────────────────────────

echo ""
echo "============================================================"
echo " Output files"
echo "============================================================"
echo ""
echo "  Demo results:"
ls "$DEMO_DIR"/ 2>/dev/null | sed 's/^/    /'
echo ""
echo "  Benchmark results:"
ls "$BM_DIR"/ 2>/dev/null | sed 's/^/    /'
echo ""
echo "  Plots:"
ls "$BM_DIR/plots/"*.png 2>/dev/null | sed 's/^/    /' || echo "    (none generated)"
echo ""
echo "  Raw per-seed table : $BM_DIR/benchmark_results.tsv"
echo "  Aggregated summary : $BM_DIR/benchmark_summary.tsv"
echo ""
echo "============================================================"
echo " Done — $(date)"
echo "============================================================"
