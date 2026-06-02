#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smip-path", default="/Users/wangshixian/Documents/project/SMIP")
    parser.add_argument("--p", type=int, default=500)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--out-dir", default="test_result")
    return parser.parse_args()


def timed(fn):
    t0 = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - t0


def main() -> None:
    args = parse_args()
    sys.path.insert(0, args.smip_path)

    from smip.optim import fit_sparse_group_fista
    from smip.selection import ebic_score, _fit_elastic_net_col_ss

    out_dir = Path(args.out_dir)
    R = pd.read_csv(out_dir / "sg_decoupled_speed_R_matrix.csv").to_numpy(dtype=float)
    C = pd.read_csv(out_dir / "sg_decoupled_speed_C_matrix.csv").to_numpy(dtype=float)
    S = pd.read_csv(out_dir / "sg_decoupled_speed_S_matrix.csv").to_numpy(dtype=float)

    p, K = C.shape
    n = args.n

    lambda_g_vals = [0.3, 0.2, 0.05, 0.01, 0.002]
    lambda_s_vals = [0.0]
    lambda_r = 0.001
    lambda_refine_vals = [0.2, 0.1, 0.01, 0.001]
    alpha_refine = [0.0, 0.5, 1.0]
    gamma = 0.5
    Omega = np.eye(K)

    grid = [
        {
            "lambda_g": lg,
            "lambda_s": ls,
            "lambda_refine": lr2,
            "alpha": alpha,
        }
        for lg in lambda_g_vals
        for ls in lambda_s_vals
        for lr2 in lambda_refine_vals
        for alpha in alpha_refine
    ]

    print(
        f"[Python] SG_decoupled timing: n={n} p={p} K={K} "
        f"combos={len(grid)} stage1={len(lambda_g_vals) * len(lambda_s_vals)}"
    )

    s1_cache = {}
    s1_rows = []
    for lg in lambda_g_vals:
        for ls in lambda_s_vals:
            key = f"{lg}_{ls}"

            def fit_s1():
                return fit_sparse_group_fista(
                    R,
                    C,
                    Omega,
                    lambda_g=lg,
                    lambda_s=ls,
                    lambda_r=lambda_r,
                    max_iter=5000,
                    tol=1e-6,
                    warm_start=None,
                )

            (B1, _trace, diagnostics), elapsed = timed(fit_s1)
            active = np.where(np.any(np.abs(B1) > 1e-8, axis=1))[0]
            s1_cache[key] = {"active": active, "B1": B1}
            s1_rows.append(
                {
                    "engine": "Python",
                    "p": p,
                    "n": n,
                    "seed": args.seed,
                    "lambda_g": lg,
                    "lambda_s": ls,
                    "lambda_r": lambda_r,
                    "active": len(active),
                    "seconds": elapsed,
                    "iterations": diagnostics.get("iterations"),
                    "converged": diagnostics.get("converged"),
                }
            )
            print(
                f"[Python] stage1 lg={lg:g} ls={ls:g} active={len(active)} "
                f"time={elapsed:.3f}s iter={diagnostics.get('iterations')}"
            )

    candidate_rows = []
    best_ebic = np.inf
    best_i = None

    for idx, params in enumerate(grid, start=1):
        key = f"{params['lambda_g']}_{params['lambda_s']}"
        active = s1_cache[key]["active"]
        B2 = np.zeros((p, K))

        stage2_elapsed = 0.0
        ll1 = params["lambda_refine"] * params["alpha"]
        ll2 = params["lambda_refine"] * (1.0 - params["alpha"])

        if len(active) > 0:
            R_act = R[np.ix_(active, active)]
            C_act = C[active, :]

            def fit_stage2():
                B2_act = np.zeros((len(active), K))
                for k in range(K):
                    B2_act[:, k] = _fit_elastic_net_col_ss(
                        R_act,
                        C_act[:, k],
                        lambda_l1=ll1,
                        lambda_l2=ll2,
                        max_iter=args.max_iter,
                        tol=args.tol,
                    )
                return B2_act

            B2_act, stage2_elapsed = timed(fit_stage2)
            B2[active, :] = B2_act

        (ebic_val, _score, _df), ebic_elapsed = timed(
            lambda: ebic_score(B2, R, C, S, n, gamma=gamma, df_method="element")
        )
        mean_r2 = np.nan
        if np.isfinite(ebic_val):
            Sigma_E = S - C.T @ B2 - B2.T @ C + B2.T @ R @ B2
            Sigma_E = 0.5 * (Sigma_E + Sigma_E.T)
            mean_r2 = float(np.mean(np.clip(1.0 - np.diag(Sigma_E) / np.maximum(np.diag(S), 1e-12), 0.0, 1.0)))

        if np.isfinite(ebic_val) and ebic_val < best_ebic:
            best_ebic = float(ebic_val)
            best_i = idx

        candidate_rows.append(
            {
                "engine": "Python",
                "p": p,
                "n": n,
                "seed": args.seed,
                "lambda_g": params["lambda_g"],
                "lambda_s": params["lambda_s"],
                "lambda_r": lambda_r,
                "lambda_refine": params["lambda_refine"],
                "alpha": params["alpha"],
                "ll1": ll1,
                "ll2": ll2,
                "active": len(active),
                "stage2_seconds": stage2_elapsed,
                "ebic_seconds": ebic_elapsed,
                "ebic": ebic_val,
                "mean_r2": mean_r2,
                "nonzero_rows": int(np.sum(np.any(np.abs(B2) > 1e-8, axis=1))),
            }
        )

    s1_df = pd.DataFrame(s1_rows)
    cand_df = pd.DataFrame(candidate_rows)
    s1_df.to_csv(out_dir / "sg_decoupled_speed_Python_stage1.csv", index=False)
    cand_df.to_csv(out_dir / "sg_decoupled_speed_Python_candidates.csv", index=False)

    print(
        "[Python] done. "
        f"stage1_total={s1_df['seconds'].sum():.3f}s "
        f"stage2_total={cand_df['stage2_seconds'].sum():.3f}s "
        f"ebic_total={cand_df['ebic_seconds'].sum():.3f}s "
        f"total={(s1_df['seconds'].sum() + cand_df['stage2_seconds'].sum() + cand_df['ebic_seconds'].sum()):.3f}s "
        f"best_i={best_i} best_ebic={best_ebic:.3f}"
    )


if __name__ == "__main__":
    main()
