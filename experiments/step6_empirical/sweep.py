"""
Experimental sweep for Step 6 empirical verification.

For each (K, Delta) over a grid, and each method, run multiple seeds and
aggregate target error. Write results to CSV for plotting.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import torch
import time

from data import generate_experiment
from methods import Oracle, GLSCompliant, OracleMarginalInvariant, DANN, IRM


def theoretical_lower_bound_balanced(K: int, Delta: float) -> float:
    """
    For balanced target pi_M = (1/K, ..., 1/K):
    eps_T >= 1 - 1/K (Lemma 2 applied to balanced target).
    This is a CONSTANT in Delta on the regime Delta <= 2(K-1)/K.
    For linear-in-Delta framing: eps_T >= Delta/2 (weaker but linear).
    Return the TIGHT bound = 1 - 1/K.
    """
    return (K - 1) / K


def theoretical_linear_bound(K: int, Delta: float) -> float:
    """The linear-in-Delta bound: Delta/2 (valid for Delta <= 2(K-1)/K)."""
    return Delta / 2


def run_single_config(K: int, Delta: float, n_per_env: int, seed: int) -> dict:
    """Run all methods on a single (K, Delta, seed) configuration."""
    exp = generate_experiment(K=K, Delta=Delta, n_per_env=n_per_env, seed=seed)
    target = exp["target"]
    sources = exp["sources"]
    all_envs = sources + [target]

    results = {"K": K, "Delta": Delta, "seed": seed}

    # 1) Oracle
    o = Oracle(K=K)
    results["oracle"] = o.error(target["S"], target["T"])

    # 2) GLS-compliant
    gls = GLSCompliant(K=K)
    torch.manual_seed(seed)
    gls.fit(
        np.concatenate([e["S"] for e in all_envs]),
        np.concatenate([e["T"] for e in all_envs]),
        epochs=100,
    )
    results["gls"] = gls.error(target["S"], target["T"])

    # 3) Oracle marginal-invariant (theoretical lower bound achievable)
    omi = OracleMarginalInvariant(K=K, pi_T=exp["pi_list"][-1])
    results["oracle_marg_inv"] = omi.error(target["S"], target["T"])

    # 4) DANN with strong lambda (practical marginal-invariant)
    for lam in [0.1, 1.0, 10.0]:
        torch.manual_seed(seed)
        dann = DANN(K=K, M=len(all_envs), lambda_inv=lam, z_dim=4, hidden=16)
        dann.fit(all_envs, epochs=300, lr=0.01)
        results[f"dann_lam{lam}"] = dann.error(target["S"], target["T"])
        results[f"dann_lam{lam}_js"] = dann.js_divergence_encoded(all_envs)

    # 5) IRM
    for lam in [1.0, 100.0]:
        torch.manual_seed(seed)
        irm = IRM(K=K, lambda_irm=lam, z_dim=4, hidden=16)
        irm.fit(all_envs, epochs=300, lr=0.01)
        results[f"irm_lam{lam}"] = irm.error(target["S"], target["T"])

    # Theoretical references
    results["theory_tight"] = theoretical_lower_bound_balanced(K, Delta)
    results["theory_linear"] = theoretical_linear_bound(K, Delta)

    return results


def run_sweep(K_list: list[int], delta_fractions: list[float],
              n_per_env: int = 500, n_seeds: int = 3,
              outfile: str = "results/sweep_results.csv") -> pd.DataFrame:
    """
    Run the full sweep.
    delta_fractions: fractions of max Delta = 2(K-1)/K to evaluate.
    """
    os.makedirs(os.path.dirname(outfile) or ".", exist_ok=True)
    rows = []
    total_configs = len(K_list) * len(delta_fractions) * n_seeds
    t0 = time.time()
    done = 0
    for K in K_list:
        delta_max = 2 * (K - 1) / K
        for frac in delta_fractions:
            Delta = frac * delta_max
            if Delta < 1e-4:
                continue
            for seed in range(n_seeds):
                r = run_single_config(K, Delta, n_per_env, seed)
                rows.append(r)
                done += 1
                elapsed = time.time() - t0
                eta = elapsed / done * (total_configs - done)
                print(
                    f"[{done}/{total_configs}] K={K} Δ={Delta:.3f} seed={seed} "
                    f"oracle={r['oracle']:.3f} OMI={r['oracle_marg_inv']:.3f} "
                    f"DANN(1)={r.get('dann_lam1.0', float('nan')):.3f} "
                    f"| elapsed {elapsed:.0f}s eta {eta:.0f}s"
                )
    df = pd.DataFrame(rows)
    df.to_csv(outfile, index=False)
    print(f"Saved {len(df)} rows to {outfile}")
    return df


if __name__ == "__main__":
    # Grid: K = 2, 3, 5, 10. Delta fractions = 0.1 .. 0.95.
    K_list = [2, 3, 5, 10]
    delta_fractions = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95]
    df = run_sweep(K_list=K_list, delta_fractions=delta_fractions,
                   n_per_env=500, n_seeds=3,
                   outfile="results/sweep_results.csv")
    print("\nSummary per K:")
    print(df.groupby("K")[["oracle", "gls", "oracle_marg_inv", "theory_tight"]].mean())
