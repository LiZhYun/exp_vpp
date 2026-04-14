"""
Killer figure for Step 6 empirical verification.

For each K, plot target error vs Delta with:
  - Theoretical tight bound: (K-1)/K (horizontal line)
  - Theoretical linear bound: Delta/2 (diagonal line, valid for Delta <= 2(K-1)/K)
  - Oracle (solid green): near zero
  - Oracle marginal-invariant (solid red): matches theoretical bound exactly
  - DANN, IRM (various colors): empirical upper bounds, showing they don't achieve invariance
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_killer_figure(csv_path: str = "results/sweep_results.csv",
                       out_path: str = "results/step6_killer_figure.pdf") -> None:
    df = pd.read_csv(csv_path)
    Ks = sorted(df["K"].unique())
    n_K = len(Ks)

    fig, axes = plt.subplots(1, n_K, figsize=(4 * n_K, 3.5), sharey=False)
    if n_K == 1:
        axes = [axes]

    for ax, K in zip(axes, Ks):
        sub = df[df["K"] == K].sort_values("Delta")
        delta_max = 2 * (K - 1) / K
        delta_grid = np.linspace(0.01, delta_max, 100)

        # Theoretical: tight = (K-1)/K (horizontal line)
        tight = (K - 1) / K
        ax.axhline(tight, color="red", linestyle="--", alpha=0.7,
                   label=f"Thm. tight: (K−1)/K = {tight:.2f}")

        # Theoretical linear: Delta/2
        ax.plot(delta_grid, delta_grid / 2, color="k", linestyle=":",
                alpha=0.7, label=r"Thm. linear: $\Delta/2$")

        # Empirical: aggregate across seeds (mean + std)
        agg = sub.groupby("Delta").agg(["mean", "std"]).reset_index()

        # Oracle
        m = agg[("oracle", "mean")].values
        s = agg[("oracle", "std")].values
        ax.errorbar(agg["Delta"], m, yerr=s, fmt="o-", color="green",
                    markersize=5, label="Oracle (knows T)", alpha=0.9)

        # Oracle marginal-invariant
        m = agg[("oracle_marg_inv", "mean")].values
        s = agg[("oracle_marg_inv", "std")].values
        ax.errorbar(agg["Delta"], m, yerr=s, fmt="s-", color="red",
                    markersize=5, label="Oracle marg-inv", alpha=0.9)

        # GLS
        m = agg[("gls", "mean")].values
        s = agg[("gls", "std")].values
        ax.errorbar(agg["Delta"], m, yerr=s, fmt="^-", color="blue",
                    markersize=4, label="GLS (Foster BC)", alpha=0.6)

        # DANN lambda=1
        if ("dann_lam1.0", "mean") in agg.columns:
            m = agg[("dann_lam1.0", "mean")].values
            s = agg[("dann_lam1.0", "std")].values
            ax.errorbar(agg["Delta"], m, yerr=s, fmt="v-", color="orange",
                        markersize=4, label=r"DANN ($\lambda_{\rm inv}$=1)", alpha=0.6)

        # DANN lambda=10
        if ("dann_lam10.0", "mean") in agg.columns:
            m = agg[("dann_lam10.0", "mean")].values
            s = agg[("dann_lam10.0", "std")].values
            ax.errorbar(agg["Delta"], m, yerr=s, fmt="v-", color="darkorange",
                        markersize=4, label=r"DANN ($\lambda_{\rm inv}$=10)", alpha=0.6)

        # IRM lambda=100
        if ("irm_lam100.0", "mean") in agg.columns:
            m = agg[("irm_lam100.0", "mean")].values
            s = agg[("irm_lam100.0", "std")].values
            ax.errorbar(agg["Delta"], m, yerr=s, fmt="d-", color="purple",
                        markersize=4, label=r"IRM ($\lambda$=100)", alpha=0.6)

        ax.set_xlabel(r"Label shift $\Delta = \|\pi_S - \pi_T\|_1$")
        ax.set_ylabel(r"Target error $\varepsilon_T$")
        ax.set_title(f"K = {K} tasks")
        ax.set_ylim(-0.05, 1.02)
        ax.set_xlim(0, delta_max * 1.02)
        ax.grid(True, alpha=0.3)
        if K == Ks[0]:
            ax.legend(fontsize=7, loc="center left")

    fig.suptitle(
        "Empirical verification of Step 6 lower bound: marginal-invariant methods hit the theoretical floor (K−1)/K exactly.",
        y=1.03, fontsize=10,
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    print(f"Saved {out_path}")
    fig.savefig(out_path.replace(".pdf", ".png"), bbox_inches="tight", dpi=150)
    print(f"Saved {out_path.replace('.pdf', '.png')}")
    plt.close(fig)


def print_summary_table(csv_path: str = "results/sweep_results.csv") -> None:
    df = pd.read_csv(csv_path)
    print("\n=== Summary: mean target error per method, per K ===")
    cols = ["oracle", "gls", "oracle_marg_inv", "dann_lam1.0", "dann_lam10.0",
            "irm_lam100.0", "theory_tight", "theory_linear"]
    existing = [c for c in cols if c in df.columns]
    summary = df.groupby("K")[existing].mean().round(3)
    print(summary)

    print("\n=== Empirical-theoretical gap: oracle_marg_inv - theory_tight ===")
    gap = df.assign(gap=df["oracle_marg_inv"] - df["theory_tight"])
    print(gap.groupby("K")["gap"].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    plot_killer_figure()
    print_summary_table()
