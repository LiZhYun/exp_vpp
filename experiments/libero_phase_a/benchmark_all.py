"""
Phase A-4: End-to-end benchmark script for Phase A paper table.

Runs all methods on the full 500-demo LIBERO-Spatial dataset and produces
the paper's comparison table.

Methods benchmarked:
  1. Raw Wan flat features (no learning) — baseline lower bound
  2. Raw Wan mean-pool (no learning) — shows simple aggregation fails
  3. Vanilla (task CE only)                         — vanilla classifier
  4. No-sigreg (task CE + adversarial env head)     — ~ DANN
  5. No-env (task CE + sigreg)                      — identifiable w/o invariance
  6. Full (task CE + sigreg + adversarial env head) — our method

For each trained method:
  - Linear probe on task ID (HIGH = good)
  - Linear probe on env ID (LOW = good, means env-invariant)

Plus cross-task split (7/3 train/heldout) for generalization test.

Output: benchmark_all.json + markdown table.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.libero_phase_a.train_identifiable import TrainConfig, train
from experiments.libero_phase_a.probe_v2 import load_all_demos, probe_cv as raw_probe_cv
from experiments.libero_phase_a.cross_task_probe import run_cross_task_split


def raw_feature_baselines(wan_dir: Path, demo_idx: Path) -> dict:
    """Run linear probes on raw Wan features (no learning).

    Note: 'flat' pooling (786K-dim) is intractable for 5-fold LR CV at N=500
    (>30 min per fold). We document the 50-demo result separately (~82%) and
    benchmark only the tractable pooling strategies here.
    """
    results = {}
    for pool in ["mean", "max", "first", "last"]:
        print(f"\n--- raw Wan {pool} pooling ---")
        X, y, _ = load_all_demos(wan_dir, demo_idx, pool=pool)
        r = raw_probe_cv(X, y, C=1.0)
        r["pool"] = pool
        r["d_feature"] = int(X.shape[1])
        results[f"raw_{pool}"] = r
        print(f"  acc {r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f}  "
              f"(N={r['n_samples']}, d={X.shape[1]})")
    return results


def learned_methods(wan_dir: str, demo_idx: str, output_base: Path) -> dict:
    """Run all learned methods (our ablation variants)."""
    variants = [
        ("vanilla", False, False),
        ("no_sig",  True,  False),
        ("no_env",  False, True),
        ("full",    True,  True),
    ]
    results = {}
    for name, use_env, use_sig in variants:
        out = output_base / f"benchmark_{name}"
        cfg = TrainConfig(
            wan_dir=wan_dir,
            demo_index_path=demo_idx,
            output_dir=str(out),
            epochs=60, batch_size=16, lr=5e-4,
            use_env_adv=use_env, use_sigreg=use_sig,
            seed=0,
        )
        print(f"\n\n=== Training variant: {name} (env_adv={use_env}, sigreg={use_sig}) ===")
        probe = train(cfg)
        results[name] = probe
    return results


def summarize(raw: dict, learned: dict, cross_task: dict | None = None) -> str:
    """Produce markdown table."""
    lines = ["# Phase A Benchmark Results", ""]
    lines.append(f"**Date**: {time.strftime('%Y-%m-%d %H:%M')}")
    lines.append("")
    lines.append("## Raw-feature baselines (no learning)")
    lines.append("| method | d_feature | task acc (K=10) | F1 |")
    lines.append("|---|---|---|---|")
    for name, r in raw.items():
        lines.append(f"| {name} | {r['d_feature']} | {r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f} | {r['f1_mean']:.3f} |")
    lines.append("")

    lines.append("## Learned encoders (d_task=32)")
    lines.append("| method | task acc ↑ | env acc ↓ | task F1 | val acc |")
    lines.append("|---|---|---|---|---|")
    for name, r in learned.items():
        tp = r["task_probe"]
        ep = r.get("env_probe", {})
        lines.append(f"| {name} | {tp['acc_mean']:.3f} ± {tp['acc_std']:.3f} | "
                     f"{ep.get('acc_mean', float('nan')):.3f} ± {ep.get('acc_std', float('nan')):.3f} | "
                     f"{tp['f1_mean']:.3f} | "
                     f"{r.get('best_val_acc', float('nan')):.3f} |")
    lines.append("")

    if cross_task:
        lines.append("## Cross-task split (7 train / 3 held-out)")
        tp = cross_task["train_probe"]
        hp = cross_task["heldout_probe"]
        lines.append(f"- **Train-task probe** (in-distribution): {tp['acc_mean']:.3f} ± {tp['acc_std']:.3f}  (K={tp['n_classes']}, chance={tp['chance']:.2f})")
        lines.append(f"- **Heldout-task probe** (out-of-distribution): {hp['acc_mean']:.3f} ± {hp['acc_std']:.3f}  (K={hp['n_classes']}, chance={hp['chance']:.2f})")
        lines.append(f"- Gap = train − heldout = {tp['acc_mean'] - hp['acc_mean']:+.3f}  (smaller = better generalization)")
        lines.append("")

    lines.append("## Paper table (for §5 of PAPER_PLAN.md)")
    lines.append("This table is the core result of LIBERO Phase A.")
    lines.append("Interpretation: our method should balance high task-ID probe with low env-ID probe.")
    lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wan_dir", default=str(ROOT / "data/wan_features_full"))
    p.add_argument("--demo_index", default=str(ROOT / "data/wan_features_full/demo_index.json"))
    p.add_argument("--output_dir", default=str(ROOT / "experiments/libero_phase_a/results"))
    p.add_argument("--skip_cross_task", action="store_true", default=False)
    args = p.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_base = ROOT / "logs/benchmark_phaseA"
    output_base.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PHASE A BENCHMARK — full 500-demo LIBERO-Spatial")
    print("=" * 70)

    # 1. Raw feature baselines
    print("\n### 1/3: Raw feature baselines ###")
    raw = raw_feature_baselines(Path(args.wan_dir), Path(args.demo_index))

    # 2. Learned methods
    print("\n### 2/3: Learned methods (4 variants) ###")
    learned = learned_methods(args.wan_dir, args.demo_index, output_base)

    # 3. Cross-task split
    cross_task = None
    if not args.skip_cross_task:
        print("\n### 3/3: Cross-task split (7/3) ###")
        cfg = TrainConfig(
            wan_dir=args.wan_dir, demo_index_path=args.demo_index,
            output_dir=str(output_base / "cross_task_full"),
            epochs=60, use_env_adv=True, use_sigreg=True, seed=0,
        )
        cross_task = run_cross_task_split(cfg, list(range(7)), [7, 8, 9])

    # Save
    all_results = {"raw": raw, "learned": learned, "cross_task": cross_task}
    (output_dir / "benchmark_all.json").write_text(json.dumps(all_results, indent=2, default=str))

    md = summarize(raw, learned, cross_task)
    (output_dir / "benchmark_all.md").write_text(md)
    print("\n\n" + md)


if __name__ == "__main__":
    main()
