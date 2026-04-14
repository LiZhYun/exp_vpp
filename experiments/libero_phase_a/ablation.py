"""
Phase A-2: Quick ablation on identifiable encoder components.

Runs 4 variants on the same 50-demo LIBERO-Spatial set:
  1. FULL    — env_adv ON + sigreg ON (our method)
  2. NO-ENV  — env_adv OFF + sigreg ON
  3. NO-SIG  — env_adv ON  + sigreg OFF
  4. VANILLA — env_adv OFF + sigreg OFF (just task classifier)

Metric: task-ID linear probe accuracy + env-ID linear probe accuracy.
We want task-ID HIGH and env-ID LOW (invariant representation).

With only 50 demos this is preliminary, but the relative ordering across
ablations tells us which components matter.
"""
from __future__ import annotations
import sys
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.libero_phase_a.train_identifiable import TrainConfig, train


def run_ablation():
    base = {
        "wan_dir": str(ROOT / "data/wan_features"),
        "demo_index_path": str(ROOT / "data/wan_features/demo_index.json"),
        "epochs": 60,
        "batch_size": 8,
        "lr": 5e-4,
        "seed": 0,
    }
    variants = [
        ("full",    True,  True),
        ("no_env",  False, True),
        ("no_sig",  True,  False),
        ("vanilla", False, False),
    ]

    results = {}
    for name, use_env, use_sig in variants:
        out = ROOT / f"logs/ablation_{name}"
        cfg = TrainConfig(
            **base,
            output_dir=str(out),
            use_env_adv=use_env,
            use_sigreg=use_sig,
        )
        print(f"\n{'=' * 60}\nVariant: {name} (env_adv={use_env}, sigreg={use_sig})\n{'=' * 60}")
        probe = train(cfg)
        results[name] = probe

    # Summary table
    print("\n\n=== Ablation Summary ===")
    print(f"{'Variant':<12} {'TaskAcc (↑)':<20} {'EnvAcc (↓)':<20} {'TaskF1':<12} {'ValAcc':<10}")
    print("-" * 75)
    for name, probe in results.items():
        ta = probe["task_probe"]
        ea = probe.get("env_probe", {"acc_mean": float("nan"), "acc_std": float("nan")})
        print(f"{name:<12} "
              f"{ta['acc_mean']:.3f} ± {ta['acc_std']:.3f}      "
              f"{ea.get('acc_mean', float('nan')):.3f} ± {ea.get('acc_std', float('nan')):.3f}      "
              f"{ta['f1_mean']:.3f}      "
              f"{probe.get('best_val_acc', float('nan')):.3f}")

    # Save
    Path(ROOT / "experiments/libero_phase_a/results").mkdir(parents=True, exist_ok=True)
    (ROOT / "experiments/libero_phase_a/results/ablation.json").write_text(
        json.dumps(results, indent=2, default=str)
    )


if __name__ == "__main__":
    run_ablation()
