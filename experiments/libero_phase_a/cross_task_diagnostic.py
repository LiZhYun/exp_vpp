"""
Diagnostic: cross-task split with vanilla encoder (no env-adv, no sigreg).

If vanilla also collapses, the failure is a true representational issue
(encoder can't separate tasks without extra signal). If vanilla works,
the collapse came from loss interference.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.libero_phase_a.train_identifiable import TrainConfig
from experiments.libero_phase_a.cross_task_probe import run_cross_task_split


def main():
    output_base = ROOT / "logs/cross_task_diagnostic"
    output_base.mkdir(parents=True, exist_ok=True)

    variants = [
        ("vanilla", dict(use_env_adv=False, use_sigreg=False)),
        ("env_adv_only", dict(use_env_adv=True, use_sigreg=False)),
        ("sigreg_only", dict(use_env_adv=False, use_sigreg=True)),
    ]

    results = {}
    for name, kw in variants:
        cfg = TrainConfig(
            wan_dir=str(ROOT / "data/wan_features_full"),
            demo_index_path=str(ROOT / "data/wan_features_full/demo_index.json"),
            output_dir=str(output_base / name),
            epochs=60,
            batch_size=16,
            lr=5e-4,
            seed=0,
            **kw,
        )
        print(f"\n{'=' * 60}\nCross-task diagnostic: {name}\n{'=' * 60}")
        r = run_cross_task_split(cfg, [0, 1, 2, 3, 4, 5, 6], [7, 8, 9])
        results[name] = r
        print(f"  train probe: {r['train_probe']['acc_mean']:.3f} (chance={r['train_probe']['chance']:.3f})")
        print(f"  heldout probe: {r['heldout_probe']['acc_mean']:.3f} (chance={r['heldout_probe']['chance']:.3f})")

    out = ROOT / "experiments/libero_phase_a/results/cross_task_diagnostic.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nSaved → {out}")

    print("\n=== Summary ===")
    for name, r in results.items():
        tp = r["train_probe"]["acc_mean"]
        hp = r["heldout_probe"]["acc_mean"]
        print(f"  {name:15s}  train={tp:.3f} (ch={r['train_probe']['chance']:.3f})  "
              f"heldout={hp:.3f} (ch={r['heldout_probe']['chance']:.3f})")


if __name__ == "__main__":
    main()
