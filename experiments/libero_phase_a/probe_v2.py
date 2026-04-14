"""
Phase A-0 v2: improved identifiability probe.

Changes:
  - Fixed loading: Wan features are [512, 1536] tensors (tokens × dim).
  - Load ALL demos per task (not just 5).
  - Probe variants:
      * mean_pool: mean over tokens
      * max_pool: max over tokens
      * first_token: token 0 (CLS-like)
      * last_token: final token
      * concatenated: flattened [n_tokens*dim] (high-dim, regularize with SGD LR)
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]


def load_all_demos(wan_dir: Path, demo_index_path: Path, pool: str = "mean"):
    """Return X [N, D], y [N], task_names list."""
    with open(demo_index_path) as f:
        demo_index = json.load(f)
    task_names = sorted(demo_index.keys())

    X, y = [], []
    for task_id, task_name in enumerate(task_names):
        for demo_rel in demo_index[task_name]:
            pt_path = wan_dir / demo_rel
            if not pt_path.exists():
                continue
            feats = torch.load(pt_path, map_location="cpu")
            if not isinstance(feats, torch.Tensor):
                continue
            # Shape [n_tokens, dim] or [n_frames, n_tokens, dim]
            if feats.ndim == 2:  # [N_tokens, D]
                if pool == "mean":
                    v = feats.mean(dim=0)
                elif pool == "max":
                    v = feats.max(dim=0).values
                elif pool == "first":
                    v = feats[0]
                elif pool == "last":
                    v = feats[-1]
                elif pool == "flat":
                    v = feats.flatten()
                else:
                    raise ValueError(f"Unknown pool {pool}")
            elif feats.ndim == 3:  # [T, N, D]
                # Mean over T first, then pool N
                spatial = feats.mean(dim=0)
                if pool == "mean":
                    v = spatial.mean(dim=0)
                elif pool == "flat":
                    v = spatial.flatten()
                else:
                    v = spatial.mean(dim=0)
            else:
                continue
            X.append(v.float().numpy())
            y.append(task_id)
    X = np.stack(X, axis=0)
    y = np.array(y, dtype=np.int64)
    return X, y, task_names


def probe_cv(X, y, n_folds=5, seed=0, C=1.0):
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    accs, f1s = [], []
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(max_iter=10000, C=C)
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        accs.append(accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, average="macro"))
    return {
        "accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
        "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
        "n_samples": int(len(y)), "n_classes": int(len(np.unique(y))),
        "chance": float(1.0 / len(np.unique(y))),
    }


def main():
    wan_dir = ROOT / "data/wan_features"
    demo_idx = ROOT / "data/wan_features/demo_index.json"
    out_path = ROOT / "experiments/libero_phase_a/results/probe_raw_wan_v2.json"

    results = {}
    for pool in ["mean", "max", "first", "last"]:
        print(f"\n=== Probe pool={pool} ===")
        X, y, task_names = load_all_demos(wan_dir, demo_idx, pool=pool)
        print(f"  Loaded N={len(X)} demos, dim={X.shape[1]}, K={len(task_names)} tasks")
        r = probe_cv(X, y, n_folds=5, seed=0)
        print(f"  Acc: {r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f}  |  "
              f"F1: {r['f1_mean']:.4f} ± {r['f1_std']:.4f}  |  chance: {r['chance']:.4f}")
        results[pool] = r

    # Also try flat features with strong regularization
    print("\n=== Probe pool=flat (token-concatenated, high-dim) ===")
    X, y, task_names = load_all_demos(wan_dir, demo_idx, pool="flat")
    print(f"  Loaded N={len(X)} demos, dim={X.shape[1]} (very high)")
    # Use stronger regularization
    r = probe_cv(X, y, n_folds=5, seed=0, C=0.01)
    print(f"  Acc: {r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f}  |  "
          f"F1: {r['f1_mean']:.4f} ± {r['f1_std']:.4f}  |  chance: {r['chance']:.4f}")
    results["flat_C0.01"] = r

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"results": results, "task_names": task_names}, indent=2))
    print(f"\nSaved to {out_path}")

    # Quick summary
    print("\n=== Summary (10-way LIBERO-Spatial task classification from Wan features) ===")
    for name, r in results.items():
        print(f"  {name:20s}: acc {r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f}  (N={r['n_samples']}, chance {r['chance']:.2f})")


if __name__ == "__main__":
    main()
