"""
Phase A-0: Identifiability probe on existing VPP_Policy_DemoGoal checkpoints.

Quick diagnostic: do the existing trained models encode task information
identifiably? Measure via linear probe accuracy from the internal task
representation to the ground-truth LIBERO task ID (10 classes).

Baselines to probe:
  - logs/demo_goal_libero_50ep/checkpoints/best.pt   (full method)
  - logs/baseline_zero_200ep/checkpoints/best.pt     (no goal conditioning)
  - logs/baseline_no_demo/checkpoints/best.pt        (random z_task)
  - logs/baseline_robot_demo/checkpoints/best.pt     (oracle — uses own robot demo)
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

# Add project root to path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load_checkpoint_info(ckpt_dir: Path) -> dict:
    """Return checkpoint summary (config, best/last paths, etc.)."""
    info = {"dir": str(ckpt_dir)}
    cfg_path = ckpt_dir / "config.json"
    if cfg_path.exists():
        info["config"] = json.loads(cfg_path.read_text())
    ckpt_root = ckpt_dir / "checkpoints"
    for name in ["best.pt", "last.pt"]:
        p = ckpt_root / name
        if p.exists():
            info[name.replace(".pt", "_path")] = str(p)
    return info


def extract_demo_features_per_task(wan_feature_dir: Path, demo_index_path: Path,
                                    max_per_task: int = 30) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Load raw Wan features averaged per demo, with ground-truth task labels.
    Returns:
      X: [N, feature_dim] — mean-pooled Wan features per demo
      y: [N] — integer task id
      task_names: list mapping id → name
    """
    with open(demo_index_path) as f:
        demo_index = json.load(f)

    task_names = sorted(demo_index.keys())
    print(f"Found {len(task_names)} tasks in demo index")

    X, y = [], []
    for task_id, task_name in enumerate(task_names):
        demos = demo_index[task_name][:max_per_task]
        for demo_rel in demos:
            pt_path = wan_feature_dir / demo_rel
            if not pt_path.exists():
                continue
            try:
                feats = torch.load(pt_path, map_location="cpu")
                if isinstance(feats, dict) and "features" in feats:
                    feats = feats["features"]
                # Mean-pool over tokens/time
                if feats.ndim >= 2:
                    feats = feats.mean(dim=tuple(range(feats.ndim - 1)))
                X.append(feats.float().numpy())
                y.append(task_id)
            except Exception as e:
                print(f"  skip {demo_rel}: {e}")
    X = np.stack(X, axis=0)
    y = np.array(y, dtype=np.int64)
    print(f"Loaded {len(X)} demo features, dim = {X.shape[1]}")
    return X, y, task_names


def probe_linear(X: np.ndarray, y: np.ndarray, n_folds: int = 5, seed: int = 0) -> dict:
    """Linear probe: fit logistic regression task_id = f(features)."""
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    accs = []
    f1s = []
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(max_iter=5000, multi_class="multinomial", C=1.0)
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        accs.append(accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, average="macro"))
    return {"accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
            "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
            "n_classes": int(len(np.unique(y))), "n_samples": int(len(y)),
            "chance": float(1.0 / len(np.unique(y)))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wan_feature_dir", type=str,
                        default=str(ROOT / "data/wan_features"))
    parser.add_argument("--demo_index_path", type=str,
                        default=str(ROOT / "data/wan_features/demo_index.json"))
    parser.add_argument("--max_per_task", type=int, default=30)
    parser.add_argument("--output", type=str,
                        default=str(ROOT / "experiments/libero_phase_a/results/probe_raw_wan.json"))
    args = parser.parse_args()

    wan_dir = Path(args.wan_feature_dir)
    demo_idx = Path(args.demo_index_path)

    # Check existing checkpoints
    ckpt_candidates = [
        "demo_goal_libero_50ep",
        "baseline_zero_200ep",
        "baseline_no_demo",
        "baseline_robot_demo",
        "cross_embodiment_v1",
        "ablation_no_disentangle",
    ]
    print("\n=== Available trained checkpoints ===")
    for name in ckpt_candidates:
        info = load_checkpoint_info(ROOT / "logs" / name)
        if "best_path" in info:
            print(f"  {name}: best={info['best_path']}")
        elif "last_path" in info:
            print(f"  {name}: last={info['last_path']}")

    # Baseline probe: directly on raw Wan features
    print("\n=== Probe 1: raw Wan features (mean-pooled) → task ID ===")
    X, y, task_names = extract_demo_features_per_task(wan_dir, demo_idx, max_per_task=args.max_per_task)
    result_raw = probe_linear(X, y)
    print(f"  Linear probe accuracy: {result_raw['accuracy_mean']:.4f} ± {result_raw['accuracy_std']:.4f}")
    print(f"  Macro F1:              {result_raw['f1_mean']:.4f} ± {result_raw['f1_std']:.4f}")
    print(f"  Chance (K={result_raw['n_classes']}): {result_raw['chance']:.4f}")

    # Save
    results = {
        "probe_raw_wan": result_raw,
        "task_names": task_names,
        "wan_feature_dim": int(X.shape[1]),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
