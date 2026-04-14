"""
Phase A-3: Cross-task split evaluation — tests GENERALIZATION, not just fit.

Protocol:
  1. Train the identifiable encoder on 7 of 10 LIBERO-Spatial tasks.
  2. Hold out 3 tasks ENTIRELY from training.
  3. Evaluate: can a linear probe on the held-out tasks separate them?
     (Fit probe on some held-out demos, test on others held-out demos.)

If the encoder has learned a truly task-discriminative representation
(not just memorizing the 7 training tasks), the probe on held-out tasks
should perform above chance.

This is closer to the paper's "cross-scene transfer" question than simple
within-set probing.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from copy import deepcopy

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.libero_phase_a.train_identifiable import (
    LIBEROWanDataset, TrainConfig, linear_probe_identifiability, default_env_assigner
)
from policy_models.module.identifiable_encoder import (
    IdentifiableTaskEncoder, TaskRepLoss
)


def split_dataset_by_task(dataset: LIBEROWanDataset, train_task_ids: list[int],
                          heldout_task_ids: list[int]):
    """Return (train_indices, heldout_indices) based on task IDs."""
    train_idx = [i for i, (_, t, _) in enumerate(dataset.items) if t in train_task_ids]
    heldout_idx = [i for i, (_, t, _) in enumerate(dataset.items) if t in heldout_task_ids]
    return train_idx, heldout_idx


def extract_features(model, dataset, indices, device, batch_size=8):
    """Return z_task [N, d_task], T [N], E [N] for a subset of dataset."""
    sub = Subset(dataset, indices)
    loader = DataLoader(sub, batch_size=batch_size, shuffle=False)
    model.eval()
    Zs, Ts, Es = [], [], []
    with torch.no_grad():
        for wan, t, e in loader:
            wan = wan.to(device)
            out = model(wan)
            Zs.append(out["z_task"].cpu().numpy())
            Ts.append(t.numpy())
            Es.append(e.numpy())
    return (np.concatenate(Zs), np.concatenate(Ts), np.concatenate(Es))


def probe_cv(Z, y, n_folds=5, seed=0):
    if len(np.unique(y)) < 2 or len(y) < n_folds * 2:
        return {"acc_mean": float("nan"), "acc_std": float("nan"),
                "f1_mean": float("nan"), "n_classes": int(len(np.unique(y)))}
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    accs, f1s = [], []
    for tr, te in skf.split(Z, y):
        try:
            clf = LogisticRegression(max_iter=5000, C=1.0)
            clf.fit(Z[tr], y[tr])
            pred = clf.predict(Z[te])
            accs.append(accuracy_score(y[te], pred))
            f1s.append(f1_score(y[te], pred, average="macro"))
        except Exception:
            pass
    if not accs:
        return {"acc_mean": float("nan"), "acc_std": float("nan"),
                "f1_mean": float("nan"), "n_classes": int(len(np.unique(y)))}
    return {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
            "f1_mean": float(np.mean(f1s)), "n_classes": int(len(np.unique(y)))}


def train_on_subset(cfg: TrainConfig, dataset, train_indices, device,
                    n_tasks_original: int):
    """Train encoder on a subset of tasks. Re-maps task IDs to 0..K'-1 internally."""
    # Re-map task labels to contiguous range for training
    unique_tasks = sorted(set(dataset.items[i][1] for i in train_indices))
    task_remap = {orig: new for new, orig in enumerate(unique_tasks)}
    n_tasks_train = len(unique_tasks)

    # Create a subset dataset that maps task IDs
    class RemappedSubset(torch.utils.data.Dataset):
        def __init__(self, base, indices, task_remap):
            self.base = base
            self.indices = indices
            self.task_remap = task_remap
        def __len__(self): return len(self.indices)
        def __getitem__(self, i):
            wan, t, e = self.base[self.indices[i]]
            return wan, self.task_remap[t], e

    train_sub = RemappedSubset(dataset, train_indices, task_remap)
    loader = DataLoader(train_sub, batch_size=cfg.batch_size, shuffle=True)

    model = IdentifiableTaskEncoder(
        input_dim=1536, hidden_dim=cfg.hidden_dim,
        n_layers=cfg.n_layers, n_heads=cfg.n_heads, d_task=cfg.d_task,
        n_tasks=n_tasks_train,  # smaller K for training head
        n_envs=5, use_env_adv=cfg.use_env_adv, use_sigreg=cfg.use_sigreg,
    ).to(device)
    loss_fn = TaskRepLoss(lambda_env=cfg.lambda_env, lambda_sigreg=cfg.lambda_sigreg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    for ep in range(cfg.epochs):
        model.train()
        for wan, t, e in loader:
            wan, t, e = wan.to(device), t.to(device), e.to(device)
            out = model(wan, return_task_logits=True, return_env_logits=cfg.use_env_adv)
            loss, _ = loss_fn(out, t, e)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep % 10 == 0:
            print(f"  epoch {ep}: loss={loss.item():.3f}")
    return model


def run_cross_task_split(cfg: TrainConfig, train_task_ids: list[int],
                        heldout_task_ids: list[int]) -> dict:
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    dataset = LIBEROWanDataset(
        wan_dir=Path(cfg.wan_dir),
        demo_index_path=Path(cfg.demo_index_path),
        env_assigner=default_env_assigner,
    )

    train_idx, heldout_idx = split_dataset_by_task(dataset, train_task_ids, heldout_task_ids)
    print(f"Train tasks: {train_task_ids} ({len(train_idx)} demos)")
    print(f"Heldout tasks: {heldout_task_ids} ({len(heldout_idx)} demos)")

    # Train encoder on train-task subset only
    model = train_on_subset(cfg, dataset, train_idx, device,
                            n_tasks_original=len(dataset.task_names))

    # Probe on HELDOUT tasks — can the representation separate them?
    Z_h, T_h, E_h = extract_features(model, dataset, heldout_idx, device)
    # Remap heldout task IDs to 0..K''-1
    unique_heldout = sorted(set(T_h.tolist()))
    t_remap = {orig: new for new, orig in enumerate(unique_heldout)}
    T_h_rel = np.array([t_remap[t] for t in T_h])

    heldout_probe = probe_cv(Z_h, T_h_rel)
    heldout_probe["chance"] = 1.0 / heldout_probe["n_classes"]

    # Also probe on train tasks for reference
    Z_t, T_t, E_t = extract_features(model, dataset, train_idx, device)
    unique_train = sorted(set(T_t.tolist()))
    t_remap_tr = {orig: new for new, orig in enumerate(unique_train)}
    T_t_rel = np.array([t_remap_tr[t] for t in T_t])
    train_probe = probe_cv(Z_t, T_t_rel)
    train_probe["chance"] = 1.0 / train_probe["n_classes"]

    return {
        "train_tasks": train_task_ids,
        "heldout_tasks": heldout_task_ids,
        "train_probe": train_probe,
        "heldout_probe": heldout_probe,
        "n_train_demos": len(train_idx),
        "n_heldout_demos": len(heldout_idx),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wan_dir", default=str(ROOT / "data/wan_features_full"))
    p.add_argument("--demo_index", default=str(ROOT / "data/wan_features_full/demo_index.json"))
    p.add_argument("--output_dir", default=str(ROOT / "logs/cross_task_split"))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--use_env_adv", action="store_true", default=True)
    p.add_argument("--use_sigreg", action="store_true", default=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg = TrainConfig(
        wan_dir=args.wan_dir, demo_index_path=args.demo_index,
        output_dir=args.output_dir,
        epochs=args.epochs, use_env_adv=args.use_env_adv, use_sigreg=args.use_sigreg,
        seed=args.seed,
    )

    # 7 train / 3 heldout
    train_tasks = [0, 1, 2, 3, 4, 5, 6]
    heldout_tasks = [7, 8, 9]

    result = run_cross_task_split(cfg, train_tasks, heldout_tasks)
    print("\n=== Cross-task split result ===")
    print(f"Train probe (7 tasks seen during training):")
    print(f"  acc {result['train_probe']['acc_mean']:.3f} ± {result['train_probe']['acc_std']:.3f} "
          f"(chance {result['train_probe']['chance']:.2f})")
    print(f"Heldout probe (3 tasks NEVER seen during training):")
    print(f"  acc {result['heldout_probe']['acc_mean']:.3f} ± {result['heldout_probe']['acc_std']:.3f} "
          f"(chance {result['heldout_probe']['chance']:.2f})")
    print("  — if above chance, encoder generalizes to unseen tasks!")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.output_dir + "/cross_task_result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
