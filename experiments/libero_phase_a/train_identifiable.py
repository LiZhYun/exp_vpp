"""
Phase A-1: Train the identifiable task encoder on LIBERO-Spatial Wan features.

What this does:
  1. Load cached Wan features per demo [512, 1536] with task labels.
  2. Train IdentifiableTaskEncoder with:
       - cross-entropy task-label loss
       - SIGReg anti-collapse
       - (optional) DANN-style env adversarial head
  3. Evaluate identifiability: linear probe on held-out demos.
  4. Save encoder for downstream policy conditioning.

This is the PRIMARY experiment for Phase A of the paper (see PAPER_PLAN.md §5).
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from policy_models.module.identifiable_encoder import (
    IdentifiableTaskEncoder, TaskRepLoss
)


# ---------------------- Data ----------------------

class LIBEROWanDataset(Dataset):
    """Minimal dataset: load Wan features per demo with task label."""

    def __init__(
        self,
        wan_dir: Path,
        demo_index_path: Path,
        env_assigner: callable = None,  # callable: (task_name, demo_path) → env_id
        max_tokens: int = 512,
    ):
        with open(demo_index_path) as f:
            self.demo_index = json.load(f)
        self.task_names = sorted(self.demo_index.keys())
        self.task_to_id = {n: i for i, n in enumerate(self.task_names)}
        self.wan_dir = Path(wan_dir)
        self.max_tokens = max_tokens
        self.env_assigner = env_assigner or (lambda tn, dp: 0)

        # Flatten demo list
        self.items = []
        for task_name, demos in self.demo_index.items():
            task_id = self.task_to_id[task_name]
            for demo_rel in demos:
                pt_path = self.wan_dir / demo_rel
                if pt_path.exists():
                    env_id = self.env_assigner(task_name, demo_rel)
                    self.items.append((pt_path, task_id, env_id))

        assert len(self.items) > 0, f"No demos found in {wan_dir}"

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx):
        pt_path, task_id, env_id = self.items[idx]
        feats = torch.load(pt_path, map_location="cpu")
        if isinstance(feats, dict) and "features" in feats:
            feats = feats["features"]
        feats = feats.float()
        if feats.ndim == 3:  # [T, N, D] - mean over T
            feats = feats.mean(dim=0)
        # Pad or truncate to max_tokens
        N, D = feats.shape
        if N < self.max_tokens:
            pad = torch.zeros(self.max_tokens - N, D)
            feats = torch.cat([feats, pad], dim=0)
        else:
            feats = feats[: self.max_tokens]
        return feats, task_id, env_id


def default_env_assigner(task_name: str, demo_rel: str) -> int:
    """
    Assign environment ID by hash of (task, demo index). With 5 demos per task,
    this gives ~5 distinct env IDs per task. For a PROPER multi-env setup we'd
    use scene / actor / session metadata; this is a placeholder.
    """
    demo_id = int(demo_rel.split("demo_")[-1].split(".")[0])
    return demo_id % 5   # 5 "environments" via demo index


# ---------------------- Training ----------------------

@dataclass
class TrainConfig:
    wan_dir: str
    demo_index_path: str
    output_dir: str
    hidden_dim: int = 128
    n_layers: int = 3
    n_heads: int = 4
    d_task: int = 32
    use_env_adv: bool = True
    use_sigreg: bool = True
    lambda_env: float = 0.1
    lambda_sigreg: float = 0.01
    batch_size: int = 8
    epochs: int = 100
    lr: float = 5e-4
    weight_decay: float = 1e-4
    val_split: float = 0.2
    device: str = "cuda:0"
    seed: int = 0
    num_workers: int = 0


def train(cfg: TrainConfig) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Data
    full_ds = LIBEROWanDataset(
        wan_dir=Path(cfg.wan_dir),
        demo_index_path=Path(cfg.demo_index_path),
        env_assigner=default_env_assigner,
        max_tokens=512,
    )
    n_tasks = len(full_ds.task_names)
    n_envs = 5  # from default_env_assigner

    n_val = max(1, int(len(full_ds) * cfg.val_split))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    print(f"Dataset: {len(full_ds)} demos, K={n_tasks} tasks, M={n_envs} envs. "
          f"train={len(train_ds)}, val={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers)

    # Model
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = IdentifiableTaskEncoder(
        input_dim=1536,
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        d_task=cfg.d_task,
        n_tasks=n_tasks,
        n_envs=n_envs,
        use_env_adv=cfg.use_env_adv,
        use_sigreg=cfg.use_sigreg,
    ).to(device)
    loss_fn = TaskRepLoss(lambda_env=cfg.lambda_env, lambda_sigreg=cfg.lambda_sigreg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    print(f"Model: {sum(p.numel() for p in model.parameters()):,} params")

    def run_epoch(loader, train_mode: bool, ep: int):
        model.train(train_mode)
        logs = {"loss_task": 0.0, "loss_env": 0.0, "loss_sigreg": 0.0, "loss_total": 0.0,
                "task_correct": 0, "n": 0}
        for wan_tok, task_id, env_id in loader:
            wan_tok = wan_tok.to(device)
            task_id = task_id.to(device)
            env_id = env_id.to(device)
            with torch.set_grad_enabled(train_mode):
                out = model(wan_tok, return_task_logits=True,
                            return_env_logits=cfg.use_env_adv)
                loss, log = loss_fn(out, task_id, env_id)
                if train_mode:
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                pred = out["task_logits"].argmax(-1)
                logs["task_correct"] += (pred == task_id).sum().item()
                logs["n"] += len(task_id)
                for k in ("loss_task", "loss_env", "loss_sigreg", "loss_total"):
                    if k in log:
                        logs[k] += log[k] * len(task_id)
        for k in ("loss_task", "loss_env", "loss_sigreg", "loss_total"):
            logs[k] /= max(1, logs["n"])
        logs["task_acc"] = logs["task_correct"] / max(1, logs["n"])
        return logs

    history = []
    best_val_acc = 0.0
    for ep in range(cfg.epochs):
        t0 = time.time()
        tr_log = run_epoch(train_loader, train_mode=True, ep=ep)
        with torch.no_grad():
            va_log = run_epoch(val_loader, train_mode=False, ep=ep)
        sched.step()
        history.append({"epoch": ep, "train": tr_log, "val": va_log, "lr": sched.get_last_lr()[0]})
        if ep % 5 == 0 or ep == cfg.epochs - 1:
            print(
                f"[{ep:3d}/{cfg.epochs}] "
                f"train_acc={tr_log['task_acc']:.3f} loss={tr_log['loss_total']:.3f} | "
                f"val_acc={va_log['task_acc']:.3f} loss={va_log['loss_total']:.3f} | "
                f"sigreg={tr_log['loss_sigreg']:.3f} | "
                f"{time.time()-t0:.1f}s"
            )
        if va_log["task_acc"] > best_val_acc:
            best_val_acc = va_log["task_acc"]
            torch.save({
                "epoch": ep, "state_dict": model.state_dict(),
                "config": cfg.__dict__, "val_acc": best_val_acc,
            }, output_dir / "best.pt")

    # Final linear-probe evaluation on all data
    print("\n=== Final linear-probe evaluation ===")
    probe_result = linear_probe_identifiability(model, full_ds, device=device, cfg=cfg)
    probe_result["best_val_acc"] = best_val_acc

    # Save
    Path(output_dir / "config.json").write_text(json.dumps(cfg.__dict__, indent=2))
    Path(output_dir / "history.json").write_text(json.dumps(history, indent=2))
    Path(output_dir / "probe.json").write_text(json.dumps(probe_result, indent=2))
    print(f"Saved to {output_dir}")
    return probe_result


def linear_probe_identifiability(model, dataset, device, cfg):
    """Extract z_task for all demos, run 5-fold CV linear probe on task + env."""
    model.eval()
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False)
    Zs, Ts, Es = [], [], []
    with torch.no_grad():
        for wan_tok, task_id, env_id in loader:
            wan_tok = wan_tok.to(device)
            out = model(wan_tok)
            Zs.append(out["z_task"].cpu().numpy())
            Ts.append(task_id.numpy())
            Es.append(env_id.numpy())
    Z = np.concatenate(Zs)
    T = np.concatenate(Ts)
    E = np.concatenate(Es)

    from sklearn.model_selection import StratifiedKFold
    def cv_probe(y):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        accs, f1s = [], []
        for tr, te in skf.split(Z, y):
            clf = LogisticRegression(max_iter=5000, C=1.0)
            try:
                clf.fit(Z[tr], y[tr])
                pred = clf.predict(Z[te])
                accs.append(accuracy_score(y[te], pred))
                f1s.append(f1_score(y[te], pred, average="macro"))
            except Exception:
                pass
        if not accs:
            return {"acc_mean": float("nan"), "acc_std": float("nan"),
                    "f1_mean": float("nan"), "f1_std": float("nan")}
        return {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
                "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s))}

    task_probe = cv_probe(T)
    task_probe["n_classes"] = int(len(np.unique(T)))
    task_probe["chance"] = 1.0 / task_probe["n_classes"]

    env_probe = cv_probe(E) if len(np.unique(E)) > 1 else {"acc_mean": float("nan")}
    if "n_classes" not in env_probe and not np.isnan(env_probe.get("acc_mean", np.nan)):
        env_probe["n_classes"] = int(len(np.unique(E)))
        env_probe["chance"] = 1.0 / env_probe["n_classes"]

    result = {
        "task_probe": task_probe,
        "env_probe": env_probe,
        "n_samples": int(len(Z)),
        "d_task": int(Z.shape[1]),
    }
    print(f"Task-ID probe:  acc {task_probe['acc_mean']:.3f} ± {task_probe['acc_std']:.3f} "
          f"(K={task_probe['n_classes']}, chance={task_probe['chance']:.2f})")
    if not np.isnan(env_probe.get("acc_mean", np.nan)):
        print(f"Env-ID probe:   acc {env_probe['acc_mean']:.3f} ± {env_probe['acc_std']:.3f} "
              f"(M={env_probe['n_classes']}, chance={env_probe['chance']:.2f})")
        print(f"  (LOW env-ID probe = GOOD; means encoder is env-invariant)")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wan_dir", default=str(ROOT / "data/wan_features"))
    p.add_argument("--demo_index", default=str(ROOT / "data/wan_features/demo_index.json"))
    p.add_argument("--output_dir", default=str(ROOT / "logs/identifiable_encoder_v1"))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lambda_env", type=float, default=0.1)
    p.add_argument("--lambda_sigreg", type=float, default=0.01)
    p.add_argument("--use_env_adv", action="store_true", default=True)
    p.add_argument("--no_env_adv", dest="use_env_adv", action="store_false")
    p.add_argument("--use_sigreg", action="store_true", default=True)
    p.add_argument("--no_sigreg", dest="use_sigreg", action="store_false")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg = TrainConfig(
        wan_dir=args.wan_dir,
        demo_index_path=args.demo_index,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lambda_env=args.lambda_env,
        lambda_sigreg=args.lambda_sigreg,
        use_env_adv=args.use_env_adv,
        use_sigreg=args.use_sigreg,
        seed=args.seed,
    )
    train(cfg)


if __name__ == "__main__":
    main()
