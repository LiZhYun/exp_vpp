"""
Train baseline models for comparison with cross-embodiment method.

Baselines:
  --baseline no_demo    : Random z_task (no human demo conditioning)
  --baseline zero_goal  : Zero z_task (no goal at all)
  --baseline robot_demo : z_task from robot's OWN demo (upper bound, no embodiment gap)

All baselines use the same architecture (DINOv2 obs + GCDenoiser) for fair comparison.
The ONLY difference is the source of z_task.

Usage:
    python train_baseline.py --baseline no_demo --output_dir ./logs/baseline_no_demo ...
    python train_baseline.py --baseline zero_goal --output_dir ./logs/baseline_zero_goal ...
    python train_baseline.py --baseline robot_demo --output_dir ./logs/baseline_robot_demo ...
"""

import argparse
import json
import os
import random
import time
from copy import deepcopy
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from policy_models.VPP_policy_demo_goal import VPP_Policy_DemoGoal
from policy_models.datasets.libero_dataset import LIBERODemoGoalDataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", type=str, required=True,
                   choices=["no_demo", "zero_goal", "robot_demo"])
    p.add_argument("--hdf5_dir", type=str, required=True)
    p.add_argument("--wan_feature_dir", type=str, default="./data/wan_features")
    p.add_argument("--demo_index_path", type=str, default="./data/wan_features/demo_index.json")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--action_dim", type=int, default=7)
    p.add_argument("--action_seq_len", type=int, default=10)
    p.add_argument("--n_obs_tokens", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


class BaselineDataset(torch.utils.data.Dataset):
    """Wraps LIBERO dataset with baseline-specific z_task generation."""

    def __init__(self, base_dataset, baseline_type, wan_feature_dim=1536, n_tokens=512):
        self.base = base_dataset
        self.baseline_type = baseline_type
        self.wan_dim = wan_feature_dim
        self.n_tokens = n_tokens

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        sample = self.base[idx]

        if self.baseline_type == "zero_goal":
            # Zero z_task — no goal signal at all
            sample["demo_wan_features"] = torch.zeros(self.n_tokens, self.wan_dim)

        elif self.baseline_type == "no_demo":
            # Random z_task — noise instead of meaningful demo features
            sample["demo_wan_features"] = torch.randn(self.n_tokens, self.wan_dim)

        elif self.baseline_type == "robot_demo":
            # Keep the original robot demo features (upper bound)
            # Already set by LIBERODemoGoalDataset
            pass

        return sample


def collate_fn(batch):
    """Standard collate — no human-only samples in baselines."""
    result = {}
    result["rgb_obs"] = {
        "rgb_static": torch.stack([s["rgb_obs"]["rgb_static"] for s in batch]),
        "rgb_gripper": torch.stack([s["rgb_obs"]["rgb_gripper"] for s in batch]),
    }
    result["actions"] = torch.stack([s["actions"] for s in batch])
    result["demo_wan_features"] = torch.stack([s["demo_wan_features"] for s in batch])
    result["emb_clip"] = torch.stack([s["emb_clip"] for s in batch])
    result["task_labels"] = torch.stack([s["task_labels"] for s in batch])
    result["emb_labels"] = torch.stack([s["emb_labels"] for s in batch])
    return result


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "checkpoints"), exist_ok=True)

    with open(os.path.join(args.output_dir, "config.json"), 'w') as f:
        json.dump(vars(args), f, indent=2)

    device = torch.device(args.device)

    # Dataset
    base_dataset = LIBERODemoGoalDataset(
        hdf5_dir=args.hdf5_dir,
        wan_feature_dir=args.wan_feature_dir,
        demo_index_path=args.demo_index_path,
        action_chunk_size=args.action_seq_len,
    )

    dataset = BaselineDataset(base_dataset, args.baseline)
    n_val = max(1, int(len(dataset) * 0.1))
    train_ds, val_ds = torch.utils.data.random_split(dataset, [len(dataset) - n_val, n_val])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True,
                              collate_fn=collate_fn, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, collate_fn=collate_fn)

    print(f"Baseline: {args.baseline}")
    print(f"Train: {len(train_ds)}, Val: {n_val}")

    # Model (same architecture, different z_task source)
    model = VPP_Policy_DemoGoal(
        action_dim=args.action_dim,
        action_seq_len=args.action_seq_len,
        n_obs_tokens=args.n_obs_tokens,
        task_encoder_depth=4,
        task_encoder_latents=32,
        lambda_dis=0.0,  # No disentanglement for baselines
        lambda_task=0.0,
        lambda_emb=0.0,
        use_lr_scheduler=False,
        optimizer={'transformer_weight_decay': 0.05, 'learning_rate': args.lr, 'betas': [0.9, 0.9]},
    ).to(device)
    model.process_device()

    opt = model.configure_optimizers()["optimizer"]

    ema = deepcopy(model).to(device).eval()
    for p in ema.parameters():
        p.requires_grad = False

    def update_ema(ema_m, m, decay=0.999):
        with torch.no_grad():
            for ep, p in zip(ema_m.parameters(), m.parameters()):
                ep.data.mul_(decay).add_(p.data, alpha=1 - decay)

    print(f"Training {args.baseline} baseline for {args.epochs} epochs...")
    best_val = float('inf')
    results = []

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0
        n = 0
        t0 = time.time()

        for batch in train_loader:
            batch = {k: ({kk: vv.to(device) for kk, vv in v.items()} if isinstance(v, dict)
                         else v.to(device) if isinstance(v, torch.Tensor) else v)
                     for k, v in batch.items()}
            loss = model(batch)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update_ema(ema, model)
            epoch_loss += loss.item()
            n += 1

        model.eval()
        val_loss = 0
        nv = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: ({kk: vv.to(device) for kk, vv in v.items()} if isinstance(v, dict)
                             else v.to(device) if isinstance(v, torch.Tensor) else v)
                         for k, v in batch.items()}
                out = model.validation_step(batch)
                val_loss += out["validation_loss"].item()
                nv += 1

        avg_train = epoch_loss / max(n, 1)
        avg_val = val_loss / max(nv, 1)
        elapsed = time.time() - t0
        results.append({"epoch": epoch, "train_loss": avg_train, "val_loss": avg_val})

        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f"E{epoch}: train={avg_train:.4f} val={avg_val:.4f} ({elapsed:.1f}s)")

        if avg_val < best_val:
            best_val = avg_val
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                        "config": vars(args), "epoch": epoch, "val_loss": avg_val},
                       os.path.join(args.output_dir, "checkpoints", "best.pt"))
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                    "config": vars(args), "epoch": epoch},
                   os.path.join(args.output_dir, "checkpoints", "last.pt"))

    with open(os.path.join(args.output_dir, "results.json"), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nDone. Best val={best_val:.4f}")


if __name__ == "__main__":
    main()
