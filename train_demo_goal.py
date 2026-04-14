"""
Training script for VPP_Policy_DemoGoal on LIBERO (or any dataset).

Standalone — no Hydra, no VPP training loop dependencies.
Just PyTorch + our model + our dataset.

Usage:
    python train_demo_goal.py \
        --hdf5_dir ./data/libero/libero_spatial \
        --wan_feature_dir ./data/wan_features \
        --demo_index_path ./data/demo_index.json \
        --output_dir ./logs/demo_goal_v1 \
        --epochs 50 --batch_size 32 --lr 1e-4
"""

import argparse
import json
import os
import time
from copy import deepcopy
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

from policy_models.VPP_policy_demo_goal import VPP_Policy_DemoGoal
from policy_models.datasets.libero_dataset import (
    LIBERODemoGoalDataset, LIBEROHumanDemoDataset, CombinedDataset
)


def parse_args():
    p = argparse.ArgumentParser()
    # Data
    p.add_argument("--hdf5_dir", type=str, required=True, help="LIBERO HDF5 directory")
    p.add_argument("--wan_feature_dir", type=str, required=True, help="Cached Wan features")
    p.add_argument("--demo_index_path", type=str, required=True, help="demo_index.json")
    p.add_argument("--emb_clip_path", type=str, default=None)
    # Training
    p.add_argument("--output_dir", type=str, default="./logs/demo_goal")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--val_split", type=float, default=0.1)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--save_every_epoch", type=int, default=5)
    p.add_argument("--num_workers", type=int, default=4)
    # Model
    p.add_argument("--action_dim", type=int, default=7)
    p.add_argument("--action_seq_len", type=int, default=10)
    p.add_argument("--latent_dim", type=int, default=384)
    p.add_argument("--n_obs_tokens", type=int, default=64)
    p.add_argument("--lambda_sparse", type=float, default=0.01,
                   help="L1 sparsity weight on gate")
    p.add_argument("--n_cross_attn_layers", type=int, default=4)
    p.add_argument("--n_cross_attn_heads", type=int, default=8)
    # Hardware
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def collate_mixed(batch):
    """
    Custom collate for mixed robot + human batches.
    Human samples lack rgb_obs and actions — handle gracefully.
    """
    robot_samples = [s for s in batch if not s.get('is_human_only', False)]
    human_samples = [s for s in batch if s.get('is_human_only', False)]

    result = {}

    if robot_samples:
        # Stack robot samples normally
        result["rgb_obs"] = {
            "rgb_static": torch.stack([s["rgb_obs"]["rgb_static"] for s in robot_samples]),
            "rgb_gripper": torch.stack([s["rgb_obs"]["rgb_gripper"] for s in robot_samples]),
        }
        result["actions"] = torch.stack([s["actions"] for s in robot_samples])
        result["demo_wan_features"] = torch.stack([s["demo_wan_features"] for s in robot_samples])
        result["emb_clip"] = torch.stack([s["emb_clip"] for s in robot_samples])
        result["task_labels"] = torch.stack([s["task_labels"] for s in robot_samples])
        result["emb_labels"] = torch.stack([s["emb_labels"] for s in robot_samples])

    # Add human samples for disentanglement (if any)
    if human_samples:
        h_wan = torch.stack([s["demo_wan_features"] for s in human_samples])
        h_clip = torch.stack([s["emb_clip"] for s in human_samples])
        h_task = torch.stack([s["task_labels"] for s in human_samples])
        h_emb = torch.stack([s["emb_labels"] for s in human_samples])

        if "demo_wan_features" in result:
            result["demo_wan_features"] = torch.cat([result["demo_wan_features"], h_wan])
            result["emb_clip"] = torch.cat([result["emb_clip"], h_clip])
            result["task_labels"] = torch.cat([result["task_labels"], h_task])
            result["emb_labels"] = torch.cat([result["emb_labels"], h_emb])
        else:
            result["demo_wan_features"] = h_wan
            result["emb_clip"] = h_clip
            result["task_labels"] = h_task
            result["emb_labels"] = h_emb

    return result


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "checkpoints"), exist_ok=True)

    # Save config
    with open(os.path.join(args.output_dir, "config.json"), 'w') as f:
        json.dump(vars(args), f, indent=2)

    device = torch.device(args.device)

    # --- Dataset ---
    print("Loading dataset...")
    robot_dataset = LIBERODemoGoalDataset(
        hdf5_dir=args.hdf5_dir,
        wan_feature_dir=args.wan_feature_dir,
        demo_index_path=args.demo_index_path,
        action_chunk_size=args.action_seq_len,
        img_size=224,
        emb_clip_path=args.emb_clip_path,
    )

    human_dataset = LIBEROHumanDemoDataset(
        wan_feature_dir=args.wan_feature_dir,
        demo_index_path=args.demo_index_path,
        emb_clip_path=args.emb_clip_path,
    )

    # Train/val split on robot data (proper separation — no leakage)
    n_val = max(1, int(len(robot_dataset) * args.val_split))
    n_train = len(robot_dataset) - n_val
    train_robot, val_robot = random_split(robot_dataset, [n_train, n_val])

    # Training: train_robot + human demos. Validation: val_robot only.
    train_combined = CombinedDataset(train_robot, human_dataset)

    train_loader = DataLoader(
        train_combined, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
        collate_fn=collate_mixed, drop_last=True,
    )
    val_loader = DataLoader(
        val_robot, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_mixed,
    )

    print(f"Train: {len(train_combined)} samples ({n_train} robot + {len(human_dataset)} human)")
    print(f"Val: {n_val} samples (robot only, NO overlap with train)")

    # --- Model ---
    print("Creating model...")
    model = VPP_Policy_DemoGoal(
        action_dim=args.action_dim,
        action_seq_len=args.action_seq_len,
        latent_dim=args.latent_dim,
        n_obs_tokens=args.n_obs_tokens,
        lambda_sparse=args.lambda_sparse,
        n_cross_attn_layers=args.n_cross_attn_layers,
        n_cross_attn_heads=args.n_cross_attn_heads,
        use_lr_scheduler=False,
        optimizer={
            'transformer_weight_decay': 0.05,
            'learning_rate': args.lr,
            'betas': [0.9, 0.9],
        },
    ).to(device)

    model.process_device()

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {n_params:,} params ({n_trainable:,} trainable)")
    print(f"VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    # --- Optimizer ---
    opt_dict = model.configure_optimizers()
    optimizer = opt_dict["optimizer"]

    # --- EMA ---
    ema = deepcopy(model).to(device)
    ema.eval()
    for p in ema.parameters():
        p.requires_grad = False

    def update_ema(ema_model, model, decay=0.999):
        with torch.no_grad():
            for ema_p, p in zip(ema_model.parameters(), model.parameters()):
                ema_p.data.mul_(decay).add_(p.data, alpha=1 - decay)

    # --- Training loop ---
    print(f"\nTraining for {args.epochs} epochs...")
    best_val_loss = float('inf')
    results = []

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0
        n_batches = 0
        t0 = time.time()

        for batch_idx, batch in enumerate(train_loader):
            # Move to device
            batch = {k: (
                {kk: vv.to(device) for kk, vv in v.items()} if isinstance(v, dict)
                else v.to(device) if isinstance(v, torch.Tensor) else v
            ) for k, v in batch.items()}

            loss = model(batch)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            update_ema(ema, model)

            epoch_loss += loss.item()
            n_batches += 1

            if (batch_idx + 1) % args.log_every == 0:
                avg = epoch_loss / n_batches
                elapsed = time.time() - t0
                print(f"  [E{epoch}][{batch_idx+1}/{len(train_loader)}] loss={avg:.4f} ({elapsed:.1f}s)")

        avg_train_loss = epoch_loss / max(n_batches, 1)

        # Validation
        model.eval()
        val_loss = 0
        n_val = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: (
                    {kk: vv.to(device) for kk, vv in v.items()} if isinstance(v, dict)
                    else v.to(device) if isinstance(v, torch.Tensor) else v
                ) for k, v in batch.items()}
                if 'actions' not in batch:
                    continue
                out = model.validation_step(batch)
                val_loss += out["validation_loss"].item()
                n_val += 1

        avg_val_loss = val_loss / max(n_val, 1)
        elapsed = time.time() - t0

        print(f"Epoch {epoch}: train_loss={avg_train_loss:.4f} val_loss={avg_val_loss:.4f} ({elapsed:.1f}s)")

        results.append({
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "time_s": elapsed,
        })

        # Save checkpoint
        if (epoch + 1) % args.save_every_epoch == 0 or avg_val_loss < best_val_loss:
            ckpt = {
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "val_loss": avg_val_loss,
                "config": vars(args),
            }
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(ckpt, os.path.join(args.output_dir, "checkpoints", "best.pt"))
                print(f"  Saved best checkpoint (val_loss={best_val_loss:.4f})")
            torch.save(ckpt, os.path.join(args.output_dir, "checkpoints", "last.pt"))

    # Save results
    with open(os.path.join(args.output_dir, "results.json"), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nDone. Best val_loss={best_val_loss:.4f}")
    print(f"Checkpoints: {args.output_dir}/checkpoints/")
    print(f"Peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
