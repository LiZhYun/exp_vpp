"""
Diagnose z_task quality: check for collapse, measure variance, compute retrieval.
Run BEFORE and AFTER training to verify the Task Encoder isn't collapsing.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from pathlib import Path


def diagnose_raw_features(wan_dir="./data/wan_features_human"):
    """Check variance of raw Wan features (before Task Encoder)."""
    print("=== Raw Wan Feature Diagnostics ===")
    wan_dir = Path(wan_dir)
    features = []
    for pt_file in sorted(wan_dir.glob("**/*.pt")):
        if pt_file.name in ("emb_clips.pt", "test_features.pt"):
            continue
        feat = torch.load(pt_file, map_location='cpu')
        if isinstance(feat, dict):
            feat = list(feat.values())[0]
        # Pool to single vector for comparison
        features.append(feat.mean(dim=0))  # [1536]

    if len(features) < 2:
        print("  Not enough features to diagnose")
        return

    features = torch.stack(features)  # [N, 1536]
    features = features / features.norm(dim=-1, keepdim=True)

    # Pairwise cosine similarity
    sim_matrix = features @ features.T
    mask = ~torch.eye(len(features), dtype=torch.bool)
    avg_sim = sim_matrix[mask].mean().item()
    min_sim = sim_matrix[mask].min().item()
    max_sim = sim_matrix[mask].max().item()

    print(f"  N features: {len(features)}")
    print(f"  Avg pairwise cosine sim: {avg_sim:.4f}")
    print(f"  Min: {min_sim:.4f}, Max: {max_sim:.4f}")
    print(f"  Feature std per dim: {features.std(dim=0).mean():.6f}")

    if avg_sim > 0.99:
        print("  WARNING: Features nearly collapsed!")
    elif avg_sim > 0.95:
        print("  CAUTION: Features highly similar")
    else:
        print("  OK: Reasonable variance")


def diagnose_trained_ztask(ckpt_path, wan_dir="./data/wan_features_human"):
    """Check z_task quality after Task Encoder."""
    print(f"\n=== Trained z_task Diagnostics ({ckpt_path}) ===")

    from policy_models.VPP_policy_demo_goal import VPP_Policy_DemoGoal

    ckpt = torch.load(ckpt_path, map_location='cpu')
    config = ckpt.get('config', {})

    model = VPP_Policy_DemoGoal(
        action_dim=config.get('action_dim', 7),
        action_seq_len=config.get('action_seq_len', 10),
        latent_dim=config.get('latent_dim', 384),
        n_obs_tokens=config.get('n_obs_tokens', 64),
        task_encoder_depth=config.get('task_encoder_depth', 4),
        task_encoder_latents=config.get('task_encoder_latents', 32),
        use_lr_scheduler=False,
        optimizer={'transformer_weight_decay': 0.05, 'learning_rate': 1e-4, 'betas': [0.9, 0.9]},
    )
    model.load_state_dict(ckpt.get('ema', ckpt['model']), strict=False)
    model.eval()

    # Compute z_task for all demos
    wan_dir = Path(wan_dir)
    z_tasks = []
    with torch.no_grad():
        for pt_file in sorted(wan_dir.glob("**/*.pt")):
            if pt_file.name in ("emb_clips.pt", "test_features.pt"):
                continue
            feat = torch.load(pt_file, map_location='cpu')
            if isinstance(feat, dict):
                feat = list(feat.values())[0]
            z = model.task_encoder(feat.unsqueeze(0))  # [1, 512]
            z_tasks.append(z.squeeze(0))

    if len(z_tasks) < 2:
        print("  Not enough z_tasks to diagnose")
        return

    z_tasks = torch.stack(z_tasks)  # [N, 512]
    z_tasks = z_tasks / z_tasks.norm(dim=-1, keepdim=True)

    sim_matrix = z_tasks @ z_tasks.T
    mask = ~torch.eye(len(z_tasks), dtype=torch.bool)
    avg_sim = sim_matrix[mask].mean().item()
    min_sim = sim_matrix[mask].min().item()
    max_sim = sim_matrix[mask].max().item()

    print(f"  N z_tasks: {len(z_tasks)}")
    print(f"  Avg pairwise cosine sim: {avg_sim:.4f}")
    print(f"  Min: {min_sim:.4f}, Max: {max_sim:.4f}")
    print(f"  z_task std per dim: {z_tasks.std(dim=0).mean():.6f}")
    print(f"  z_task norm (mean): {z_tasks.norm(dim=-1).mean():.4f}")

    if avg_sim > 0.99:
        print("  COLLAPSED: z_task is constant across demos!")
    elif avg_sim > 0.95:
        print("  NEAR-COLLAPSE: z_task has very low variance")
    elif avg_sim > 0.8:
        print("  WEAK: z_task has limited variance")
    else:
        print("  OK: z_task encodes meaningful differences")


if __name__ == "__main__":
    diagnose_raw_features("./data/wan_features_human")
    diagnose_raw_features("./data/wan_features")

    # Check trained models if available
    for ckpt in [
        "./logs/cross_embodiment_v1/checkpoints/best.pt",
        "./logs/ablation_no_disentangle/checkpoints/best.pt",
    ]:
        if os.path.exists(ckpt):
            diagnose_trained_ztask(ckpt)
