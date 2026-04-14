"""
Evaluate trained VPP_Policy_DemoGoal on LIBERO-Spatial tasks.

Rolls out the policy in LIBERO simulation and measures task success rate.

Usage:
    python eval_libero.py \
        --checkpoint ./logs/cross_embodiment_v1/checkpoints/best.pt \
        --wan_feature_dir ./data/wan_features_human \
        --demo_index_path ./data/wan_features_human/demo_index_cross_embodiment.json \
        --n_episodes 10 \
        --device cuda:0
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--wan_feature_dir", type=str, default="./data/wan_features_human")
    p.add_argument("--demo_index_path", type=str, default="./data/wan_features_human/demo_index_cross_embodiment.json")
    p.add_argument("--libero_suite", type=str, default="libero_spatial")
    p.add_argument("--n_episodes", type=int, default=10, help="Episodes per task")
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--render", action="store_true")
    return p.parse_args()


def load_model(checkpoint_path, device):
    """Load trained VPP_Policy_DemoGoal from checkpoint."""
    from policy_models.VPP_policy_demo_goal import VPP_Policy_DemoGoal

    ckpt = torch.load(checkpoint_path, map_location='cpu')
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

    # Load weights (prefer EMA if available)
    if 'ema' in ckpt:
        model.load_state_dict(ckpt['ema'], strict=False)
        print("Loaded EMA weights")
    else:
        model.load_state_dict(ckpt['model'], strict=False)
        print("Loaded model weights")

    model = model.to(device).eval()
    model.process_device()
    return model


def load_demo_features(wan_feature_dir, demo_index_path, task_name):
    """Load a random human demo's Wan features for the given task."""
    import random
    with open(demo_index_path) as f:
        demo_index = json.load(f)

    # Find matching task
    wan_dir = Path(wan_feature_dir)
    matched_key = None
    for key in demo_index:
        if task_name in key or key in task_name:
            matched_key = key
            break

    if matched_key is None:
        # Use first available
        matched_key = list(demo_index.keys())[0]
        print(f"  Warning: no exact match for '{task_name}', using '{matched_key}'")

    demo_files = demo_index[matched_key]
    chosen = random.choice(demo_files)
    feat_path = wan_dir / chosen
    features = torch.load(feat_path, map_location='cpu')
    if isinstance(features, dict):
        features = features.get('features', list(features.values())[0])
    return features.unsqueeze(0)  # [1, N, 1536]


def evaluate_with_libero(model, args):
    """Full LIBERO simulation evaluation."""
    try:
        from libero.libero import benchmark
        from libero.libero.envs import OffScreenRenderEnv
    except ImportError:
        print("LIBERO not installed. Running offline evaluation instead.")
        return evaluate_offline(model, args)

    bench = benchmark.get_benchmark(args.libero_suite)()
    task_names = bench.get_task_names()

    results = {}
    total_success = 0
    total_episodes = 0

    for task_id, task_name in enumerate(task_names):
        print(f"\nTask {task_id}: {task_name}")

        # Load environment
        task = bench.get_task(task_id)
        env_args = {
            "bddl_file_name": task.bddl_file,
            "camera_heights": 128,
            "camera_widths": 128,
        }
        env = OffScreenRenderEnv(**env_args)

        # Load demo features for this task
        demo_features = load_demo_features(
            args.wan_feature_dir, args.demo_index_path, task_name
        ).to(args.device)

        goal = {"demo_wan_features": demo_features}

        task_success = 0
        for ep in range(args.n_episodes):
            env.seed(args.seed + ep)
            obs = env.reset()
            model.reset()

            for step in range(args.max_steps):
                # Convert obs to model format
                img = obs["agentview_image"]  # [H, W, C]
                gripper_img = obs.get("robot0_eye_in_hand_image", img)

                img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
                grip_tensor = torch.from_numpy(gripper_img).permute(2, 0, 1).float() / 255.0

                model_obs = {
                    "rgb_obs": {
                        "rgb_static": img_tensor.unsqueeze(0).unsqueeze(0).to(args.device),
                        "rgb_gripper": grip_tensor.unsqueeze(0).unsqueeze(0).to(args.device),
                    }
                }

                with torch.no_grad():
                    action = model.step(model_obs, goal)

                action_np = action.cpu().numpy().flatten()[:7]
                obs, reward, done, info = env.step(action_np)

                if done or info.get("success", False):
                    if info.get("success", False):
                        task_success += 1
                    break

            total_episodes += 1

        success_rate = task_success / args.n_episodes
        results[task_name] = {
            "success": task_success,
            "total": args.n_episodes,
            "rate": success_rate,
        }
        total_success += task_success
        print(f"  Success: {task_success}/{args.n_episodes} ({success_rate:.1%})")

        env.close()

    overall_rate = total_success / total_episodes if total_episodes > 0 else 0
    results["overall"] = {
        "success": total_success,
        "total": total_episodes,
        "rate": overall_rate,
    }
    return results


def evaluate_offline(model, args):
    """
    Offline evaluation: measure action prediction quality on LIBERO test data.
    Used when LIBERO simulation is not available.
    """
    import h5py
    from policy_models.datasets.libero_dataset import LIBERODemoGoalDataset
    from torch.utils.data import DataLoader

    print("\n=== Offline Evaluation (action prediction quality) ===")

    dataset = LIBERODemoGoalDataset(
        hdf5_dir='./data/libero/libero_spatial',
        wan_feature_dir=args.wan_feature_dir,
        demo_index_path=args.demo_index_path,
        action_chunk_size=10,
        img_size=224,
    )

    # Use last 50 episodes as test set
    test_indices = list(range(len(dataset) - 50, len(dataset)))
    test_subset = torch.utils.data.Subset(dataset, test_indices)
    loader = DataLoader(test_subset, batch_size=1, shuffle=False)

    total_mse = 0
    total_l1 = 0
    n = 0
    per_task = {}

    with torch.no_grad():
        for batch in loader:
            # Move to device
            batch = {k: (
                {kk: vv.to(args.device) for kk, vv in v.items()} if isinstance(v, dict)
                else v.to(args.device) if isinstance(v, torch.Tensor) else v
            ) for k, v in batch.items()}

            out = model.validation_step(batch)
            mse = out["validation_loss"].item()
            total_mse += mse
            n += 1

            task = batch.get('lang_text', ['unknown'])[0] if isinstance(batch.get('lang_text'), list) else batch.get('lang_text', 'unknown')
            if task not in per_task:
                per_task[task] = []
            per_task[task].append(mse)

    avg_mse = total_mse / max(n, 1)
    print(f"\nOverall: MSE={avg_mse:.4f} over {n} test samples")

    results = {"overall_mse": avg_mse, "n_samples": n, "per_task": {}}
    for task, losses in per_task.items():
        avg = sum(losses) / len(losses)
        results["per_task"][task] = {"mse": avg, "n": len(losses)}
        print(f"  {task[:60]}: MSE={avg:.4f} ({len(losses)} samples)")

    return results


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    print(f"Loading model from {args.checkpoint}")
    model = load_model(args.checkpoint, args.device)

    print(f"\nEvaluating on {args.libero_suite}...")
    results = evaluate_with_libero(model, args)

    # Save results
    out_dir = Path(args.checkpoint).parent.parent
    results_path = out_dir / "eval_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    if "overall" in results:
        print(f"\n{'='*60}")
        print(f"Overall success rate: {results['overall']['rate']:.1%}")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
