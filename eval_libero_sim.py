"""
LIBERO simulation evaluation — rollout trained policy and measure success.
"""

import sys, os, json
sys.path.insert(0, '/tmp/libero_repo')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ['MUJOCO_GL'] = 'egl'

import argparse
import numpy as np
import torch
import torchvision.transforms.functional as TF
from pathlib import Path

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--wan_feature_dir", type=str, default="./data/wan_features_human")
    p.add_argument("--demo_index_path", type=str, default="./data/wan_features_human/demo_index_cross_embodiment.json")
    p.add_argument("--n_episodes", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=200)
    p.add_argument("--n_tasks", type=int, default=3, help="Number of tasks to evaluate")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_videos", action="store_true")
    return p.parse_args()


def load_model(ckpt_path, device):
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
    model = model.to(device).eval()
    model.process_device()
    return model


def load_demo_features(wan_dir, index_path, task_name):
    import random
    with open(index_path) as f:
        idx = json.load(f)
    wan_dir = Path(wan_dir)

    for key in idx:
        if task_name in key or key in task_name:
            chosen = random.choice(idx[key])
            feat = torch.load(wan_dir / chosen, map_location='cpu')
            if isinstance(feat, dict):
                feat = list(feat.values())[0]
            return feat.unsqueeze(0)

    # Fallback to first available
    key = list(idx.keys())[0]
    chosen = random.choice(idx[key])
    return torch.load(wan_dir / chosen, map_location='cpu').unsqueeze(0)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)
    model = load_model(args.checkpoint, device)

    bddl_dir = get_libero_path('bddl_files')
    bench = benchmark.get_benchmark('libero_spatial')()
    task_names = bench.get_task_names()

    results = {}
    all_frames = {}  # For saving video frames
    total_success = 0
    total_episodes = 0

    for task_id in range(min(args.n_tasks, len(task_names))):
        task_name = task_names[task_id]
        task = bench.get_task(task_id)
        bddl_path = os.path.join(bddl_dir, 'libero_spatial', task.bddl_file)

        print(f"\nTask {task_id}: {task_name[:60]}...")

        # Load demo features
        demo_feat = load_demo_features(
            args.wan_feature_dir, args.demo_index_path, task_name
        ).to(device)
        goal = {"demo_wan_features": demo_feat}

        # Create environment
        env = OffScreenRenderEnv(
            bddl_file_name=bddl_path,
            camera_heights=128,
            camera_widths=128,
        )

        task_success = 0
        task_frames = []

        for ep in range(args.n_episodes):
            env.seed(args.seed + ep * 100 + task_id)
            obs = env.reset()
            model.reset()

            ep_frames = [obs["agentview_image"].copy()]
            success = False

            for step in range(args.max_steps):
                # Convert obs to model format
                img = torch.from_numpy(obs["agentview_image"]).permute(2, 0, 1).float() / 255.0
                grip = torch.from_numpy(obs["robot0_eye_in_hand_image"]).permute(2, 0, 1).float() / 255.0
                img = TF.resize(img, [224, 224], antialias=True)
                grip = TF.resize(grip, [224, 224], antialias=True)

                model_obs = {
                    "rgb_obs": {
                        "rgb_static": img.unsqueeze(0).unsqueeze(0).to(device),
                        "rgb_gripper": grip.unsqueeze(0).unsqueeze(0).to(device),
                    }
                }

                with torch.no_grad():
                    action = model.step(model_obs, goal)

                action_np = action.cpu().numpy().flatten()[:7]
                obs, reward, done, info = env.step(action_np)

                if step % 10 == 0:
                    ep_frames.append(obs["agentview_image"].copy())

                if done or reward > 0:
                    success = reward > 0
                    break

            if success:
                task_success += 1
                print(f"  Episode {ep}: SUCCESS (step {step})")
            else:
                print(f"  Episode {ep}: FAIL (timeout)")

            task_frames.append(ep_frames)
            total_episodes += 1

        success_rate = task_success / args.n_episodes
        total_success += task_success
        results[task_name] = {
            "success": task_success, "total": args.n_episodes, "rate": success_rate
        }
        all_frames[task_name] = task_frames
        print(f"  Result: {task_success}/{args.n_episodes} ({success_rate:.0%})")
        env.close()

    overall = total_success / max(total_episodes, 1)
    results["overall"] = {"success": total_success, "total": total_episodes, "rate": overall}

    # Save results
    out_dir = Path(args.checkpoint).parent.parent
    with open(out_dir / "sim_eval_results.json", 'w') as f:
        json.dump(results, f, indent=2)

    # Save rollout frames as a figure
    save_rollout_figure(all_frames, out_dir / "rollout_frames.png")

    print(f"\n{'='*60}")
    print(f"OVERALL: {total_success}/{total_episodes} ({overall:.0%})")
    print(f"{'='*60}")


def save_rollout_figure(all_frames, save_path):
    """Save a grid of rollout frames."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    tasks = list(all_frames.keys())[:3]
    n_tasks = len(tasks)
    if n_tasks == 0:
        return

    fig, axes = plt.subplots(n_tasks, 6, figsize=(18, 3 * n_tasks))
    if n_tasks == 1:
        axes = axes[np.newaxis, :]

    for t_idx, task in enumerate(tasks):
        frames = all_frames[task][0]  # First episode
        n_show = min(6, len(frames))
        step_indices = np.linspace(0, len(frames)-1, n_show).astype(int)

        for f_idx, s_idx in enumerate(step_indices):
            if f_idx < axes.shape[1]:
                axes[t_idx, f_idx].imshow(frames[s_idx])
                axes[t_idx, f_idx].set_title(f'Step {s_idx * 10}', fontsize=8)
                axes[t_idx, f_idx].axis('off')

        axes[t_idx, 0].set_ylabel(task[:30] + '...', fontsize=8, rotation=0, ha='right')

    fig.suptitle('LIBERO Rollout Frames (cross-embodiment policy)', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved rollout figure: {save_path}")


if __name__ == "__main__":
    main()
