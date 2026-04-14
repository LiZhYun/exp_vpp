"""
Generate rollout videos for all methods on LIBERO-Spatial.
Saves MP4 videos and a side-by-side comparison grid.
"""

import sys, os, json
sys.path.insert(0, '/tmp/libero_repo')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['MUJOCO_GL'] = 'egl'

import numpy as np
import torch
import torchvision.transforms.functional as TF
from pathlib import Path
import imageio

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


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
    return model.to(device).eval()


def load_demo_features(wan_dir, index_path):
    import random
    with open(index_path) as f:
        idx = json.load(f)
    key = list(idx.keys())[0]
    chosen = random.choice(idx[key])
    feat = torch.load(Path(wan_dir) / chosen, map_location='cpu')
    if isinstance(feat, dict):
        feat = list(feat.values())[0]
    return feat.unsqueeze(0)


def rollout_one_episode(model, env, goal, device, max_steps=150):
    """Run one episode, return frames and success."""
    obs = env.reset()
    model.reset()
    frames = [obs["agentview_image"].copy()]
    success = False

    for step in range(max_steps):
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
        frames.append(obs["agentview_image"].copy())

        if done or reward > 0:
            success = reward > 0
            break

    return frames, success


def main():
    device = torch.device("cuda:0")
    out_dir = Path("./figures/rollout_videos")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Methods to evaluate
    methods = {
        "ours_human_demo": {
            "ckpt": "./logs/cross_embodiment_v1/checkpoints/best.pt",
            "wan_dir": "./data/wan_features_human",
            "index": "./data/wan_features_human/demo_index_cross_embodiment.json",
            "label": "Ours (human demo + dis)",
        },
        "ablation_no_dis": {
            "ckpt": "./logs/ablation_no_disentangle/checkpoints/best.pt",
            "wan_dir": "./data/wan_features_human",
            "index": "./data/wan_features_human/demo_index_cross_embodiment.json",
            "label": "Human demo, NO dis",
        },
        "baseline_no_demo": {
            "ckpt": "./logs/baseline_no_demo/checkpoints/best.pt",
            "wan_dir": "./data/wan_features",
            "index": "./data/wan_features/demo_index.json",
            "label": "No demo (random)",
        },
        "baseline_zero_goal": {
            "ckpt": "./logs/baseline_zero_goal/checkpoints/best.pt",
            "wan_dir": "./data/wan_features",
            "index": "./data/wan_features/demo_index.json",
            "label": "Zero goal",
        },
    }

    # Setup LIBERO environment (use task 0)
    bddl_dir = get_libero_path('bddl_files')
    bench = benchmark.get_benchmark('libero_spatial')()
    task = bench.get_task(0)
    task_name = bench.get_task_names()[0]
    bddl_path = os.path.join(bddl_dir, 'libero_spatial', task.bddl_file)

    print(f"Task: {task_name[:60]}...")
    print(f"Generating rollout videos for {len(methods)} methods\n")

    all_method_frames = {}

    for method_name, cfg in methods.items():
        print(f"--- {cfg['label']} ---")

        if not os.path.exists(cfg['ckpt']):
            print(f"  Checkpoint not found: {cfg['ckpt']}")
            continue

        model = load_model(cfg['ckpt'], device)
        model.process_device()

        # Load demo features (for methods that use them)
        if "no_demo" in method_name:
            # Random features
            demo_feat = torch.randn(1, 512, 1536).to(device)
        elif "zero" in method_name:
            demo_feat = torch.zeros(1, 512, 1536).to(device)
        else:
            demo_feat = load_demo_features(cfg['wan_dir'], cfg['index']).to(device)

        goal = {"demo_wan_features": demo_feat}

        env = OffScreenRenderEnv(bddl_file_name=bddl_path, camera_heights=256, camera_widths=256)
        env.seed(42)

        frames, success = rollout_one_episode(model, env, goal, device, max_steps=100)
        env.close()

        result = "SUCCESS" if success else "FAIL"
        print(f"  {result} ({len(frames)} frames)")

        # Save individual video
        video_path = out_dir / f"{method_name}.mp4"
        imageio.mimsave(str(video_path), frames, fps=20)
        print(f"  Saved: {video_path}")

        all_method_frames[cfg['label']] = frames

        del model
        torch.cuda.empty_cache()

    # Generate side-by-side comparison image (key frames)
    print("\nGenerating comparison figure...")
    generate_comparison(all_method_frames, out_dir / "comparison_grid.png")
    print(f"\nAll videos saved to {out_dir}/")


def generate_comparison(all_frames, save_path):
    """Side-by-side grid: rows=methods, cols=timesteps."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    methods = list(all_frames.keys())
    n_methods = len(methods)
    n_cols = 6  # timesteps to show

    fig, axes = plt.subplots(n_methods, n_cols, figsize=(3 * n_cols, 3 * n_methods))
    if n_methods == 1:
        axes = axes[np.newaxis, :]

    for m_idx, method in enumerate(methods):
        frames = all_frames[method]
        n_frames = len(frames)
        indices = np.linspace(0, n_frames - 1, n_cols).astype(int)

        for c_idx, f_idx in enumerate(indices):
            axes[m_idx, c_idx].imshow(frames[f_idx])
            axes[m_idx, c_idx].axis('off')
            if m_idx == 0:
                axes[m_idx, c_idx].set_title(f'Step {f_idx}', fontsize=10)

        axes[m_idx, 0].set_ylabel(method, fontsize=9, rotation=90, va='center')

    fig.suptitle('LIBERO Rollout Comparison: All Methods\n(Task: pick up bowl and place on plate)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    main()
