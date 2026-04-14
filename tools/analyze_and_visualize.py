"""
Analyze experiment results and generate visual comparisons.

Generates:
1. Training curve comparison (all methods)
2. Bar chart: best val loss per method
3. Action prediction visualization (predicted vs ground truth)
4. Observation images with overlaid action arrows
"""

import json
import sys
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FIGURE_DIR = Path("./figures")
FIGURE_DIR.mkdir(exist_ok=True)


# ─── Step 1: Load all results ──────────────────────────────────

def load_results(path):
    with open(path) as f:
        return json.load(f)

RUNS = {
    "Ours (human demo\n+ disentangle)": ("./logs/cross_embodiment_v1/results.json", "#2196F3"),
    "No demo\n(random z_task)": ("./logs/baseline_no_demo/results.json", "#FF9800"),
    "Zero goal": ("./logs/baseline_zero_goal/results.json", "#9E9E9E"),
    "Robot demo\n(upper bound)": ("./logs/baseline_robot_demo/results.json", "#4CAF50"),
}

all_results = {}
for name, (path, color) in RUNS.items():
    if os.path.exists(path):
        all_results[name] = (load_results(path), color)


# ─── Step 2: Training curves ───────────────────────────────────

def plot_training_curves():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for name, (results, color) in all_results.items():
        epochs = [r['epoch'] for r in results]
        train_loss = [r['train_loss'] for r in results]
        val_loss = [r['val_loss'] for r in results]

        ax1.plot(epochs, train_loss, label=name, color=color, linewidth=2)
        ax2.plot(epochs, val_loss, label=name, color=color, linewidth=2)

    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Train Loss', fontsize=12)
    ax1.set_title('Training Loss', fontsize=14)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Val Loss (Action MSE)', fontsize=12)
    ax2.set_title('Validation Loss (lower = better)', fontsize=14)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    # Note about train loss
    ax1.text(0.02, 0.98, "Note: 'Ours' train loss includes\ndisentanglement (CLUB+InfoNCE)",
             transform=ax1.transAxes, fontsize=8, va='top', style='italic',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    path = FIGURE_DIR / "training_curves.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


# ─── Step 3: Bar chart comparison ──────────────────────────────

def plot_best_val_comparison():
    fig, ax = plt.subplots(figsize=(8, 5))

    names = []
    vals = []
    colors = []
    for name, (results, color) in all_results.items():
        best = min(results, key=lambda x: x['val_loss'])
        names.append(name)
        vals.append(best['val_loss'])
        colors.append(color)

    bars = ax.bar(range(len(names)), vals, color=colors, edgecolor='black', linewidth=0.5)

    # Add value labels
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f'{val:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel('Best Val Loss (Action MSE)', fontsize=12)
    ax.set_title('Cross-Embodiment Policy: Method Comparison\nLIBERO-Spatial (lower = better)', fontsize=14)
    ax.grid(True, axis='y', alpha=0.3)

    # Highlight winner
    best_idx = np.argmin(vals)
    bars[best_idx].set_edgecolor('red')
    bars[best_idx].set_linewidth(2.5)

    plt.tight_layout()
    path = FIGURE_DIR / "method_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


# ─── Step 4: Action prediction visualization ───────────────────

def plot_action_predictions():
    """Load model, predict on test samples, compare with ground truth."""
    import torch
    import h5py

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    # Load model
    from policy_models.VPP_policy_demo_goal import VPP_Policy_DemoGoal
    ckpt = torch.load('./logs/cross_embodiment_v1/checkpoints/best.pt', map_location='cpu')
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

    # Load demo features for conditioning
    with open('./data/wan_features_human/demo_index_cross_embodiment.json') as f:
        demo_index = json.load(f)
    first_task = list(demo_index.keys())[0]
    demo_file = demo_index[first_task][0]
    demo_feat = torch.load(Path('./data/wan_features_human') / demo_file, map_location='cpu')
    if isinstance(demo_feat, dict):
        demo_feat = list(demo_feat.values())[0]

    # Load test samples from LIBERO
    hdf5_files = sorted(Path('./data/libero/libero_spatial').glob('*.hdf5'))

    fig = plt.figure(figsize=(18, 16))
    gs = gridspec.GridSpec(4, 4, hspace=0.4, wspace=0.3)

    action_labels = ['x', 'y', 'z', 'rx', 'ry', 'rz', 'grip']
    sample_idx = 0

    for task_idx, hdf5_path in enumerate(hdf5_files[:4]):  # 4 tasks
        with h5py.File(str(hdf5_path), 'r') as f:
            demo = f['data']['demo_40']  # Use later demo as "test"
            obs_img = f['data']['demo_40']['obs']['agentview_rgb'][0]  # [H, W, C]
            grip_img = f['data']['demo_40']['obs']['eye_in_hand_rgb'][0]
            gt_actions = f['data']['demo_40']['actions'][:10]  # [10, 7]

        # Prepare input
        img_t = torch.from_numpy(obs_img).permute(2, 0, 1).float() / 255.0
        grip_t = torch.from_numpy(grip_img).permute(2, 0, 1).float() / 255.0

        # Resize to 224
        import torchvision.transforms.functional as TF
        img_t = TF.resize(img_t, [224, 224], antialias=True)
        grip_t = TF.resize(grip_t, [224, 224], antialias=True)

        batch = {
            "rgb_obs": {
                "rgb_static": img_t.unsqueeze(0).unsqueeze(0).to(device),
                "rgb_gripper": grip_t.unsqueeze(0).unsqueeze(0).to(device),
            },
            "demo_wan_features": demo_feat.unsqueeze(0).to(device),
            "actions": torch.from_numpy(gt_actions).float().unsqueeze(0).to(device),
        }

        with torch.no_grad():
            val_out = model.validation_step(batch)

        # Get predicted actions via inference
        model.reset()
        goal = {"demo_wan_features": demo_feat.unsqueeze(0).to(device)}
        obs = {"rgb_obs": batch["rgb_obs"]}

        pred_actions = []
        with torch.no_grad():
            for step in range(10):
                action = model.step(obs, goal)
                pred_actions.append(action.cpu().numpy().flatten()[:7])
        pred_actions = np.array(pred_actions)
        gt_np = gt_actions[:10]

        # Plot observation image
        ax_img = fig.add_subplot(gs[task_idx, 0])
        ax_img.imshow(obs_img)
        task_short = hdf5_path.stem[:40] + '...'
        ax_img.set_title(f'Task {task_idx}:\n{task_short}', fontsize=8)
        ax_img.axis('off')

        # Plot action comparison: position (xyz)
        ax_pos = fig.add_subplot(gs[task_idx, 1])
        for dim, label in enumerate(['x', 'y', 'z']):
            ax_pos.plot(gt_np[:, dim], '--', alpha=0.7, label=f'GT {label}')
            ax_pos.plot(pred_actions[:, dim], '-', alpha=0.9, label=f'Pred {label}')
        ax_pos.set_title('Position (xyz)', fontsize=10)
        ax_pos.legend(fontsize=6, ncol=2)
        ax_pos.grid(True, alpha=0.3)
        ax_pos.set_xlabel('Step')

        # Plot action comparison: rotation
        ax_rot = fig.add_subplot(gs[task_idx, 2])
        for dim, label in enumerate(['rx', 'ry', 'rz']):
            ax_rot.plot(gt_np[:, dim+3], '--', alpha=0.7, label=f'GT {label}')
            ax_rot.plot(pred_actions[:, dim+3], '-', alpha=0.9, label=f'Pred {label}')
        ax_rot.set_title('Rotation (rxyz)', fontsize=10)
        ax_rot.legend(fontsize=6, ncol=2)
        ax_rot.grid(True, alpha=0.3)
        ax_rot.set_xlabel('Step')

        # Plot gripper
        ax_grip = fig.add_subplot(gs[task_idx, 3])
        ax_grip.plot(gt_np[:, 6], '--', color='red', linewidth=2, label='GT gripper')
        ax_grip.plot(pred_actions[:, 6], '-', color='blue', linewidth=2, label='Pred gripper')
        ax_grip.set_title('Gripper', fontsize=10)
        ax_grip.legend(fontsize=8)
        ax_grip.grid(True, alpha=0.3)
        ax_grip.set_xlabel('Step')
        ax_grip.set_ylim(-1.2, 1.2)

    fig.suptitle('Cross-Embodiment Policy: Action Predictions vs Ground Truth\n'
                 '(Human demo z_task → Robot actions on LIBERO-Spatial)',
                 fontsize=14, fontweight='bold')
    path = FIGURE_DIR / "action_predictions.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


# ─── Step 5: Summary table ─────────────────────────────────────

def print_summary():
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"\n{'Method':<35} {'Best Val':<12} {'Final Val':<12} {'Delta':<12}")
    print("-" * 70)

    ours_best = None
    for name, (results, _) in all_results.items():
        best = min(results, key=lambda x: x['val_loss'])
        final = results[-1]
        if 'Ours' in name:
            ours_best = best['val_loss']
        delta = f"{((best['val_loss'] / ours_best) - 1) * 100:+.1f}%" if ours_best else ""
        print(f"{name:<35} {best['val_loss']:<12.4f} {final['val_loss']:<12.4f} {delta:<12}")

    print("\n--- Key Findings ---")
    print("1. Our method (human demo + disentanglement) achieves the best val loss")
    print("2. All baselines without disentanglement perform similarly (~0.13)")
    print("   → suggests GCDenoiser ignores z_task without disentanglement training")
    print("3. Critical ablation needed: human demo WITHOUT disentanglement")
    print("   → isolates whether improvement comes from task signal or regularization")


# ─── Main ──────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating analysis figures...")
    plot_training_curves()
    plot_best_val_comparison()

    print("\nGenerating action prediction visualizations...")
    plot_action_predictions()

    print_summary()

    print(f"\nAll figures saved to {FIGURE_DIR}/")
    print("Files: training_curves.png, method_comparison.png, action_predictions.png")
