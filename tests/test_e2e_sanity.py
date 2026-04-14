"""
End-to-end sanity test for the demo-conditioned training pipeline.

Tests the FULL pipeline: model init → data loading → forward → backward →
optimizer step → validation → inference, using synthetic CALVIN-shaped data.

This catches wiring bugs before downloading real data or Wan models.
"""

import sys
sys.path.insert(0, '/home/zhiyuan/Codes/video-prediction-policy')

import os
import json
import tempfile
import torch
from pathlib import Path


def create_synthetic_data(tmp_dir, n_robot=8, n_human_tasks=3, n_demos_per_task=2):
    """Create synthetic CALVIN-shaped data with Wan features and demo index."""
    wan_dir = Path(tmp_dir) / "wan_features"

    # Create demo index: task_name → list of .pt files
    demo_index = {}
    for t in range(n_human_tasks):
        task_name = f"task_{t}"
        task_dir = wan_dir / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        demo_files = []
        for d in range(n_demos_per_task):
            fname = f"demo_{d:03d}.pt"
            # Save single tensor (standardized format)
            torch.save(torch.randn(16, 1536), task_dir / fname)
            demo_files.append(f"{task_name}/{fname}")
        demo_index[task_name] = demo_files

    demo_index_path = Path(tmp_dir) / "demo_index.json"
    with open(demo_index_path, 'w') as f:
        json.dump(demo_index, f)

    # Create CLIP embeddings
    emb_clip_path = Path(tmp_dir) / "emb_clips.pt"
    torch.save({
        'human': torch.randn(512),
        'robot': torch.randn(512),
    }, emb_clip_path)

    # Create task_to_id mapping matching CALVIN-style lang_text
    task_to_id = {f"task_{t}": t for t in range(n_human_tasks)}

    return str(wan_dir), str(demo_index_path), str(emb_clip_path), task_to_id


class SyntheticCalvinDataset(torch.utils.data.Dataset):
    """Mimics CALVIN dataset output format."""

    def __init__(self, n_samples=20, n_tasks=3):
        self.n = n_samples
        self.n_tasks = n_tasks

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        task_id = idx % self.n_tasks
        return {
            "rgb_obs": {
                "rgb_static": torch.randn(1, 3, 224, 224),  # [T=1, C, H, W]
                "rgb_gripper": torch.randn(1, 3, 224, 224),
            },
            "actions": torch.randn(10, 7),  # [action_seq, action_dim]
            "lang_text": f"task_{task_id}",
            "lang": torch.randn(512),
        }


def test_full_training_pipeline():
    """Test: model init → dataset → dataloader → train step → val step."""
    print("\n[TEST] Full training pipeline with synthetic data")

    from policy_models.VPP_policy_demo_goal import VPP_Policy_DemoGoal
    from policy_models.datasets.demo_goal_dataset import DemoGoalDatasetWrapper

    with tempfile.TemporaryDirectory() as tmp_dir:
        # 1. Create synthetic data
        wan_dir, demo_idx_path, emb_clip_path, task_to_id = create_synthetic_data(tmp_dir)

        # 2. Create wrapped dataset
        base_ds = SyntheticCalvinDataset(n_samples=20, n_tasks=3)
        wrapped_ds = DemoGoalDatasetWrapper(
            base_dataset=base_ds,
            wan_feature_dir=wan_dir,
            demo_index_path=demo_idx_path,
            emb_clip_path=emb_clip_path,
            task_to_id=task_to_id,
            include_human_samples=True,
        )

        print(f"  Dataset: {len(base_ds)} robot + {len(wrapped_ds) - len(base_ds)} human = {len(wrapped_ds)} total")
        assert len(wrapped_ds) > len(base_ds), "Should include human samples"

        # 3. Test robot sample
        robot_sample = wrapped_ds[0]
        assert 'demo_wan_features' in robot_sample, "Robot sample missing demo_wan_features"
        assert 'emb_clip' in robot_sample, "Robot sample missing emb_clip"
        assert 'task_labels' in robot_sample, "Robot sample missing task_labels"
        assert 'emb_labels' in robot_sample, "Robot sample missing emb_labels"
        assert robot_sample['emb_labels'] == 1, "Robot emb_label should be 1"
        print("  Robot sample: OK")

        # 4. Test human sample
        human_idx = len(base_ds)  # first human sample
        human_sample = wrapped_ds[human_idx]
        assert human_sample.get('is_human_only', False), "Human sample should have is_human_only=True"
        assert human_sample['emb_labels'] == 0, "Human emb_label should be 0"
        print("  Human sample: OK")

        # 5. Create model
        model = VPP_Policy_DemoGoal(
            action_dim=7,
            action_seq_len=10,
            obs_seq_len=1,
            latent_dim=384,
            n_obs_tokens=16,  # small for test
            task_encoder_depth=1,
            task_encoder_latents=8,
            wan_feature_dim=1536,
            use_lr_scheduler=False,
            optimizer={'transformer_weight_decay': 0.05, 'learning_rate': 1e-4, 'betas': [0.9, 0.9]},
        )
        model = model.cpu()
        print(f"  Model: {sum(p.numel() for p in model.parameters()):,} params")

        # 6. Configure optimizer (same as training script)
        opt_dict = model.configure_optimizers()
        opt = opt_dict["optimizer"]
        print("  Optimizer: OK")

        # 7. Training step (robot sample) — add batch dim to mimic DataLoader
        def add_batch_dim(sample):
            batched = {}
            for k, v in sample.items():
                if isinstance(v, dict):
                    batched[k] = {kk: vv.unsqueeze(0) for kk, vv in v.items()}
                elif isinstance(v, torch.Tensor):
                    batched[k] = v.unsqueeze(0)
                else:
                    batched[k] = v
            return batched

        robot_batch = add_batch_dim(robot_sample)

        model.train()
        loss = model.forward(robot_batch)
        assert loss.requires_grad, "Loss should be differentiable"
        opt.zero_grad()
        loss.backward()
        opt.step()
        print(f"  Training step: loss={loss.item():.4f} OK")

        # 8. Validation step
        model.eval()
        with torch.no_grad():
            val_out = model.validation_step(robot_batch)
        assert "validation_loss" in val_out, "validation_step should return validation_loss"
        print(f"  Validation step: val_loss={val_out['validation_loss'].item():.4f} OK")

        # 9. Inference step (CALVIN-compatible)
        model.reset()
        goal = {"demo_wan_features": robot_sample["demo_wan_features"].unsqueeze(0)}
        obs_batched = {"rgb_obs": {k: v.unsqueeze(0) for k, v in robot_sample["rgb_obs"].items()}}

        with torch.no_grad():
            action = model.step(obs_batched, goal)
        assert action.shape[-1] == 7, f"Action dim should be 7, got {action.shape}"
        print(f"  Inference step: action shape {action.shape} OK")

    print("[PASS] Full training pipeline works end-to-end")


def test_missing_demo_features_errors():
    """Test: demo mode hard-errors when demo_wan_features is missing."""
    print("\n[TEST] Missing demo features raises error")

    from policy_models.VPP_policy_demo_goal import VPP_Policy_DemoGoal

    model = VPP_Policy_DemoGoal(
        action_dim=7, action_seq_len=10, latent_dim=384,
        n_obs_tokens=8, task_encoder_depth=1, task_encoder_latents=4,
        use_lr_scheduler=False,
        optimizer={'transformer_weight_decay': 0.05, 'learning_rate': 1e-4, 'betas': [0.9, 0.9]},
    )

    # Should raise ValueError when demo_wan_features is missing
    try:
        model.compute_goal({"lang_text": "pick up the block"})
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "demo_wan_features" in str(e)
        print("[PASS] Hard error on missing demo features")


def test_dataset_error_on_unknown_task():
    """Test: dataset raises KeyError on unmapped task."""
    print("\n[TEST] Unknown task raises error")

    from policy_models.datasets.demo_goal_dataset import DemoGoalDatasetWrapper

    with tempfile.TemporaryDirectory() as tmp_dir:
        wan_dir, demo_idx_path, emb_clip_path, task_to_id = create_synthetic_data(tmp_dir)

        class BadTaskDataset(torch.utils.data.Dataset):
            def __len__(self): return 1
            def __getitem__(self, idx):
                return {"lang_text": "completely_unknown_task", "rgb_obs": {}, "actions": torch.zeros(10, 7)}

        wrapped = DemoGoalDatasetWrapper(
            base_dataset=BadTaskDataset(),
            wan_feature_dir=wan_dir,
            demo_index_path=demo_idx_path,
            task_to_id=task_to_id,
            include_human_samples=False,
        )

        try:
            wrapped[0]
            assert False, "Should have raised KeyError"
        except KeyError as e:
            assert "completely_unknown_task" in str(e)
            print("[PASS] Unknown task raises KeyError")


if __name__ == "__main__":
    print("=" * 60)
    print("End-to-End Sanity Tests")
    print("=" * 60)

    test_missing_demo_features_errors()
    test_dataset_error_on_unknown_task()
    test_full_training_pipeline()

    print("\n" + "=" * 60)
    print("ALL E2E SANITY TESTS PASSED")
    print("=" * 60)
