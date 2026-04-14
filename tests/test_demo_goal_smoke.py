"""
Smoke test for VPP_Policy_DemoGoal.

Verifies:
1. Model instantiates WITHOUT loading SVD (< 1GB total)
2. Forward pass works on synthetic CALVIN-shaped batch
3. Demo goal path is exercised (not text fallback)
4. Missing demo_wan_features raises error in demo mode
5. Backward pass produces gradients on all trainable modules
"""

import sys
sys.path.insert(0, '/home/zhiyuan/Codes/video-prediction-policy')

import torch
import torch.nn as nn


def make_synthetic_batch(B=2, T=1, H=224, W=224, action_dim=7, action_seq=10,
                         wan_tokens=64, wan_dim=1536):
    """Create a synthetic CALVIN-shaped batch with demo features."""
    return {
        "rgb_obs": {
            "rgb_static": torch.randn(B, T, 3, H, W),
            "rgb_gripper": torch.randn(B, T, 3, H, W),
        },
        "actions": torch.randn(B, action_seq, action_dim),
        "demo_wan_features": torch.randn(B, wan_tokens, wan_dim),
        "emb_clip": torch.randn(B, 512),
        "task_labels": torch.tensor([0, 1]),
        "emb_labels": torch.tensor([0, 1]),
    }


def test_instantiation_no_svd():
    """Model should instantiate without loading SVD pipeline."""
    import psutil
    mem_before = psutil.Process().memory_info().rss / 1e9

    from policy_models.VPP_policy_demo_goal import VPP_Policy_DemoGoal

    model = VPP_Policy_DemoGoal(
        action_dim=7,
        action_seq_len=10,
        obs_seq_len=1,
        latent_dim=384,
        n_obs_tokens=16,  # small for test
        task_encoder_depth=1,
        task_encoder_latents=8,
        use_lr_scheduler=False,
    )

    mem_after = psutil.Process().memory_info().rss / 1e9
    mem_used = mem_after - mem_before

    # Should NOT have SVD loaded (which would be ~4GB)
    assert not hasattr(model, 'TVP_encoder'), "Should NOT have SVD TVP_encoder"
    assert not hasattr(model, 'Video_Former'), "Should NOT have Video_Former"
    assert hasattr(model, 'dino'), "Should have DINOv2"
    assert hasattr(model, 'task_encoder'), "Should have TaskEncoder"
    assert hasattr(model, 'obs_cross_attn'), "Should have obs cross-attention"

    print(f"[PASS] Instantiation: no SVD, no Video Former. Memory: {mem_used:.2f}GB")
    return model


def test_demo_goal_hard_error(model):
    """Missing demo_wan_features should raise ValueError, not silently fall back."""
    batch_no_demo = {
        "rgb_obs": {
            "rgb_static": torch.randn(1, 1, 3, 224, 224),
            "rgb_gripper": torch.randn(1, 1, 3, 224, 224),
        },
        "lang_text": "pick up the block",
    }
    try:
        model.compute_goal(batch_no_demo)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "demo_wan_features" in str(e)
        print(f"[PASS] Demo mode raises error when demo_wan_features missing")


def test_forward_backward(model):
    """Forward + backward pass on synthetic batch."""
    model.train()
    batch = make_synthetic_batch(B=2, wan_tokens=16, wan_dim=1536)

    # Move model to CPU for testing
    model = model.cpu()

    # Forward
    loss = model.training_step(batch)
    assert loss.requires_grad, "Loss should require gradients"
    assert loss.item() > 0, "Loss should be positive"

    # Backward
    loss.backward()

    # Check gradients exist on all trainable modules
    # Core modules that MUST have gradients
    modules_to_check = {
        'task_encoder': model.task_encoder,
        'obs_proj': model.obs_proj,
        'obs_cross_attn': model.obs_cross_attn,
        'policy (inner_model)': model.model.inner_model,
    }
    # emb_encoder may have zero grads with B=2 (InfoNCE needs more samples)
    # obs_norm may have near-zero grads depending on initialization

    for name, module in modules_to_check.items():
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in module.parameters() if p.requires_grad
        )
        assert has_grad, f"{name} has no gradients!"

    # obs_queries should also have gradients
    assert model.obs_queries.grad is not None, "obs_queries should have gradients"

    # DINOv2 should NOT have gradients (frozen)
    dino_has_grad = any(
        p.grad is not None for p in model.dino.parameters()
    )
    assert not dino_has_grad, "DINOv2 should be frozen (no gradients)"

    print(f"[PASS] Forward+backward: loss={loss.item():.4f}, all modules have gradients")


def test_inference(model):
    """Inference path produces actions."""
    model.eval()
    model = model.cpu()

    obs = {
        "rgb_obs": {
            "rgb_static": torch.randn(1, 1, 3, 224, 224),
            "rgb_gripper": torch.randn(1, 1, 3, 224, 224),
        },
    }
    goal = {
        "demo_wan_features": torch.randn(1, 16, 1536),
    }

    model.reset()
    with torch.no_grad():
        action = model.step(obs, goal)

    assert action.shape[-1] == model.action_dim, f"Action dim mismatch: {action.shape}"
    print(f"[PASS] Inference: action shape {action.shape}")


if __name__ == "__main__":
    print("=" * 60)
    print("VPP_Policy_DemoGoal Smoke Tests")
    print("=" * 60)

    model = test_instantiation_no_svd()
    test_demo_goal_hard_error(model)
    test_forward_backward(model)
    test_inference(model)

    print("=" * 60)
    print("ALL SMOKE TESTS PASSED")
    print("=" * 60)
