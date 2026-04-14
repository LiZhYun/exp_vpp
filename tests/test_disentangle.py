"""
Unit tests for disentanglement modules.

Verifies:
1. CLUB estimator trains correctly (loss decreases)
2. InfoNCE produces correct gradients with positive/negative pairs
3. DisentanglementObjective maintains separate CLUB optimizer
4. Gradient flow: main loss gradients reach task/emb encoders
5. CLUB optimizer is independent from main optimizer
"""

import torch
import torch.nn as nn
import sys
sys.path.insert(0, '/home/zhiyuan/Codes/video-prediction-policy')

from policy_models.module.disentangle_loss import CLUBEstimator, InfoNCELoss, DisentanglementObjective
from policy_models.module.task_encoder import TaskEncoder, EmbodimentEncoder


def test_club_estimator_training():
    """CLUB estimator loss should decrease with training."""
    club = CLUBEstimator(task_dim=64, emb_dim=32, hidden_dim=64)
    optimizer = torch.optim.Adam(club.parameters(), lr=1e-3)

    # Create correlated data (high MI)
    z_task = torch.randn(32, 64)
    z_emb = z_task[:, :32] + 0.1 * torch.randn(32, 32)  # Correlated

    initial_loss = club.learning_loss(z_task, z_emb).item()

    for _ in range(50):
        optimizer.zero_grad()
        loss = club.learning_loss(z_task, z_emb)
        loss.backward()
        optimizer.step()

    final_loss = club.learning_loss(z_task, z_emb).item()
    assert final_loss < initial_loss, f"CLUB training should decrease loss: {initial_loss:.4f} -> {final_loss:.4f}"
    print(f"[PASS] CLUB training: {initial_loss:.4f} -> {final_loss:.4f}")


def test_club_mi_upper_bound():
    """CLUB loss should be higher for correlated vs independent pairs."""
    club = CLUBEstimator(task_dim=64, emb_dim=32, hidden_dim=64)
    optimizer = torch.optim.Adam(club.parameters(), lr=1e-3)

    # Train on correlated data
    z_task = torch.randn(32, 64)
    z_emb_corr = z_task[:, :32] + 0.1 * torch.randn(32, 32)

    for _ in range(100):
        optimizer.zero_grad()
        loss = club.learning_loss(z_task, z_emb_corr)
        loss.backward()
        optimizer.step()

    mi_corr = club(z_task, z_emb_corr).item()
    mi_indep = club(z_task, torch.randn(32, 32)).item()

    assert mi_corr > mi_indep, f"Correlated MI ({mi_corr:.4f}) should > independent MI ({mi_indep:.4f})"
    print(f"[PASS] CLUB MI bound: correlated={mi_corr:.4f}, independent={mi_indep:.4f}")


def test_infonce_gradients():
    """InfoNCE should pull same-class embeddings together."""
    loss_fn = InfoNCELoss(temperature=0.1)

    embeddings = torch.randn(8, 64, requires_grad=True)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])

    loss = loss_fn(embeddings, labels)
    loss.backward()

    assert embeddings.grad is not None, "Gradients should flow to embeddings"
    assert loss.item() > 0, f"Loss should be positive: {loss.item()}"
    print(f"[PASS] InfoNCE loss={loss.item():.4f}, grad norm={embeddings.grad.norm():.4f}")


def test_infonce_no_positives():
    """InfoNCE should handle cases with no positive pairs gracefully."""
    loss_fn = InfoNCELoss(temperature=0.1)

    embeddings = torch.randn(4, 64, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 3])  # All unique — no positive pairs

    loss = loss_fn(embeddings, labels)
    assert loss.item() == 0.0, f"No positive pairs should give 0 loss: {loss.item()}"
    print("[PASS] InfoNCE with no positive pairs returns 0")


def test_disentanglement_objective_separate_optimizers():
    """CLUB optimizer should be independent from main model optimizer."""
    objective = DisentanglementObjective(task_dim=64, emb_dim=32, club_lr=1e-3)

    # Simulate main model
    task_enc = nn.Linear(128, 64)
    emb_enc = nn.Linear(128, 32)
    main_optimizer = torch.optim.Adam(
        list(task_enc.parameters()) + list(emb_enc.parameters()), lr=1e-4
    )

    # Get initial CLUB params
    club_params_before = [p.clone() for p in objective.club.parameters()]

    # Training step
    x = torch.randn(16, 128)
    z_task = task_enc(x)
    z_emb = emb_enc(x)

    # Update CLUB (should only change CLUB params)
    objective._step_count = objective.club_update_freq - 1  # Force update
    objective.update_club(z_task, z_emb)

    club_params_after = [p.clone() for p in objective.club.parameters()]
    club_changed = any(
        not torch.equal(a, b) for a, b in zip(club_params_before, club_params_after)
    )
    assert club_changed, "CLUB params should change after update_club()"

    # Main optimizer step should NOT change CLUB params
    club_params_before2 = [p.clone() for p in objective.club.parameters()]
    main_optimizer.zero_grad()
    z_task = task_enc(x)
    z_emb = emb_enc(x)
    task_labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 1, 1, 2, 2, 3, 3])
    emb_labels = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1])
    losses = objective(z_task, z_emb, task_labels, emb_labels)
    losses['total'].backward()
    main_optimizer.step()

    club_params_after2 = [p.clone() for p in objective.club.parameters()]
    club_unchanged = all(
        torch.equal(a, b) for a, b in zip(club_params_before2, club_params_after2)
    )
    assert club_unchanged, "Main optimizer should NOT change CLUB params"
    print("[PASS] CLUB optimizer is independent from main optimizer")


def test_gradient_flow_to_encoders():
    """Main disentanglement loss should produce gradients for task/emb encoders."""
    objective = DisentanglementObjective(task_dim=512, emb_dim=256)
    task_enc = TaskEncoder(wan_feature_dim=1536, output_dim=512, latent_dim=256, n_latents=8, depth=2)
    emb_enc = EmbodimentEncoder(clip_dim=512, output_dim=256)

    # Forward pass
    wan_features = torch.randn(4, 64, 1536)  # [B, T, D]
    clip_features = torch.randn(4, 512)
    task_labels = torch.tensor([0, 0, 1, 1])
    emb_labels = torch.tensor([0, 1, 0, 1])

    z_task = task_enc(wan_features)
    z_emb = emb_enc(clip_features)

    losses = objective(z_task, z_emb, task_labels, emb_labels)
    losses['total'].backward()

    # Check gradients exist for both encoders
    task_grad_norm = sum(p.grad.norm().item() for p in task_enc.parameters() if p.grad is not None)
    emb_grad_norm = sum(p.grad.norm().item() for p in emb_enc.parameters() if p.grad is not None)

    assert task_grad_norm > 0, "Task encoder should receive gradients"
    assert emb_grad_norm > 0, "Embodiment encoder should receive gradients"
    print(f"[PASS] Gradient flow: task_enc grad_norm={task_grad_norm:.4f}, emb_enc grad_norm={emb_grad_norm:.4f}")


def test_club_gradient_freeze_during_main_loss():
    """CLUB params should NOT receive gradients when requires_grad_(False) is used."""
    objective = DisentanglementObjective(task_dim=64, emb_dim=32, club_lr=1e-3)
    task_enc = nn.Linear(128, 64)
    emb_enc = nn.Linear(128, 32)

    x = torch.randn(8, 128)
    z_task = task_enc(x)
    z_emb = emb_enc(x)
    task_labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    emb_labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])

    # Freeze CLUB before main loss (as the training protocol requires)
    objective.club.requires_grad_(False)
    losses = objective(z_task, z_emb, task_labels, emb_labels)
    losses['total'].backward()

    club_has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in objective.club.parameters()
    )
    assert not club_has_grad, "CLUB params should have NO gradients when frozen"

    # But task/emb encoders should still have gradients
    task_has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in task_enc.parameters())
    assert task_has_grad, "Task encoder should receive gradients even when CLUB is frozen"

    # Re-enable for CLUB training
    objective.club.requires_grad_(True)
    print("[PASS] CLUB gradient freeze prevents leakage during main loss")


def test_task_encoder_output_shape():
    """Task encoder should produce correct output dimensions."""
    enc = TaskEncoder(wan_feature_dim=1536, output_dim=512, latent_dim=256, n_latents=16, depth=3)
    x = torch.randn(2, 100, 1536)  # [B, T, D]
    z = enc(x)
    assert z.shape == (2, 512), f"Expected (2, 512), got {z.shape}"
    print(f"[PASS] TaskEncoder output shape: {z.shape}")


def test_embodiment_encoder_output_shape():
    """Embodiment encoder should produce correct output dimensions."""
    enc = EmbodimentEncoder(clip_dim=512, output_dim=256)
    x = torch.randn(4, 512)
    z = enc(x)
    assert z.shape == (4, 256), f"Expected (4, 256), got {z.shape}"
    print(f"[PASS] EmbodimentEncoder output shape: {z.shape}")


if __name__ == "__main__":
    print("=" * 60)
    print("Disentanglement Module Tests")
    print("=" * 60)

    test_club_estimator_training()
    test_club_mi_upper_bound()
    test_infonce_gradients()
    test_infonce_no_positives()
    test_disentanglement_objective_separate_optimizers()
    test_gradient_flow_to_encoders()
    test_club_gradient_freeze_during_main_loss()
    test_task_encoder_output_shape()
    test_embodiment_encoder_output_shape()

    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
