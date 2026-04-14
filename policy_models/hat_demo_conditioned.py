"""
HAT-based policy with Wan-derived demo conditioning.

Replaces HAT's language conditioning with z_task from human demo video.
Built on HAT's ACT+DINO infrastructure, NOT on VPP's SVD pipeline.

Architecture:
  Robot cameras → DINOv2 backbone (HAT's existing) → visual features
  Robot qpos → proprioception embedding
  Human demo → Wan features → Video Former → z_task (512D)
  z_task concatenated with qpos → input_proj_robot_state → policy input
  ACT decoder → robot actions (128D human-centric)

This isolates our contribution: the Wan + disentanglement module that enables
video-only cross-embodiment transfer. Everything else is HAT's proven stack.
"""

import torch
import torch.nn as nn
import sys
sys.path.insert(0, '/home/zhiyuan/Codes/human-policy')

from policy_models.module.task_encoder import TaskEncoder, EmbodimentEncoder
from policy_models.module.disentangle_loss import DisentanglementObjective


class DemoConditioningModule(nn.Module):
    """
    Produces z_task from precomputed Wan DiT features.
    Drop-in replacement for HAT's language conditioning.

    HAT language conditioning: 4096*2 = 8192D flattened CLIP text features
    Our demo conditioning:    512D z_task from Wan video features

    Interface: conditioning_dict['demo_embeddings'] → [B, 512]
    Replaces: conditioning_dict['language_embeddings'] → [B, ?, 4096]
    """

    def __init__(
        self,
        wan_feature_dim: int = 1536,
        z_task_dim: int = 512,
        video_former_depth: int = 4,
        video_former_latents: int = 32,
        video_former_heads: int = 8,
        # Embodiment encoder
        emb_clip_dim: int = 512,
        emb_dim: int = 256,
        # Disentanglement
        lambda_dis: float = 1.0,
        lambda_task: float = 0.5,
        lambda_emb: float = 0.5,
        club_lr: float = 1e-4,
    ):
        super().__init__()

        # Task encoder: Wan features → z_task
        self.task_encoder = TaskEncoder(
            wan_feature_dim=wan_feature_dim,
            output_dim=z_task_dim,
            latent_dim=z_task_dim,
            n_latents=video_former_latents,
            depth=video_former_depth,
            n_heads=video_former_heads,
        )

        # Embodiment encoder: CLIP end-effector image → z_emb
        self.emb_encoder = EmbodimentEncoder(
            clip_dim=emb_clip_dim,
            output_dim=emb_dim,
        )

        # Disentanglement objective
        self.disentangle = DisentanglementObjective(
            task_dim=z_task_dim,
            emb_dim=emb_dim,
            lambda_dis=lambda_dis,
            lambda_task=lambda_task,
            lambda_emb=lambda_emb,
            club_lr=club_lr,
        )

        self.z_task_dim = z_task_dim

    def forward(self, wan_features: torch.Tensor) -> torch.Tensor:
        """
        Compute z_task from precomputed Wan DiT features.

        Args:
            wan_features: [B, T, 1536] — precomputed Wan DiT intermediate features

        Returns:
            z_task: [B, 512] — embodiment-agnostic task representation
        """
        return self.task_encoder(wan_features)

    def compute_disentanglement_loss(
        self,
        wan_features: torch.Tensor,
        emb_clip_features: torch.Tensor,
        task_labels: torch.Tensor,
        emb_labels: torch.Tensor,
    ) -> dict:
        """
        Compute disentanglement losses for training.

        Returns dict with 'total', 'club', 'task_contrast', 'emb_contrast'.
        """
        z_task = self.task_encoder(wan_features)
        z_emb = self.emb_encoder(emb_clip_features)

        # Freeze CLUB during main loss to prevent gradient leakage
        self.disentangle.club.requires_grad_(False)
        losses = self.disentangle(z_task, z_emb, task_labels, emb_labels)
        self.disentangle.club.requires_grad_(True)

        return losses

    def update_club_estimator(
        self,
        wan_features: torch.Tensor,
        emb_clip_features: torch.Tensor,
    ) -> float:
        """Update CLUB estimator with dedicated optimizer."""
        z_task = self.task_encoder(wan_features).detach()
        z_emb = self.emb_encoder(emb_clip_features).detach()
        return self.disentangle.update_club(z_task, z_emb)


def modify_hat_for_demo_conditioning(hat_model, z_task_dim: int = 512):
    """
    Modify an existing HAT DETRVAE model to accept z_task instead of language.

    Changes:
    1. Replace input_proj_robot_state: state_dim + 4096*2 → state_dim + z_task_dim
    2. Set use_language_conditioning = True (to use the conditioning code path)

    Args:
        hat_model: Existing DETRVAE instance
        z_task_dim: Dimension of z_task (default 512)

    Returns:
        Modified model (in-place)
    """
    state_dim = hat_model.input_proj_robot_state.in_features
    hidden_dim = hat_model.input_proj_robot_state.out_features

    if hat_model.use_language_conditioning:
        # Replace the language projection with z_task projection
        # Old: state_dim + 4096*2 → hidden_dim
        # New: state_dim + z_task_dim → hidden_dim
        old_state_dim = state_dim - 4096 * 2  # Extract original state_dim
        hat_model.input_proj_robot_state = nn.Linear(
            old_state_dim + z_task_dim, hidden_dim
        )
    else:
        # Add z_task conditioning where there was none
        old_state_dim = state_dim
        hat_model.input_proj_robot_state = nn.Linear(
            old_state_dim + z_task_dim, hidden_dim
        )
        hat_model.use_language_conditioning = True

    print(f"Modified HAT: input_proj_robot_state now takes "
          f"{old_state_dim}(state) + {z_task_dim}(z_task) = "
          f"{old_state_dim + z_task_dim}D input")

    return hat_model, old_state_dim


class HATDemoConditionedPolicy:
    """
    Combines HAT policy with DemoConditioningModule.

    Training loop:
    1. Extract robot visual features via HAT's DINO backbone
    2. Compute z_task from human demo Wan features
    3. Concatenate z_task with qpos for proprioception input
    4. Run HAT's ACT forward pass
    5. Compute action loss + disentanglement loss

    This class is a thin wrapper that handles the z_task ↔ HAT interface.
    """

    def __init__(self, hat_model, demo_module: DemoConditioningModule, state_dim: int):
        self.hat_model = hat_model
        self.demo_module = demo_module
        self.state_dim = state_dim

    def forward_train(self, qpos, image, actions, is_pad,
                      demo_wan_features, emb_clip=None,
                      task_labels=None, emb_labels=None):
        """
        Training forward pass.

        Args:
            qpos: [B, state_dim] — robot proprioception
            image: [B, num_cam, C, H, W] — robot camera images
            actions: [B, seq, action_dim] — ground truth actions
            is_pad: [B, seq] — padding mask
            demo_wan_features: [B, T, 1536] — precomputed Wan features from human demo
            emb_clip: [B, 512] — CLIP features of end-effector (for disentanglement)
            task_labels: [B] — task class labels
            emb_labels: [B] — embodiment labels

        Returns:
            a_hat: predicted actions
            is_pad_hat: predicted padding
            mu, logvar: VAE latent parameters
            dis_losses: disentanglement loss dict (or None)
        """
        # 1. Compute z_task from human demo
        z_task = self.demo_module(demo_wan_features)

        # 2. Create conditioning dict (replaces language_embeddings)
        conditioning_dict = {
            'language_embeddings': z_task.unsqueeze(1),  # [B, 1, 512]
        }
        # Note: HAT flattens this to [B, 512] and concatenates with qpos.
        # Our z_task is already 512D, matching the flattened interface.

        # 3. Run HAT forward
        a_hat, is_pad_hat, [mu, logvar] = self.hat_model(
            qpos, image, None, actions, is_pad, conditioning_dict
        )

        # 4. Disentanglement loss (if labels available)
        dis_losses = None
        if emb_clip is not None and task_labels is not None:
            dis_losses = self.demo_module.compute_disentanglement_loss(
                demo_wan_features, emb_clip, task_labels, emb_labels
            )
            # Update CLUB estimator
            self.demo_module.update_club_estimator(demo_wan_features, emb_clip)

        return a_hat, is_pad_hat, [mu, logvar], dis_losses

    def forward_inference(self, qpos, image, demo_wan_features):
        """Inference: human demo → z_task → robot actions."""
        z_task = self.demo_module(demo_wan_features)
        conditioning_dict = {
            'language_embeddings': z_task.unsqueeze(1),
        }
        a_hat, _, _ = self.hat_model(qpos, image, None, conditioning_dict=conditioning_dict)
        return a_hat
