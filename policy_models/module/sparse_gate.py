"""
Sparse Gated Token Conditioner

The core novel component: selects task-relevant tokens from frozen video
diffusion features via a learned sparse gate.

Architecture:
    Raw Wan tokens [N, 1536]
      → Linear projection (1536 → D_policy)
      → 3D position embeddings (frame, height, width)
      → Sparse Gate MLP (D → 128 → 1, sigmoid)
      → Gated tokens: t_i * g_i
      → ~32-64 effective tokens (rest gated to ~0)

Training signal: Action loss gradient flows through cross-attention K,V scaling.
Sparsity: L1 penalty on mean gate weight encourages selectivity.
"""

import math
import torch
import torch.nn as nn


class SparseGatedTokenConditioner(nn.Module):
    """
    Projects frozen video DiT features and applies learned sparse gating.

    The gate MLP learns which tokens matter for the downstream policy.
    High gate → interaction-relevant tokens (hand-object, placement).
    Low gate → irrelevant tokens (background, embodiment appearance).
    """

    def __init__(
        self,
        input_dim: int = 1536,        # Wan DiT feature dim
        output_dim: int = 384,         # Policy dimension
        max_tokens: int = 512,         # Max spatial-temporal tokens from Wan
        max_frames: int = 16,          # Max temporal frames
        max_height: int = 16,          # Max spatial height patches
        max_width: int = 16,           # Max spatial width patches
        gate_hidden: int = 128,        # Gate MLP hidden dim
        lambda_sparse: float = 0.01,   # L1 sparsity weight
    ):
        super().__init__()

        self.output_dim = output_dim
        self.lambda_sparse = lambda_sparse

        # Feature projection
        self.proj = nn.Linear(input_dim, output_dim)

        # 3D position embeddings (frame, height, width)
        self.pos_frame = nn.Embedding(max_frames, output_dim)
        self.pos_height = nn.Embedding(max_height, output_dim)
        self.pos_width = nn.Embedding(max_width, output_dim)

        # Sparse gate MLP: per-token binary relevance score
        self.gate = nn.Sequential(
            nn.Linear(output_dim, gate_hidden),
            nn.ReLU(),
            nn.Linear(gate_hidden, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self):
        # Initialize gate bias slightly positive so tokens start "on"
        # (avoids dead gates at initialization)
        nn.init.constant_(self.gate[-2].bias, 1.0)

    def forward(self, wan_features: torch.Tensor, frame_ids=None, height_ids=None, width_ids=None):
        """
        Args:
            wan_features: [B, N, input_dim] frozen Wan DiT features
            frame_ids: [B, N] or [N] frame index per token (optional)
            height_ids: [B, N] or [N] height index per token (optional)
            width_ids: [B, N] or [N] width index per token (optional)

        Returns:
            gated_tokens: [B, N, output_dim] — soft-weighted tokens
            gate_weights: [B, N, 1] — gate values for visualization/loss
        """
        B, N, D = wan_features.shape

        # Project to policy dimension
        tokens = self.proj(wan_features)  # [B, N, output_dim]

        # Add 3D position embeddings
        if frame_ids is not None and height_ids is not None and width_ids is not None:
            if frame_ids.dim() == 1:
                frame_ids = frame_ids.unsqueeze(0).expand(B, -1)
                height_ids = height_ids.unsqueeze(0).expand(B, -1)
                width_ids = width_ids.unsqueeze(0).expand(B, -1)
            pos = (self.pos_frame(frame_ids) +
                   self.pos_height(height_ids) +
                   self.pos_width(width_ids))
            tokens = tokens + pos
        else:
            # Auto-generate position IDs with modular indexing (safe for any N)
            token_ids = torch.arange(N, device=wan_features.device)
            max_f = self.pos_frame.num_embeddings
            max_h = self.pos_height.num_embeddings
            max_w = self.pos_width.num_embeddings

            # Assign positions cyclically to handle arbitrary token counts
            spatial_per_frame = max_h * max_w
            frame_ids = (token_ids // spatial_per_frame) % max_f
            spatial_ids = token_ids % spatial_per_frame
            height_ids = (spatial_ids // max_w) % max_h
            width_ids = spatial_ids % max_w

            pos = (self.pos_frame(frame_ids) +
                   self.pos_height(height_ids) +
                   self.pos_width(width_ids))
            tokens = tokens + pos.unsqueeze(0)

        # Compute gate weights
        gate_weights = self.gate(tokens)  # [B, N, 1]

        # Apply soft gating
        gated_tokens = tokens * gate_weights  # [B, N, output_dim]

        return gated_tokens, gate_weights

    def sparsity_loss(self, gate_weights: torch.Tensor) -> torch.Tensor:
        """L1 penalty on mean gate activation. Encourages sparse selection."""
        return self.lambda_sparse * gate_weights.mean()

    def get_selection_stats(self, gate_weights: torch.Tensor, threshold: float = 0.5):
        """Diagnostic: how many tokens are effectively selected."""
        with torch.no_grad():
            n_selected = (gate_weights.squeeze(-1) > threshold).float().sum(dim=-1).mean()
            mean_gate = gate_weights.mean()
            entropy = -(gate_weights * torch.log(gate_weights + 1e-8) +
                       (1 - gate_weights) * torch.log(1 - gate_weights + 1e-8)).mean()
        return {
            'n_selected': n_selected.item(),
            'mean_gate': mean_gate.item(),
            'gate_entropy': entropy.item(),
        }
