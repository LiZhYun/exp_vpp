"""
Task encoder: extracts embodiment-agnostic task representation from video features.

Takes precomputed Wan2.1 DiT intermediate features (frozen, offline-extracted)
and produces a fixed-size z_task vector that captures task intent (what to do)
while being invariant to who is doing it.

Architecture: Perceiver-style cross-attention with CLS token readout.
This mirrors VPP's Video_Former design but outputs a single task vector
instead of per-frame tokens.

Output dimension: 512 (matches VPP's CLIP goal_dim for drop-in replacement).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
from typing import Optional


class PerceiverBlock(nn.Module):
    """Single Perceiver cross-attention + self-attention + FFN block."""

    def __init__(self, dim: int, kv_dim: int, n_heads: int = 8, ff_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.cross_norm_q = nn.LayerNorm(dim)
        self.cross_norm_kv = nn.LayerNorm(kv_dim)
        self.cross_attn = nn.MultiheadAttention(dim, n_heads, kdim=kv_dim, vdim=kv_dim, dropout=dropout, batch_first=True)

        self.self_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)

        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ff_mult, dim),
            nn.Dropout(dropout),
        )

    def forward(self, latents: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        Args:
            latents: [B, N, dim] — learnable query tokens
            context: [B, T, kv_dim] — video features to attend to
        Returns:
            Updated latents [B, N, dim]
        """
        # Cross-attention: latents attend to video features
        q = self.cross_norm_q(latents)
        kv = self.cross_norm_kv(context)
        latents = latents + self.cross_attn(q, kv, kv, need_weights=False)[0]

        # Self-attention among latents
        x = self.self_norm(latents)
        latents = latents + self.self_attn(x, x, x, need_weights=False)[0]

        # Feedforward
        latents = latents + self.ff(self.ff_norm(latents))
        return latents


class TaskEncoder(nn.Module):
    """
    Extracts z_task from precomputed video diffusion features.

    Pipeline:
        Wan DiT features [B, F*H*W, 1536] → Perceiver blocks → CLS readout → z_task [B, 512]

    The CLS token aggregates global task information across all spatial-temporal
    positions. This is more parameter-efficient than attending to the full
    sequence and naturally produces a fixed-size output.

    Supports two input modes:
    1. Video-only: Wan features from human demo video (main method)
    2. Video + structured: optionally concatenate text/trajectory features (oracle ablation)
    """

    def __init__(
        self,
        wan_feature_dim: int = 1536,   # Wan2.1-1.3B hidden dim
        output_dim: int = 512,         # Match VPP goal_dim
        latent_dim: int = 512,         # Internal Perceiver dim
        n_latents: int = 32,           # Number of learnable query tokens
        depth: int = 4,               # Number of Perceiver blocks
        n_heads: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.latent_dim = latent_dim

        # Input projection from Wan feature space
        self.input_proj = nn.Linear(wan_feature_dim, latent_dim)

        # Learnable query tokens + CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, latent_dim) * 0.02)
        self.latent_tokens = nn.Parameter(torch.randn(1, n_latents, latent_dim) * 0.02)

        # Perceiver blocks
        self.blocks = nn.ModuleList([
            PerceiverBlock(latent_dim, latent_dim, n_heads, dropout=dropout)
            for _ in range(depth)
        ])

        # Output projection: CLS token → z_task
        self.out_norm = nn.LayerNorm(latent_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, output_dim),
        )

    def forward(
        self,
        wan_features: torch.Tensor,
        additional_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            wan_features: [B, T, D] — precomputed Wan DiT intermediate features
                          T = F*H*W (flattened spatial-temporal tokens)
                          D = 1536 for Wan2.1-1.3B
            additional_features: Optional [B, T2, D2] — text/trajectory features
                                 for oracle ablation (projected to latent_dim first)

        Returns:
            z_task: [B, output_dim] — embodiment-agnostic task representation
        """
        B = wan_features.shape[0]

        # Project Wan features to latent space
        context = self.input_proj(wan_features)  # [B, T, latent_dim]

        # Optionally concatenate additional features
        if additional_features is not None:
            context = torch.cat([context, additional_features], dim=1)

        # Prepare learnable queries with CLS token
        latents = torch.cat([
            self.cls_token.expand(B, -1, -1),
            self.latent_tokens.expand(B, -1, -1),
        ], dim=1)  # [B, 1+n_latents, latent_dim]

        # Process through Perceiver blocks
        for block in self.blocks:
            latents = block(latents, context)

        # CLS token readout
        cls = latents[:, 0]  # [B, latent_dim]
        z_task = self.out_proj(self.out_norm(cls))  # [B, output_dim]

        return z_task


class EmbodimentEncoder(nn.Module):
    """
    Extracts z_emb from target robot visual description.

    Takes CLIP-encoded image features of the robot's end-effector and produces
    a compact embodiment representation. Uses CLS token readout on CLIP patch
    features for richer representation than just the [CLS] token.

    Output dimension: 256 (smaller than z_task — embodiment is lower-dimensional).
    """

    def __init__(
        self,
        clip_dim: int = 512,       # CLIP ViT-B/32 output dim
        output_dim: int = 256,     # Embodiment embedding dim
        hidden_dim: int = 512,
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(clip_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, clip_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            clip_features: [B, clip_dim] — CLIP image embedding of robot end-effector

        Returns:
            z_emb: [B, output_dim] — embodiment representation
        """
        return self.encoder(clip_features)
