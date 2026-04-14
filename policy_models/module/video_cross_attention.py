"""
Video Token Cross-Attention Module

Injects gated video tokens into the policy via cross-attention.
Added as a layer between observation encoding and the GCDenoiser encoder.

Instead of a single 512D goal embedding, the policy cross-attends to
N gated video tokens at every step. This preserves spatial-temporal detail
that a single vector cannot encode.
"""

import torch
import torch.nn as nn


class VideoCrossAttentionLayer(nn.Module):
    """
    Single cross-attention layer: obs tokens attend to video tokens.
    """

    def __init__(self, dim: int = 384, n_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=n_heads, batch_first=True, dropout=dropout
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, obs_tokens: torch.Tensor, video_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs_tokens: [B, M, D] — robot observation tokens (queries)
            video_tokens: [B, N, D] — gated video demo tokens (keys/values)
        Returns:
            enriched_obs: [B, M, D] — obs tokens enriched with video task info
        """
        # Cross-attention: obs attends to video
        residual = obs_tokens
        obs_normed = self.norm1(obs_tokens)
        attended, _ = self.cross_attn(obs_normed, video_tokens, video_tokens)
        obs_tokens = residual + attended

        # FFN
        residual = obs_tokens
        obs_tokens = residual + self.ffn(self.norm2(obs_tokens))

        return obs_tokens


class VideoConditioningStack(nn.Module):
    """
    Stack of cross-attention layers for video token conditioning.

    Obs tokens are progressively enriched with video task information
    through multiple cross-attention layers before being fed to the
    action diffusion head.
    """

    def __init__(self, dim: int = 384, n_layers: int = 4, n_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            VideoCrossAttentionLayer(dim, n_heads, dropout)
            for _ in range(n_layers)
        ])

    def forward(self, obs_tokens: torch.Tensor, video_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs_tokens: [B, M, D] — raw observation tokens
            video_tokens: [B, N, D] — gated video tokens (frozen per episode)
        Returns:
            enriched_obs: [B, M, D] — obs enriched with video task grounding
        """
        for layer in self.layers:
            obs_tokens = layer(obs_tokens, video_tokens)
        return obs_tokens
