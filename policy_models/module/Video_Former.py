# Video Former: Processing SVD Features for Robot Action Prediction
#
# This file implements the Video Former module that bridges pre-trained Stable Video Diffusion (SVD)
# features and robot action prediction. It's a crucial component in the VPP (Video Prediction Policy)
# pipeline that transforms raw SVD features into representations suitable for action prediction.
#
# === KEY CONCEPTS ===
#
# 1. PERCEIVER ARCHITECTURE:
#    - Uses Perceiver-style cross-attention to compress high-dimensional SVD features
#    - Learnable query tokens (latents) attend to input visual features
#    - Reduces computational complexity from O(n²) to O(nk) where k << n
#
# 2. TWO VARIANTS:
#    - Video_Former_2D: Processes each frame independently
#    - Video_Former_3D: Adds temporal attention between frames
#
# 3. MULTI-CAMERA FUSION:
#    - Handles concatenated features from multiple camera views
#    - Static camera + gripper camera(s) → unified representation
#
# 4. TEMPORAL MODELING:
#    - Position embeddings for temporal understanding
#    - Optional temporal attention for motion dynamics
#
# === PIPELINE ===
# SVD Features [B,T,N,D] → Goal Embedding → Pos Embedding → Cross-Attention → Temporal Attention → Output [B,K,D]
# Where: B=batch, T=frames, N=tokens, D=features, K=num_latents

# This code is referenced from https://github.com/dhansmair/flamingo-mini

import torch
from einops import rearrange, repeat
from einops_exts import rearrange_many
from torch import einsum, nn
import torch.nn.functional as F

from policy_models.module.transformers.utils import feed_forward_layer

class Attention(nn.Module):
    """
    Multi-head attention with optional cross-attention and attention masking.
    
    This is a general-purpose attention layer that can operate in two modes:
    1. Self-attention: queries, keys, values all come from the same input
    2. Cross-attention: queries from one input, keys/values from another
    
    Used in Video_Former_3D for temporal attention between frame representations.
    """
    def __init__(
            self,
            dim: int,                          # Feature dimension
            num_heads: int = 8,                # Number of attention heads
            use_cross_attn=False,              # Enable cross-attention mode
            y_dim=512,                         # Dimension of cross-attention input
            qkv_bias: bool = False,            # Add bias to QKV projections
            qk_norm: bool = False,             # Normalize queries and keys
            attn_drop: float = 0.,             # Attention dropout rate
            proj_drop: float = 0.,             # Output projection dropout
            norm_layer: nn.Module = nn.LayerNorm,  # Normalization layer
            attn_mask = None,                  # Attention mask (e.g., causal mask)
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5     # Scaling factor for attention scores
        self.fused_attn = True                 # Use optimized attention implementation

        # Standard self-attention projections
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.attn_mask = attn_mask
        
        # Cross-attention extensions
        self.use_cross_attn=use_cross_attn
        if self.use_cross_attn:
            # Separate projections for cross-attention keys and values
            self.y_kv = nn.Linear(y_dim, dim * 2, bias=qkv_bias)
            self.y_k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
            # Gating mechanism to control cross-attention influence
            self.gate = nn.Parameter(torch.zeros([self.num_heads]))

    def forward(self, x: torch.Tensor, y=None) -> torch.Tensor:
        """
        Forward pass with optional cross-attention.
        
        Args:
            x: Primary input [batch, seq_len, dim]
            y: Optional cross-attention input [batch, seq_len_y, y_dim]
            
        Returns:
            Attention output [batch, seq_len, dim]
        """
        B, N, C = x.shape
        
        # Standard self-attention: Q, K, V from same input
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        # Compute self-attention using optimized PyTorch function
        if self.fused_attn:
            if self.attn_mask is not None:
                self.attn_mask = self.attn_mask.to(x.device)
            x = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.attn_drop.p if self.training else 0.,
                attn_mask=self.attn_mask
            )
        else:
            # Manual attention computation (fallback)
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        # Optional cross-attention: Q from x, K,V from y
        if self.use_cross_attn:
            N_y = y.shape[1]
            # Project y to get cross-attention keys and values
            y_kv = self.y_kv(y).reshape(B, N_y, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            y_k, y_v = y_kv.unbind(0)
            y_k = self.y_k_norm(y_k)
            
            # Cross-attention: queries from x attend to keys/values from y
            y_out = F.scaled_dot_product_attention(
                q, y_k, y_v,
                dropout_p=self.attn_drop.p if self.training else 0.,
            )
            # Apply gating to control cross-attention influence
            y_out = y_out*self.gate.tanh().view(1, -1, 1, 1)
            x = x + y_out

        # Reshape and project output
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class PerceiverAttentionLayer(nn.Module):
    """
    Perceiver-style cross-attention layer for compressing visual features.
    
    This is the core component that transforms high-dimensional SVD features into 
    a compact representation. Uses learnable query tokens (latents) that attend
    to the input visual features, dramatically reducing computational complexity.
    
    Key innovation: Instead of all-to-all attention O(n²), we use cross-attention O(nk)
    where k (num_latents) << n (num_visual_tokens).
    """

    def __init__(self, dim: int, dim_head: int = 64, heads: int = 8):
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        self.dim_head = dim_head
        inner_dim = dim_head * heads

        # Normalization layers for input features and learnable queries
        self.norm_media = nn.LayerNorm(dim)
        self.norm_latents = nn.LayerNorm(dim)

        # Linear projections for attention computation
        self.to_q = nn.Linear(dim, inner_dim, bias=False)  # Queries from latents
        self.to_k = nn.Linear(dim, inner_dim, bias=False)  # Keys from features+latents
        self.to_v = nn.Linear(dim, inner_dim, bias=False)  # Values from features+latents
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, features, latents):
        """
        Cross-attention between learnable latents and input visual features.

        Args:
            features: SVD visual features [batch_size, n_features, dim]
            latents: Learnable query tokens [batch_size, n_latents, dim]

        Returns:
            Updated latent representations [batch_size, n_latents, dim]
        """
        assert features.ndim == 3
        assert latents.ndim == 3
        assert features.shape[0] == latents.shape[0]  # Same batch size
        assert features.shape[2] == latents.shape[2]  # Same feature dimension

        n_heads = self.heads
        n_batch, n_features, dim = features.shape
        n_queries = latents.shape[1]

        # Layer normalization for stability
        x = self.norm_media(features)      # Normalize input features
        latents = self.norm_latents(latents)  # Normalize learnable queries

        # Compute queries from latents (what information do we want to extract?)
        q = self.to_q(latents)
        q = rearrange(q, 'b q (h d) -> b h q d', h=n_heads)
        assert q.shape == torch.Size([n_batch, n_heads, n_queries, self.dim_head])

        # Keys and values come from both features and latents (self + cross attention)
        # This allows latents to also attend to each other
        kv_input = torch.cat((x, latents), dim=-2)  # Concatenate along sequence dimension
        n_features_latents = n_features + n_queries
        k = self.to_k(kv_input)
        v = self.to_v(kv_input)

        k, v = rearrange_many((k, v), 'b f (h d) -> b h f d', h=n_heads)
        assert v.shape == torch.Size([n_batch, n_heads, n_features_latents, self.dim_head])

        # Scale queries for stable training
        q = q * self.scale

        # Compute attention scores: how much should each query attend to each key?
        sim = einsum('b h q d, b h f d -> b h q f', q, k)
        sim = sim - sim.amax(dim=-1, keepdim=True).detach()  # Numerical stability
        alphas = sim.softmax(dim=-1)  # Attention weights

        # Apply attention to values: weighted combination of all features
        out = einsum('b h q f, b h f v -> b h q v', alphas, v)
        out = rearrange(out, 'b h q v -> b q (h v)')

        return self.to_out(out)

class TempAttentionLayer(nn.Module):
    """
    Temporal attention layer for modeling dynamics between frames.
    
    This layer enables the model to understand temporal relationships and motion
    dynamics by allowing features from different time steps to interact.
    Used in Video_Former_3D for temporal modeling.
    """

    def __init__(self, dim: int, dim_head: int = 64, heads: int = 8):
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        self.dim_head = dim_head
        inner_dim = dim_head * heads

        # Only need one normalization since it's self-attention
        self.norm_media = nn.LayerNorm(dim)

        # Attention projections
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, features):
        """
        Temporal self-attention between frame features.

        Args:
            features: Temporal features [batch_size, n_timesteps, dim]

        Returns:
            Temporally-aware features [batch_size, n_timesteps, dim]
        """
        assert features.ndim == 3

        n_heads = self.heads
        n_batch, n_features, dim = features.shape
        n_queries = features.shape[1]

        # Layer normalization
        x = self.norm_media(features)

        # Self-attention: Q, K, V all from the same temporal features
        q = self.to_q(x)
        q = rearrange(q, 'b q (h d) -> b h q d', h=n_heads)
        assert q.shape == torch.Size([n_batch, n_heads, n_queries, self.dim_head])

        # Keys and values from same input (self-attention)
        n_features_latents = n_features
        k = self.to_k(x)
        v = self.to_v(x)

        k, v = rearrange_many((k, v), 'b f (h d) -> b h f d', h=n_heads)
        assert v.shape == torch.Size([n_batch, n_heads, n_features_latents, self.dim_head])

        q = q * self.scale

        # Attention computation
        sim = einsum('b h q d, b h f d -> b h q f', q, k)
        sim = sim - sim.amax(dim=-1, keepdim=True).detach()
        alphas = sim.softmax(dim=-1)

        out = einsum('b h q f, b h f v -> b h q v', alphas, v)
        out = rearrange(out, 'b h q v -> b q (h v)')

        return self.to_out(out)


class Video_Former_3D(nn.Module):
    """
    3D Video Former with temporal attention for processing SVD features.
    
    This variant includes temporal modeling to capture motion dynamics across frames.
    Architecture: Feature Embedding → Positional Encoding → [Cross-Attention + Temporal Attention + FFN] × depth
    
    Key features:
    - Processes multi-frame SVD features with temporal understanding
    - Learnable latent queries compress high-dimensional features  
    - Optional temporal attention between frames
    - Position embeddings for temporal awareness
    """

    def __init__(
            self,
            dim: int,                          # Output feature dimension (e.g., 384)
            depth: int,                        # Number of transformer layers (e.g., 3)
            condition_dim: int = 1280,         # Input SVD feature dimension
            dim_head: int = 64,                # Attention head dimension  
            heads: int = 8,                    # Number of attention heads
            num_latents: int = 64,             # Number of learnable query tokens
            num_frame: int = 16,               # Maximum number of frames
            num_time_embeds: int = 4,          # Number of temporal position embeddings
            ff_mult: int = 4,                  # Feed-forward expansion factor
            activation: str = 'gelu',          # Activation function
            trainable: bool = True,            # Whether parameters are trainable
            use_temporal: bool = False,        # Enable temporal attention
    ):
        super().__init__()

        self.dim = dim
        self.num_queries = num_latents
        self.num_frame = num_frame
        self.condition_dim = condition_dim
        self.use_temporal = use_temporal

        # Project SVD features to target dimension
        # This transforms raw SVD features (e.g., 1280D) to model dimension (e.g., 384D)
        self.goal_emb = nn.Sequential(
            nn.Linear(condition_dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim)
        )
        
        # Learnable query tokens that compress visual information
        # Shape: [num_frames, queries_per_frame, dim]
        frame_seq_len = num_latents // num_frame
        self.latents = nn.Parameter(torch.randn(self.num_frame, frame_seq_len, dim))
        
        # Temporal position embeddings to encode frame order
        self.time_pos_emb = nn.Parameter(torch.randn(num_time_embeds, 1, dim))
        
        # Attention mask for temporal modeling (currently allows full attention)
        attn_mask = torch.ones((num_frame, num_frame))
        #attn_mask = torch.tril(attn_mask).bool()  # Uncomment for causal attention

        # Build transformer layers
        self.layers = nn.ModuleList([])

        if self.use_temporal:
            # 3D variant: Cross-attention + Temporal attention + Feed-forward
            for _ in range(depth):
                self.layers.append(
                    nn.ModuleList(
                        [
                            PerceiverAttentionLayer(dim=dim, dim_head=dim_head, heads=heads),  # Feature compression
                            Attention(dim, num_heads=heads, qkv_bias=True, use_cross_attn=False,  # Temporal modeling
                                      y_dim=512, attn_mask=attn_mask),
                            feed_forward_layer(dim=dim, mult=ff_mult, activation=activation),  # Non-linear processing
                        ]
                    )
                )
        else:
            # 2D variant embedded in 3D: Only cross-attention + Feed-forward
            for _ in range(depth):
                self.layers.append(
                    nn.ModuleList(
                        [
                            PerceiverAttentionLayer(dim=dim, dim_head=dim_head, heads=heads),
                            feed_forward_layer(dim=dim, mult=ff_mult, activation=activation),
                        ]
                    )
                )

        # Final layer normalization
        self.norm = nn.LayerNorm(dim)

        self._update_trainable_state(trainable)

    def _update_trainable_state(self, trainable: bool = True):
        """Enable/disable gradient computation for all parameters."""
        for param in self.parameters():
            param.requires_grad = trainable

    def forward(self, x_f: torch.Tensor, mask: torch.BoolTensor = None, extra : torch.Tensor = None):
        """
        Process multi-frame SVD features into compact action-relevant representations.

        Args:
            x_f: SVD features [batch_size, n_frames, n_tokens, condition_dim]
            mask: Frame validity mask [batch_size, n_frames] 
            extra: Additional features to concatenate [batch_size, n_queries, dim]

        Returns:
            Processed features [batch_size, num_latents, dim]
        """
        assert x_f.ndim == 4

        batch_size, max_length, _, dim = x_f.shape

        # 1. Add temporal position embeddings
        # These help the model understand frame order and temporal relationships
        time_pos_emb = (
            self.time_pos_emb[:max_length].unsqueeze(0).expand(batch_size, -1, -1, -1)
        )  # [batch_size, max_length, 1, dim]
        
        # Mask out position embeddings for invalid frames
        if mask is not None:
            time_pos_emb = time_pos_emb * mask.unsqueeze(-1).unsqueeze(-1)

        # 2. Project SVD features to model dimension and add position embeddings
        x_f = self.goal_emb(x_f)  # Transform to target dimension
        
        # Optionally concatenate additional features (e.g., proprioceptive state)
        if extra is not None:
            extra = repeat(extra, 'b q d -> b T q d', T=max_length)
            x_f = torch.cat([x_f, extra],dim = 2)
        
        x_f = x_f + time_pos_emb  # Add temporal information

        # 3. Prepare for attention computation
        # Flatten frames for efficient batch processing
        x_f = rearrange(x_f, 'b T n d -> (b T) n d')

        # Replicate learnable latents for each batch element
        x = repeat(self.latents, 'T q d -> b T q d', b=batch_size)
        x = rearrange(x, 'b T q d -> (b T) q d')

        # 4. Apply transformer layers
        if self.use_temporal:
            # 3D processing with temporal attention
            for attn, Temp_attn, ffw in self.layers:
                # Cross-attention: latents attend to visual features
                x = x + attn(x_f, x)
                
                # Temporal attention: allow information flow between frames
                x = rearrange(x, '(b T) q d -> (b q) T d', b = batch_size)
                x = x + Temp_attn(x)
                x = rearrange(x, '(b q) T d -> (b T) q d', b = batch_size)
                
                # Feed-forward processing
                x = x + ffw(x)
        else:
            # 2D processing without temporal modeling
            for attn, ffw in self.layers:
                x = x + attn(x_f, x)
                x = x + ffw(x)

        # 5. Reshape to final output format
        x = x.reshape(batch_size, -1 ,x.shape[1],x.shape[2])
        x = rearrange(x, 'b T q d -> b (T q) d')
        assert x.shape == torch.Size([batch_size, self.num_queries, self.dim])
        
        # Final normalization
        norm = self.norm(x)

        return norm

class Video_Former_2D(nn.Module):
    """
    2D Video Former for frame-independent processing of SVD features.
    
    This variant processes each frame independently without temporal modeling.
    Simpler and faster than 3D variant, suitable when temporal dynamics are less critical.
    
    Architecture: Feature Embedding → Positional Encoding → [Cross-Attention + FFN] × depth
    """

    def __init__(
            self,
            dim: int,                          # Output feature dimension
            depth: int,                        # Number of transformer layers
            condition_dim: int = 1280,         # Input SVD feature dimension
            dim_head: int = 64,                # Attention head dimension
            heads: int = 8,                    # Number of attention heads
            num_latents: int = 64,             # Number of learnable query tokens
            num_frame: int = 16,               # Maximum number of frames
            num_time_embeds: int = 4,          # Number of temporal embeddings
            ff_mult: int = 4,                  # Feed-forward expansion factor
            activation: str = 'gelu',          # Activation function
            trainable: bool = True,            # Whether parameters are trainable
    ):
        super().__init__()

        self.dim = dim
        self.num_queries = num_latents
        self.num_frame = num_frame
        self.condition_dim = condition_dim

        # Feature projection from SVD dimension to model dimension
        self.goal_emb = nn.Sequential(
            nn.Linear(condition_dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim)
        )
        
        # Learnable query tokens for feature compression
        seq_len = num_latents // num_frame
        self.latents = nn.Parameter(torch.randn(num_frame, seq_len, dim))
        
        # Temporal position embeddings (even though processing is 2D)
        self.time_pos_emb = nn.Parameter(torch.randn(num_time_embeds, 1, dim))

        # Transformer layers: only cross-attention + feed-forward (no temporal attention)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        PerceiverAttentionLayer(dim=dim, dim_head=dim_head, heads=heads),
                        feed_forward_layer(dim=dim, mult=ff_mult, activation=activation),
                    ]
                )
            )

        # Final layer normalization
        self.norm = nn.LayerNorm(dim)

        self._update_trainable_state(trainable)

    def _update_trainable_state(self, trainable: bool = True):
        """Enable/disable gradient computation for all parameters."""
        for param in self.parameters():
            param.requires_grad = trainable

    def forward(self, x_f: torch.Tensor, mask: torch.BoolTensor = None):
        """
        Process multi-frame SVD features frame-by-frame.

        Args:
            x_f: SVD features [batch_size, n_frames, n_tokens, condition_dim]
            mask: Frame validity mask [batch_size, n_frames]

        Returns:
            Processed features [batch_size, num_latents, dim]
        """
        assert x_f.ndim == 4

        batch_size, max_length, _, dim = x_f.shape
        assert dim == self.condition_dim

        # 1. Add temporal position embeddings
        time_pos_emb = (
            self.time_pos_emb[:max_length].unsqueeze(0).expand(batch_size, -1, -1, -1)
        )  # [batch_size, max_length, 1, dim]
        
        # Apply frame mask if provided
        if mask is not None:
            time_pos_emb = time_pos_emb * mask.unsqueeze(-1).unsqueeze(-1)

        # 2. Project and add position embeddings
        x_f = self.goal_emb(x_f)
        x_f = x_f + time_pos_emb

        # 3. Flatten frames for batch processing
        x_f = rearrange(x_f, 'b T n d -> (b T) n d')

        # Prepare learnable latents
        x = repeat(self.latents, 'T q d -> b T q d', b=batch_size)
        x = rearrange(x, 'b T q d -> (b T) q d')

        # 4. Apply transformer layers (2D processing)
        for attn, ffw in self.layers:
            x = x + attn(x_f, x)  # Cross-attention: latents attend to features
            x = x + ffw(x)        # Feed-forward processing

        # 5. Reshape to final output
        x = x.reshape(batch_size, -1 ,x.shape[1],x.shape[2])
        x = rearrange(x, 'b T q d -> b (T q) d')
        assert x.shape == torch.Size([batch_size, self.num_queries, self.dim])
        
        # Final normalization
        norm = self.norm(x)

        return norm
