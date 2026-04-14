"""
Identifiable Task Representation Encoder (Phase A implementation).

Design goals (from PAPER_PLAN.md Phase A):
1. Take frozen Wan features [N_tokens, 1536] per demo.
2. Aggregate to a compact task latent ẑ_task [d_task = 64].
3. Trained with task-label supervision (semi-supervised iVAE-inspired; task labels
   are available in LIBERO/CALVIN/EgoDex annotations).
4. Regularized by SIGReg-style anti-collapse (LeWM 2026) to avoid Gamella 2025 failure mode.
5. Drop-in replacement for SparseGatedTokenConditioner's aggregated output.

The key empirical claim: linear probe on ẑ_task recovers T with high accuracy AND
ẑ_task generalizes across environments/scenes (embodiment-invariant).

References:
- LeWM 2026 (Maes et al.): SIGReg anti-collapse
- Khemakhem 2020 (iVAE): auxiliary variables enable identifiability (semi-supervised flavor)
- Yao 2024 ICLR: multi-view CRL with content-style split
- CURRENT_THESIS.md + PAPER_PLAN.md for project context
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class IdentifiableTaskEncoder(nn.Module):
    """
    Encoder producing a task-identifiable representation from Wan token features.

    Architecture:
        Wan tokens [B, N, 1536]
          → Linear projection [B, N, hidden_dim]
          → Positional encoding (learnable or sinusoidal)
          → Transformer attention layers (aggregation)
          → Pool (mean or attention-pool) to [B, hidden_dim]
          → Projection head [B, d_task]
          → Optional: L2-normalize + variance-normalize (SIGReg-style)

    Two output heads used during training:
        - task_head: cross-entropy against task label T (semi-supervised auxiliary)
        - env_adv_head (optional): gradient-reversed env classifier (DANN-style invariance)

    At inference: only the ẑ_task output is used.
    """

    def __init__(
        self,
        input_dim: int = 1536,           # Wan DiT feature dim
        hidden_dim: int = 256,           # internal transformer width
        n_layers: int = 3,               # transformer aggregation depth
        n_heads: int = 4,                # attention heads
        d_task: int = 64,                # output task latent dim
        n_tasks: int = 10,               # K task classes
        n_envs: int = 1,                 # M environments (optional adversarial head)
        use_env_adv: bool = False,       # DANN-style env-invariance
        use_sigreg: bool = True,         # SIGReg anti-collapse
        dropout: float = 0.1,
        max_tokens: int = 1024,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.d_task = d_task
        self.n_tasks = n_tasks
        self.n_envs = n_envs
        self.use_env_adv = use_env_adv
        self.use_sigreg = use_sigreg

        # 1. Project Wan features to hidden dim
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # 2. Learnable positional encoding + CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.pos_emb = nn.Parameter(torch.zeros(1, max_tokens + 1, hidden_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        # 3. Transformer aggregation (encoder-only, bidirectional)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # pre-norm for stability
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(hidden_dim)

        # 4. Task latent projection (from CLS output)
        self.task_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_task),
        )

        # 5. Auxiliary task classifier head (for semi-supervised training)
        self.task_head = nn.Linear(d_task, n_tasks)

        # 6. Optional: adversarial env head (DANN-style)
        if use_env_adv:
            self.env_adv_head = nn.Sequential(
                nn.Linear(d_task, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_envs),
            )

    def encode_tokens(self, wan_tokens: torch.Tensor) -> torch.Tensor:
        """
        Encode [B, N, input_dim] Wan tokens to [B, hidden_dim] CLS representation.
        """
        B, N, _ = wan_tokens.shape
        x = self.input_proj(wan_tokens)                    # [B, N, H]

        # Prepend CLS
        cls = self.cls_token.expand(B, -1, -1)             # [B, 1, H]
        x = torch.cat([cls, x], dim=1)                      # [B, N+1, H]

        # Positional encoding
        x = x + self.pos_emb[:, : N + 1]

        # Transformer
        x = self.transformer(x)                             # [B, N+1, H]
        x = self.norm(x)

        # Return CLS output
        cls_out = x[:, 0]                                   # [B, H]
        return cls_out

    def forward(
        self,
        wan_tokens: torch.Tensor,                 # [B, N, 1536]
        return_task_logits: bool = False,
        return_env_logits: bool = False,
        lambda_env_rev: float = 1.0,
    ):
        """
        Returns dict with:
            z_task: [B, d_task]
            task_logits: [B, n_tasks] (if return_task_logits)
            env_logits:  [B, n_envs]  (if return_env_logits and use_env_adv)
            sigreg: scalar SIGReg loss term (if use_sigreg)
        """
        cls = self.encode_tokens(wan_tokens)       # [B, H]
        z_task = self.task_proj(cls)               # [B, d_task]

        out = {"z_task": z_task}

        if return_task_logits:
            out["task_logits"] = self.task_head(z_task)

        if return_env_logits and self.use_env_adv:
            # Gradient-reversed for adversarial training
            z_rev = GradReverse.apply(z_task, lambda_env_rev)
            out["env_logits"] = self.env_adv_head(z_rev)

        if self.use_sigreg:
            out["sigreg"] = sigreg_loss(z_task)

        return out


class GradReverse(torch.autograd.Function):
    """Gradient reversal layer (DANN-style)."""
    @staticmethod
    def forward(ctx, x, lambda_: float):
        ctx.lambda_ = float(lambda_)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


def sigreg_loss(z: torch.Tensor, n_projections: int = 32) -> torch.Tensor:
    """
    Simplified SIGReg (Sketched-Isotropic-Gaussian Regularizer) from LeWM 2026.

    Project batch onto random unit vectors, measure deviation from N(0, I) on
    each 1D projection. Cramér–Wold theorem: matching all 1D marginals to Gaussian
    is equivalent to matching joint to isotropic Gaussian.

    For computational simplicity here, we use:
        loss = |mean|² + (var - 1)² per projection

    This is a quadratic moment-matching surrogate for the Epps-Pulley test.
    Good enough for anti-collapse; full LeWM uses explicit statistical test.

    Args:
        z: [B, D] batch of embeddings
    Returns:
        scalar loss
    """
    B, D = z.shape
    # Random projections
    u = torch.randn(D, n_projections, device=z.device, dtype=z.dtype)
    u = F.normalize(u, dim=0)
    proj = z @ u                                    # [B, n_projections]

    mean = proj.mean(dim=0)                         # [n_projections]
    var = proj.var(dim=0, unbiased=False)          # [n_projections]

    loss = (mean ** 2).mean() + ((var - 1) ** 2).mean()
    return loss


class TaskRepLoss(nn.Module):
    """
    Combined training loss for IdentifiableTaskEncoder.

    L = L_task_CE + λ_env · L_env_CE (adversarial, via GRL inside the encoder)
        + λ_sigreg · L_sigreg
    """
    def __init__(
        self,
        lambda_env: float = 0.1,
        lambda_sigreg: float = 0.01,
    ):
        super().__init__()
        self.lambda_env = lambda_env
        self.lambda_sigreg = lambda_sigreg

    def forward(
        self,
        outputs: dict,
        task_labels: torch.Tensor,
        env_labels: torch.Tensor | None = None,
    ):
        loss_task = F.cross_entropy(outputs["task_logits"], task_labels)
        total = loss_task
        log = {"loss_task": loss_task.item()}

        if "env_logits" in outputs and env_labels is not None:
            loss_env = F.cross_entropy(outputs["env_logits"], env_labels)
            total = total + self.lambda_env * loss_env
            log["loss_env"] = loss_env.item()

        if "sigreg" in outputs:
            loss_sigreg = outputs["sigreg"]
            total = total + self.lambda_sigreg * loss_sigreg
            log["loss_sigreg"] = float(loss_sigreg.item())

        log["loss_total"] = float(total.item())
        return total, log


if __name__ == "__main__":
    # Quick self-test
    torch.manual_seed(0)
    model = IdentifiableTaskEncoder(
        input_dim=1536,
        hidden_dim=128,
        n_layers=2,
        n_heads=4,
        d_task=32,
        n_tasks=10,
        n_envs=4,
        use_env_adv=True,
        use_sigreg=True,
    )
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    x = torch.randn(4, 512, 1536)  # 4 demos, 512 tokens, 1536 dim (LIBERO Wan)
    out = model(x, return_task_logits=True, return_env_logits=True)
    for k, v in out.items():
        if torch.is_tensor(v):
            print(f"  {k}: {tuple(v.shape)} (mean={v.mean().item():.3f}, std={v.std().item():.3f})")
        else:
            print(f"  {k}: {v}")

    loss_fn = TaskRepLoss(lambda_env=0.1, lambda_sigreg=0.01)
    task_labels = torch.randint(0, 10, (4,))
    env_labels = torch.randint(0, 4, (4,))
    loss, log = loss_fn(out, task_labels, env_labels)
    print(f"\nLoss: {loss.item():.4f}, log: {log}")
