"""
Clean reimplementation of CLUB + InfoNCE disentanglement losses.

Addresses reviewer concerns:
- No globals() for feature passing
- Explicit CLUB optimizer management (separate from main optimizer)
- Proper gradient flow with documented forward/backward
- Unit-testable: each loss can be evaluated independently

Reference: Cheng et al., "CLUB: A Contrastive Log-ratio Upper Bound of
Mutual Information", ICML 2020.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CLUBEstimator(nn.Module):
    """
    Variational approximation q_phi(z_emb | z_task) for CLUB MI upper bound.

    Parameterizes the conditional distribution as a diagonal Gaussian:
        q_phi(z_emb | z_task) = N(mu(z_task), exp(logvar(z_task)))

    The CLUB loss computes:
        I_CLUB(z_task; z_emb) = E_p[log q(z_emb|z_task)] - E_{p(z_task)p(z_emb)}[log q(z_emb|z_task)]

    This provides an upper bound on I(z_task; z_emb), which we minimize to
    encourage independence between task and embodiment representations.
    """

    def __init__(self, task_dim: int, emb_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.mu_net = nn.Sequential(
            nn.Linear(task_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, emb_dim),
        )
        self.logvar_net = nn.Sequential(
            nn.Linear(task_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, emb_dim),
            nn.Tanh(),  # Bound log-variance for stability
        )

    def forward(self, z_task: torch.Tensor, z_emb: torch.Tensor) -> torch.Tensor:
        """
        Compute CLUB MI upper bound.

        Args:
            z_task: [B, task_dim] — detached task features
            z_emb:  [B, emb_dim] — detached embodiment features

        Returns:
            Scalar CLUB loss (upper bound on MI). Minimizing this pushes
            z_task and z_emb toward independence.
        """
        mu = self.mu_net(z_task)          # [B, emb_dim]
        logvar = self.logvar_net(z_task)  # [B, emb_dim]

        # Positive: log q(z_emb_i | z_task_i) for matched pairs
        positive = -0.5 * ((z_emb - mu) ** 2 / logvar.exp() + logvar)
        positive = positive.sum(dim=-1).mean()  # scalar

        # Negative: log q(z_emb_j | z_task_i) for all i,j (unmatched)
        # Expand for pairwise computation
        z_emb_expand = z_emb.unsqueeze(0)    # [1, B, emb_dim]
        mu_expand = mu.unsqueeze(1)           # [B, 1, emb_dim]
        logvar_expand = logvar.unsqueeze(1)   # [B, 1, emb_dim]

        negative = -0.5 * ((z_emb_expand - mu_expand) ** 2 / logvar_expand.exp() + logvar_expand)
        negative = negative.sum(dim=-1).mean()  # scalar

        # CLUB = E_positive - E_negative
        club_loss = positive - negative
        return club_loss

    def learning_loss(self, z_task: torch.Tensor, z_emb: torch.Tensor) -> torch.Tensor:
        """
        Train the variational approximation q_phi to maximize log-likelihood.
        This must be called periodically to keep the CLUB bound tight.

        Args:
            z_task: [B, task_dim] — detached
            z_emb:  [B, emb_dim] — detached

        Returns:
            Negative log-likelihood (minimize to train the estimator).
        """
        mu = self.mu_net(z_task.detach())
        logvar = self.logvar_net(z_task.detach())

        nll = 0.5 * ((z_emb.detach() - mu) ** 2 / logvar.exp() + logvar)
        return nll.sum(dim=-1).mean()


class InfoNCELoss(nn.Module):
    """
    Supervised contrastive loss (InfoNCE) for intra-space consistency.

    Given anchors with class labels, pulls same-class embeddings together
    and pushes different-class embeddings apart.

    Used for both:
    - L_task_contrast: same task → similar z_task
    - L_emb_contrast:  same embodiment → similar z_emb
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: [B, D] — L2-normalized feature vectors
            labels: [B] — integer class labels (task IDs or embodiment IDs)

        Returns:
            Scalar InfoNCE loss.
        """
        embeddings = F.normalize(embeddings, dim=-1)
        B = embeddings.shape[0]

        if B < 2:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

        # Similarity matrix
        sim = torch.mm(embeddings, embeddings.t()) / self.temperature  # [B, B]

        # Mask: same label = positive, different label = negative
        label_matrix = labels.unsqueeze(0) == labels.unsqueeze(1)  # [B, B]
        # Remove self-comparisons from positive set
        self_mask = ~torch.eye(B, dtype=torch.bool, device=embeddings.device)
        positive_mask = label_matrix & self_mask

        # Check if any sample has at least one positive pair
        has_positive = positive_mask.any(dim=1)
        if not has_positive.any():
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

        # For numerical stability
        sim_max, _ = sim.max(dim=1, keepdim=True)
        sim = sim - sim_max.detach()

        # Denominator: sum over all non-self entries
        exp_sim = torch.exp(sim) * self_mask.float()
        log_denom = torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)

        # Numerator: mean log-prob over positive pairs
        log_prob = sim - log_denom  # [B, B]

        # Average over positive pairs for each anchor that has positives
        positive_count = positive_mask.float().sum(dim=1).clamp(min=1)
        loss = -(log_prob * positive_mask.float()).sum(dim=1) / positive_count

        # Only average over samples that have positive pairs
        loss = loss[has_positive].mean()
        return loss


class DisentanglementObjective(nn.Module):
    """
    Combined disentanglement objective:
        L = lambda_dis * L_CLUB + lambda_task * L_task_contrast + lambda_emb * L_emb_contrast

    Manages the CLUB estimator's separate optimization schedule:
    - Every `club_update_freq` steps, run `club_train_steps` of CLUB estimator training
    - Then compute the CLUB loss for the main training step

    Usage:
        objective = DisentanglementObjective(task_dim=512, emb_dim=256)

        # In training loop:
        z_task, z_emb = encoders(batch)
        club_train_loss = objective.update_club(z_task, z_emb)  # Train estimator
        dis_loss = objective(z_task, z_emb, task_labels, emb_labels)  # Main loss
    """

    def __init__(
        self,
        task_dim: int = 512,
        emb_dim: int = 256,
        club_hidden_dim: int = 256,
        lambda_dis: float = 1.0,
        lambda_task: float = 0.5,
        lambda_emb: float = 0.5,
        temperature: float = 0.1,
        club_lr: float = 1e-4,
        club_train_steps: int = 5,
        club_update_freq: int = 10,
    ):
        super().__init__()
        self.club = CLUBEstimator(task_dim, emb_dim, club_hidden_dim)
        self.task_contrast = InfoNCELoss(temperature)
        self.emb_contrast = InfoNCELoss(temperature)

        self.lambda_dis = lambda_dis
        self.lambda_task = lambda_task
        self.lambda_emb = lambda_emb
        self.club_train_steps = club_train_steps
        self.club_update_freq = club_update_freq

        # Dedicated optimizer for CLUB estimator — NOT shared with main optimizer
        self.club_optimizer = torch.optim.Adam(self.club.parameters(), lr=club_lr)
        self._step_count = 0

    def update_club(self, z_task: torch.Tensor, z_emb: torch.Tensor) -> float:
        """
        Train the CLUB estimator to keep the MI upper bound tight.
        Call this before computing the main disentanglement loss.

        Returns:
            Mean CLUB estimator training loss (for logging).
        """
        self._step_count += 1
        if self._step_count % self.club_update_freq != 0:
            return 0.0

        total_loss = 0.0
        z_task_d = z_task.detach()
        z_emb_d = z_emb.detach()

        for _ in range(self.club_train_steps):
            self.club_optimizer.zero_grad()
            loss = self.club.learning_loss(z_task_d, z_emb_d)
            loss.backward()
            self.club_optimizer.step()
            total_loss += loss.item()

        return total_loss / self.club_train_steps

    def forward(
        self,
        z_task: torch.Tensor,
        z_emb: torch.Tensor,
        task_labels: torch.Tensor,
        emb_labels: torch.Tensor,
    ) -> dict:
        """
        Compute combined disentanglement loss.

        Args:
            z_task: [B, task_dim] — task representations (gradients flow to encoder)
            z_emb:  [B, emb_dim] — embodiment representations (gradients flow to encoder)
            task_labels: [B] — integer task class labels
            emb_labels:  [B] — integer embodiment class labels

        Returns:
            Dict with 'total', 'club', 'task_contrast', 'emb_contrast' losses.
        """
        # CLUB: minimize MI between z_task and z_emb
        # Detach z_emb so CLUB loss only pushes on z_task
        # CLUB params should be frozen during main loss (set requires_grad_(False)
        # before calling this method) to prevent gradient leakage
        club_loss = self.club(z_task, z_emb.detach())

        # InfoNCE: maximize intra-space consistency
        task_loss = self.task_contrast(z_task, task_labels)
        emb_loss = self.emb_contrast(z_emb, emb_labels)

        total = (self.lambda_dis * club_loss
                 + self.lambda_task * task_loss
                 + self.lambda_emb * emb_loss)

        return {
            'total': total,
            'club': club_loss,
            'task_contrast': task_loss,
            'emb_contrast': emb_loss,
        }
