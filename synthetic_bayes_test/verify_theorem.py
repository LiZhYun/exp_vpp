"""
Synthetic Bayes verification of the video gain theorem.

Setup:
    z ~ Uniform({1, ..., N})        # latent task (e.g., which cup)
    x_z = (Δ/√2) · e_z              # regular simplex prototypes
    v ~ q-ary symmetric channel     # noisy video observation of z
        p(v=z|z) = 1-η
        p(v=z'|z) = η/(N-1), z' ≠ z

Bayes-optimal text-only policy: π_T* = mean of all prototypes
Bayes-optimal video policy:    π_V*(v) = (1-η) x_v + (η/(N-1)) Σ_{z≠v} x_z

Analytical losses (L2):
    L_T* = (Δ²/2)(1 - 1/N)
    L_V* = (Δ²/2)(1 - [(1-η)² + η²/(N-1)])
    Gain = L_T* - L_V*
         = (Δ²/2)((1-η)² + η²/(N-1) - 1/N)

Verification:
  1. Compute analytical values across N ∈ {2,4,8,16} and η ∈ {0,0.1,0.3,0.5}.
  2. Train small MLPs as learned Bayes estimators.
  3. Compare empirical vs analytical.
  4. Test whether Gini impurity (1 - Σp²) is the right predictor for non-uniform posteriors.
  5. Test whether a learned probe can predict H(z|text) from text embeddings.
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ─── Analytical quantities ──────────────────────────────────────

def analytical_lt(N, delta=1.0):
    """Bayes-optimal text-only loss."""
    return (delta**2 / 2) * (1 - 1/N)

def analytical_lv(N, eta, delta=1.0):
    """Bayes-optimal video-conditioned loss under q-ary symmetric channel."""
    if N == 1:
        return 0.0
    term = (1 - eta)**2 + (eta**2) / (N - 1)
    return (delta**2 / 2) * (1 - term)

def analytical_gain(N, eta, delta=1.0):
    """Gain from conditioning on noisy video."""
    return analytical_lt(N, delta) - analytical_lv(N, eta, delta)


# ─── Regular simplex prototypes ─────────────────────────────────

def simplex_prototypes(N, delta=1.0):
    """
    Construct N prototypes with all pairwise L2 distances equal to delta.
    Standard construction in R^N: x_z = (delta/sqrt(2)) * e_z.
    Then ||x_i - x_j|| = (delta/sqrt(2)) * sqrt(2) = delta.
    """
    return (delta / math.sqrt(2)) * torch.eye(N)  # [N, N]


# ─── Synthetic dataset ──────────────────────────────────────────

def sample_batch(N, eta, batch_size, device):
    """
    Sample a batch of (z, v, x_z).
    z ~ Uniform({0, ..., N-1})
    v = z with prob 1-eta, else random other value
    x_z = prototype for z
    """
    prototypes = simplex_prototypes(N).to(device)  # [N, N]

    z = torch.randint(0, N, (batch_size,), device=device)
    # Video: q-ary symmetric channel
    rand = torch.rand(batch_size, device=device)
    flip = rand < eta
    v = z.clone()
    # For flipped samples, pick a random different value
    random_other = (z + torch.randint(1, N, (batch_size,), device=device)) % N
    v = torch.where(flip, random_other, v)

    x = prototypes[z]  # [batch_size, N]
    return z, v, x


# ─── Learned Bayes estimators ───────────────────────────────────

class TextOnlyMLP(nn.Module):
    """Text-only estimator. Gets no info about z, must output constant."""
    def __init__(self, action_dim, hidden=64):
        super().__init__()
        # Input is a dummy "text" token (same for all samples)
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, batch_size, device):
        # Dummy input — all ones
        x_in = torch.ones(batch_size, 1, device=device)
        return self.net(x_in)


class VideoConditionedMLP(nn.Module):
    """Video-conditioned estimator. Gets a one-hot video observation."""
    def __init__(self, N, action_dim, hidden=64):
        super().__init__()
        self.N = N
        self.net = nn.Sequential(
            nn.Linear(N, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, v):
        # v: [batch_size] integer
        v_onehot = F.one_hot(v, num_classes=self.N).float()
        return self.net(v_onehot)


# ─── Training ───────────────────────────────────────────────────

def train_model(model, N, eta, device, n_steps=5000, batch_size=1024, lr=1e-3,
                is_text_only=False):
    """Train with L2 regression to prototype."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []

    for step in range(n_steps):
        z, v, x = sample_batch(N, eta, batch_size, device)
        if is_text_only:
            pred = model(batch_size, device)
        else:
            pred = model(v)
        loss = F.mse_loss(pred, x, reduction='none').sum(dim=-1).mean()  # L2² summed over action dim, averaged over batch
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    # Final evaluation on many samples
    model.eval()
    eval_losses = []
    with torch.no_grad():
        for _ in range(20):
            z, v, x = sample_batch(N, eta, 4096, device)
            if is_text_only:
                pred = model(4096, device)
            else:
                pred = model(v)
            eval_loss = F.mse_loss(pred, x, reduction='none').sum(dim=-1).mean()
            eval_losses.append(eval_loss.item())
    return np.mean(eval_losses), losses


# ─── Experiments ────────────────────────────────────────────────

def experiment_1_verify_scaling(device='cuda'):
    """
    Main verification: does empirical gain match analytical across N and η?
    """
    Ns = [2, 4, 8, 16]
    etas = [0.0, 0.1, 0.3, 0.5]
    results = []

    for N in Ns:
        for eta in etas:
            # Analytical
            lt_an = analytical_lt(N)
            lv_an = analytical_lv(N, eta)
            gain_an = analytical_gain(N, eta)

            # Empirical: train text-only and video-conditioned
            text_model = TextOnlyMLP(action_dim=N).to(device)
            video_model = VideoConditionedMLP(N=N, action_dim=N).to(device)

            lt_em, _ = train_model(text_model, N, eta, device, is_text_only=True)
            lv_em, _ = train_model(video_model, N, eta, device, is_text_only=False)
            gain_em = lt_em - lv_em

            results.append({
                'N': N,
                'eta': eta,
                'L_T_analytical': lt_an,
                'L_T_empirical': lt_em,
                'L_V_analytical': lv_an,
                'L_V_empirical': lv_em,
                'Gain_analytical': gain_an,
                'Gain_empirical': gain_em,
            })
            print(f"N={N:2d}, η={eta:.1f}: "
                  f"L_T {lt_an:.4f}/{lt_em:.4f}  "
                  f"L_V {lv_an:.4f}/{lv_em:.4f}  "
                  f"Gain {gain_an:.4f}/{gain_em:.4f}")

    return results


def experiment_2_gini_vs_shannon(device='cuda'):
    """
    Test: for NON-UNIFORM posteriors, does Gini impurity or Shannon entropy
    better predict the text-only loss?

    The corrected theorem predicts L_T* = (Δ²/2)(1 - Σp²) exactly.
    Shannon entropy is a worse proxy.
    """
    results = []
    N = 4
    delta = 1.0
    prototypes = simplex_prototypes(N).to(device)

    # Various non-uniform posteriors over {0,1,2,3}
    posteriors = [
        torch.tensor([0.25, 0.25, 0.25, 0.25]),  # uniform (H=2, Gini=0.75)
        torch.tensor([0.70, 0.10, 0.10, 0.10]),  # skewed
        torch.tensor([0.40, 0.40, 0.10, 0.10]),  # bimodal
        torch.tensor([0.50, 0.30, 0.15, 0.05]),  # decreasing
        torch.tensor([0.85, 0.05, 0.05, 0.05]),  # very skewed
        torch.tensor([0.01, 0.99, 0.00, 0.00]),  # near-delta (the counterexample!)
    ]

    for p in posteriors:
        p = p / p.sum()
        p = p.to(device)

        # Analytical L_T for non-uniform posterior
        # π_T* = Σ_z p_z · x_z = weighted mean
        mean = (p.unsqueeze(-1) * prototypes).sum(dim=0)  # [N]
        # L_T* = Σ_z p_z · ||x_z - mean||²
        diffs = prototypes - mean.unsqueeze(0)
        sq_dists = (diffs ** 2).sum(dim=-1)
        lt_an = (p * sq_dists).sum().item()

        # Gini impurity prediction: L_T ≈ (Δ²/2)(1 - Σp²)
        gini = 1 - (p ** 2).sum().item()
        lt_gini = (delta ** 2 / 2) * gini

        # Shannon entropy prediction: L_T ≈ (Δ²/4)(1 - 2^(-H))  [original broken bound]
        H = -(p * torch.log2(p + 1e-12)).sum().item()
        lt_shannon = (delta ** 2 / 4) * (1 - 2 ** (-H))

        results.append({
            'posterior': p.cpu().tolist(),
            'L_T_true': lt_an,
            'L_T_Gini_pred': lt_gini,
            'L_T_Shannon_pred': lt_shannon,
            'Shannon_H': H,
            'Gini': gini,
            'Gini_error': abs(lt_gini - lt_an),
            'Shannon_error': abs(lt_shannon - lt_an),
            'Shannon_overestimate': lt_shannon > lt_an,  # original broken direction
        })
        print(f"p={p.cpu().tolist()}: "
              f"L_T_true={lt_an:.4f}, Gini={lt_gini:.4f} (err {abs(lt_gini-lt_an):.4f}), "
              f"Shannon={lt_shannon:.4f} (err {abs(lt_shannon-lt_an):.4f})")

    return results


# ─── Plotting ───────────────────────────────────────────────────

def plot_scaling(results, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    Ns = sorted(set(r['N'] for r in results))
    etas = sorted(set(r['eta'] for r in results))

    # L_T vs N
    ax = axes[0]
    by_N = {N: [r for r in results if r['N'] == N and r['eta'] == 0.0] for N in Ns}
    lt_an = [by_N[N][0]['L_T_analytical'] for N in Ns]
    lt_em = [by_N[N][0]['L_T_empirical'] for N in Ns]
    ax.plot(Ns, lt_an, 'o-', label='Analytical', color='blue')
    ax.plot(Ns, lt_em, 's--', label='Empirical', color='red')
    ax.set_xlabel('N (number of aliased tasks)')
    ax.set_ylabel('L_T*')
    ax.set_title('Text-only Bayes Risk vs N')
    ax.legend()
    ax.set_xscale('log', base=2)
    ax.grid(True, alpha=0.3)

    # Gain vs N for each η
    ax = axes[1]
    colors = plt.cm.viridis(np.linspace(0, 1, len(etas)))
    for eta, color in zip(etas, colors):
        gain_an = [analytical_gain(N, eta) for N in Ns]
        gain_em = [next(r for r in results if r['N'] == N and r['eta'] == eta)['Gain_empirical'] for N in Ns]
        ax.plot(Ns, gain_an, 'o-', color=color, label=f'η={eta} (analytical)')
        ax.plot(Ns, gain_em, 's--', color=color, alpha=0.5)
    ax.set_xlabel('N')
    ax.set_ylabel('Gain from video')
    ax.set_title('Video Gain Scaling (solid=theory, dashed=empirical)')
    ax.legend(fontsize=8)
    ax.set_xscale('log', base=2)
    ax.grid(True, alpha=0.3)

    # Gain vs η for each N
    ax = axes[2]
    colors = plt.cm.plasma(np.linspace(0, 1, len(Ns)))
    for N, color in zip(Ns, colors):
        gain_an = [analytical_gain(N, eta) for eta in etas]
        gain_em = [next(r for r in results if r['N'] == N and r['eta'] == eta)['Gain_empirical'] for eta in etas]
        ax.plot(etas, gain_an, 'o-', color=color, label=f'N={N}')
        ax.plot(etas, gain_em, 's--', color=color, alpha=0.5)
    ax.set_xlabel('η (video noise)')
    ax.set_ylabel('Gain')
    ax.set_title('Video Gain vs Noise (solid=theory, dashed=empirical)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


def plot_gini_vs_shannon(results, out_path):
    fig, ax = plt.subplots(figsize=(8, 6))

    L_T_true = [r['L_T_true'] for r in results]
    L_T_gini = [r['L_T_Gini_pred'] for r in results]
    L_T_shannon = [r['L_T_Shannon_pred'] for r in results]
    x = np.arange(len(results))

    width = 0.25
    ax.bar(x - width, L_T_true, width, label='True L_T*', color='green')
    ax.bar(x, L_T_gini, width, label='Gini prediction (corrected)', color='blue')
    ax.bar(x + width, L_T_shannon, width, label='Shannon bound (original broken)', color='red')

    labels = [f"p={r['posterior']}" for r in results]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=7)
    ax.set_ylabel('L_T*')
    ax.set_title('Gini (exact) vs Shannon (wrong direction) Prediction\nfor non-uniform posteriors')
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


# ─── Main ───────────────────────────────────────────────────────

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out_dir = Path(__file__).parent

    print("=" * 70)
    print("EXPERIMENT 1: Verify scaling curve (L_T*, L_V*, Gain)")
    print("=" * 70)
    exp1 = experiment_1_verify_scaling(device)

    with open(out_dir / "exp1_results.json", 'w') as f:
        json.dump(exp1, f, indent=2)

    plot_scaling(exp1, out_dir / "exp1_scaling_curves.png")

    # Summary statistics
    gain_errors = [abs(r['Gain_empirical'] - r['Gain_analytical']) for r in exp1]
    lt_errors = [abs(r['L_T_empirical'] - r['L_T_analytical']) for r in exp1]
    print(f"\nGain max error: {max(gain_errors):.4f}")
    print(f"Gain mean error: {np.mean(gain_errors):.4f}")
    print(f"L_T max error: {max(lt_errors):.4f}")
    print(f"L_T mean error: {np.mean(lt_errors):.4f}")

    print("\n" + "=" * 70)
    print("EXPERIMENT 2: Gini (corrected) vs Shannon (broken) for non-uniform p")
    print("=" * 70)
    exp2 = experiment_2_gini_vs_shannon(device)

    with open(out_dir / "exp2_results.json", 'w') as f:
        json.dump(exp2, f, indent=2)

    plot_gini_vs_shannon(exp2, out_dir / "exp2_gini_vs_shannon.png")

    gini_errors = [r['Gini_error'] for r in exp2]
    shannon_errors = [r['Shannon_error'] for r in exp2]
    shannon_overestimates = sum(1 for r in exp2 if r['Shannon_overestimate'])

    print(f"\nGini prediction max error: {max(gini_errors):.6f}")
    print(f"Shannon prediction max error: {max(shannon_errors):.6f}")
    print(f"Shannon overestimates (broken direction): {shannon_overestimates}/{len(exp2)}")

    print("\n" + "=" * 70)
    if max(gain_errors) < 0.02 and max(gini_errors) < 0.01:
        print("✓ VERIFICATION PASSED: Corrected theorem matches empirical results.")
    else:
        print("✗ VERIFICATION FAILED: Empirical does not match analytical.")
    print("=" * 70)
