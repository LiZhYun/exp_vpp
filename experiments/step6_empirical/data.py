"""
Data generation for Step 6 empirical verification.
Implements the canonical construction from lemma_1pp_kclass.md:
  - Deterministic disjoint class-conditionals: P(S = s_k | T = k) = 1
  - Balanced target: pi_M = (1/K, ..., 1/K)
  - Source 1 carries L1 label shift Delta: pi_1 = u + (Delta/2) * d_1
    where d_1 = e_1 - (1/(K-1)) sum_{j=2}^K e_j
  - Auxiliary sources (j=2..K-1): pi_j = u + eps * (e_j - e_K)
"""
import numpy as np


def canonical_label_marginals(K: int, Delta: float, eps: float = 0.05):
    """Return a list of K label marginals (M = K environments)."""
    assert K >= 2, "K must be >= 2"
    assert 0.0 < Delta <= 2 * (K - 1) / K, (
        f"Delta={Delta} outside valid range (0, {2*(K-1)/K:.4f}] for K={K}"
    )
    if K >= 3:
        assert 0.0 < eps < 1.0 / K, f"eps={eps} outside (0, {1/K:.4f}) for K={K}"

    u = np.full(K, 1.0 / K)
    pi_list = []

    # Source 1: carries L1 shift Delta
    pi_1 = u.copy()
    pi_1[0] += Delta / 2
    pi_1[1:] -= Delta / (2 * (K - 1))
    assert np.all(pi_1 >= -1e-10), f"pi_1 has negative entry: {pi_1}"
    assert np.isclose(pi_1.sum(), 1.0), f"pi_1 doesn't sum to 1: {pi_1}"
    pi_list.append(np.clip(pi_1, 0, 1))

    # Auxiliary sources: pi_j = u + eps * (e_j - e_K), j = 2, ..., K-1
    for j in range(1, K - 1):  # zero-indexed: j = 1..K-2 corresponds to 2..K-1 in paper
        pi_j = u.copy()
        pi_j[j] += eps
        pi_j[K - 1] -= eps
        assert np.all(pi_j >= -1e-10), f"pi_j={pi_j}"
        assert np.isclose(pi_j.sum(), 1.0)
        pi_list.append(pi_j)

    # Target: balanced
    pi_M = u.copy()
    pi_list.append(pi_M)

    assert len(pi_list) == K, f"Expected M=K={K} environments, got {len(pi_list)}"
    return pi_list


def shift_matrix(pi_list):
    """Return V with anchor pi_1 (first environment), shape (M-1) x K."""
    pi_1 = pi_list[0]
    return np.stack([pi - pi_1 for pi in pi_list[1:]], axis=0)


def check_diversity(pi_list, K):
    """Verify rank(V) = K - 1."""
    V = shift_matrix(pi_list)
    r = np.linalg.matrix_rank(V, tol=1e-8)
    return r == K - 1, r


def sample_dataset(pi: np.ndarray, n: int, rng: np.random.Generator):
    """
    Sample n (S, T) pairs from a single environment with label marginal pi.
    Deterministic class-conditional: S = T (as integer in {0, ..., K-1}).
    """
    K = len(pi)
    T = rng.choice(K, size=n, p=pi)
    S = T.copy()  # deterministic disjoint: S = T
    return {"S": S, "T": T, "K": K}


def generate_experiment(K: int, Delta: float, n_per_env: int, eps: float = 0.05, seed: int = 0):
    """
    Return M = K datasets (M-1 source environments + 1 target).
    All share deterministic-disjoint class-conditionals.
    """
    rng = np.random.default_rng(seed)
    pi_list = canonical_label_marginals(K, Delta, eps)
    div_ok, r = check_diversity(pi_list, K)
    assert div_ok, f"Diversity failed: rank(V)={r}, expected {K-1}"

    datasets = [sample_dataset(pi, n_per_env, rng) for pi in pi_list]

    # Convention: datasets[0..M-2] are source environments, datasets[M-1] is target.
    sources = datasets[:-1]
    target = datasets[-1]

    return {
        "K": K,
        "M": len(datasets),
        "Delta": Delta,
        "pi_list": pi_list,
        "sources": sources,
        "target": target,
        "shift_matrix_rank": r,
    }


if __name__ == "__main__":
    # Sanity check: generate for K=2, K=3, K=5 with a few Deltas
    for K in [2, 3, 5]:
        Delta_max = 2 * (K - 1) / K
        for Delta in [0.1, 0.5, 0.9 * Delta_max]:
            exp = generate_experiment(K=K, Delta=Delta, n_per_env=1000, seed=42)
            print(f"K={K}, Delta={Delta:.3f}, M={exp['M']}, rank(V)={exp['shift_matrix_rank']}")
            print(f"  pi_list: {[np.round(p, 3) for p in exp['pi_list']]}")
