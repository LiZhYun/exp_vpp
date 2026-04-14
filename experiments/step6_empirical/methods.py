"""
Methods for Step 6 empirical verification.

1. Oracle: knows true T, achieves Foster 2024 LogLossBC rate.
2. GLS: uses S (= T in our construction) directly; equivalent to oracle here.
3. OracleMarginalInvariant: constant encoder Phi ≡ 0 + best constant predictor. Achieves theoretical lower bound 1 - max_k pi_T(k).
4. DANN: Ganin et al. 2015 domain-adversarial training with gradient reversal.
   Variable lambda_inv sweeps from weak to strong invariance enforcement.
5. IRM: Arjovsky et al. 2019 invariant risk minimization (IRMv1 penalty).
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
import numpy as np
from typing import Tuple


# ------------- Core utilities -------------

def onehot(T: np.ndarray | torch.Tensor, K: int) -> torch.Tensor:
    if isinstance(T, np.ndarray):
        T = torch.from_numpy(T).long()
    return F.one_hot(T, num_classes=K).float()


class GradReverse(Function):
    """Gradient reversal layer."""
    @staticmethod
    def forward(ctx, x, lambda_: float):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


def grad_reverse(x, lambda_: float = 1.0):
    return GradReverse.apply(x, lambda_)


# ------------- Methods -------------

class Oracle:
    """Oracle: knows true T, predicts correctly with zero error."""
    def __init__(self, K: int):
        self.K = K

    def fit(self, *args, **kwargs):
        pass  # no training needed

    @torch.no_grad()
    def predict(self, S: np.ndarray, T: np.ndarray | None = None) -> np.ndarray:
        # With access to T, predict T exactly.
        assert T is not None, "Oracle needs access to T at eval."
        return T.copy()

    def error(self, S: np.ndarray, T: np.ndarray) -> float:
        pred = self.predict(S, T)
        return float((pred != T).mean())


class GLSCompliant(nn.Module):
    """
    GLS-compliant method: uses identified z_task = T (in our construction S = T
    so this is equivalent to learning h(onehot(S)) = T via log-loss BC).
    This achieves Foster 2024 O(log|Pi|/n_R) rate.
    """
    def __init__(self, K: int):
        super().__init__()
        self.K = K
        self.head = nn.Linear(K, K, bias=True)

    def forward(self, s_onehot: torch.Tensor) -> torch.Tensor:
        return self.head(s_onehot)

    def fit(self, S: np.ndarray, T: np.ndarray, epochs: int = 200, lr: float = 0.1):
        opt = torch.optim.SGD(self.parameters(), lr=lr)
        s = onehot(S, self.K)
        t = torch.from_numpy(T).long()
        for _ in range(epochs):
            opt.zero_grad()
            logits = self.forward(s)
            loss = F.cross_entropy(logits, t)
            loss.backward()
            opt.step()
        return loss.item()

    @torch.no_grad()
    def predict(self, S: np.ndarray) -> np.ndarray:
        s = onehot(S, self.K)
        return self.forward(s).argmax(dim=-1).cpu().numpy()

    def error(self, S: np.ndarray, T: np.ndarray) -> float:
        return float((self.predict(S) != T).mean())


class OracleMarginalInvariant:
    """
    Oracle marginal-invariant: Phi ≡ const, h ≡ argmax_k pi_T(k).
    By Lemma 2: this achieves the TIGHT theoretical lower bound 1 - max_k pi_T(k).
    For balanced target: 1 - 1/K.
    """
    def __init__(self, K: int, pi_T: np.ndarray):
        self.K = K
        self.best_k = int(np.argmax(pi_T))

    def fit(self, *args, **kwargs):
        pass

    def predict(self, S: np.ndarray, T: np.ndarray | None = None) -> np.ndarray:
        return np.full_like(S, self.best_k)

    def error(self, S: np.ndarray, T: np.ndarray) -> float:
        return float((self.predict(S) != T).mean())


class DANN(nn.Module):
    """
    Domain-Adversarial Neural Network (Ganin et al. 2015).

    Encoder phi: S -> Z (with potential for learned marginal invariance)
    Task head: Z -> T logits (K classes)
    Domain head: Z -> env logits (M envs), trained adversarially via GRL.

    lambda_inv controls strength of invariance enforcement:
      lambda_inv = 0 -> no adversarial loss, behaves like ERM.
      lambda_inv -> inf -> encoder forced to be marginal-invariant.
    """
    def __init__(self, K: int, M: int, hidden: int = 32, z_dim: int = 8, lambda_inv: float = 1.0):
        super().__init__()
        self.K = K
        self.M = M
        self.lambda_inv = lambda_inv
        self.encoder = nn.Sequential(
            nn.Linear(K, hidden),
            nn.ReLU(),
            nn.Linear(hidden, z_dim),
        )
        self.task_head = nn.Linear(z_dim, K)
        self.domain_head = nn.Sequential(
            nn.Linear(z_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, M),
        )

    def encode(self, s_onehot: torch.Tensor) -> torch.Tensor:
        return self.encoder(s_onehot)

    def forward(self, s_onehot: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(s_onehot)
        task_logits = self.task_head(z)
        z_adv = grad_reverse(z, self.lambda_inv)
        dom_logits = self.domain_head(z_adv)
        return task_logits, dom_logits

    def fit(self, envs: list[dict], epochs: int = 300, lr: float = 0.01, verbose: bool = False):
        """
        envs: list of {'S': np.ndarray, 'T': np.ndarray} for M environments.
        The domain index is the position in the list.
        """
        opt = torch.optim.Adam(self.parameters(), lr=lr)

        # Stack data with domain labels.
        S_all, T_all, D_all = [], [], []
        for d_idx, env in enumerate(envs):
            S_all.append(env["S"])
            T_all.append(env["T"])
            D_all.append(np.full(len(env["S"]), d_idx, dtype=np.int64))
        S_all = np.concatenate(S_all)
        T_all = np.concatenate(T_all)
        D_all = np.concatenate(D_all)

        s = onehot(S_all, self.K)
        t = torch.from_numpy(T_all).long()
        d = torch.from_numpy(D_all).long()

        last_loss_task = None
        last_loss_dom = None
        for ep in range(epochs):
            opt.zero_grad()
            task_logits, dom_logits = self.forward(s)
            loss_task = F.cross_entropy(task_logits, t)
            loss_dom = F.cross_entropy(dom_logits, d)
            loss = loss_task + loss_dom
            loss.backward()
            opt.step()
            last_loss_task = loss_task.item()
            last_loss_dom = loss_dom.item()
            if verbose and ep % 50 == 0:
                print(f"  ep {ep}: task={last_loss_task:.4f}  dom={last_loss_dom:.4f}")
        return {"task_loss": last_loss_task, "dom_loss": last_loss_dom}

    @torch.no_grad()
    def predict(self, S: np.ndarray) -> np.ndarray:
        s = onehot(S, self.K)
        task_logits, _ = self.forward(s)
        return task_logits.argmax(dim=-1).cpu().numpy()

    def error(self, S: np.ndarray, T: np.ndarray) -> float:
        return float((self.predict(S) != T).mean())

    @torch.no_grad()
    def js_divergence_encoded(self, envs: list[dict], n_bins: int = 10) -> float:
        """
        Empirical measure of marginal invariance: average pairwise JS divergence
        between encoded distributions across environments.
        Discretize Z with a simple 1D projection + histogram.
        """
        zs = []
        for env in envs:
            s = onehot(env["S"], self.K)
            z = self.encode(s).cpu().numpy()
            # Project to 1D via first principal component (cheap)
            zs.append(z)
        z_all = np.concatenate(zs, axis=0)
        # 1D projection
        proj = z_all @ np.linalg.svd(z_all - z_all.mean(0), full_matrices=False)[2][0]
        # Histogram per env
        bin_edges = np.linspace(proj.min(), proj.max(), n_bins + 1)
        hists = []
        offset = 0
        for env in envs:
            n = len(env["S"])
            p = proj[offset:offset + n]
            h, _ = np.histogram(p, bins=bin_edges, density=False)
            h = h.astype(float) / max(h.sum(), 1)
            hists.append(h)
            offset += n
        # Average pairwise JS
        def js(p, q):
            eps = 1e-12
            m = 0.5 * (p + q)
            return 0.5 * (_kl(p, m, eps) + _kl(q, m, eps))

        def _kl(p, q, eps):
            return np.sum(p * (np.log(p + eps) - np.log(q + eps)))

        js_vals = []
        for i in range(len(hists)):
            for j in range(i + 1, len(hists)):
                js_vals.append(js(hists[i], hists[j]))
        return float(np.mean(js_vals)) if js_vals else 0.0


class IRM(nn.Module):
    """
    Invariant Risk Minimization (Arjovsky et al. 2019, IRMv1 penalty).

    Penalty: sum over envs of ||grad_{w=1.0} loss_env(Phi * w)||^2.
    This forces a shared predictor to be optimal across envs — similar goal
    to marginal invariance but using a different mechanism.
    """
    def __init__(self, K: int, hidden: int = 32, z_dim: int = 8, lambda_irm: float = 10.0):
        super().__init__()
        self.K = K
        self.lambda_irm = lambda_irm
        self.encoder = nn.Sequential(
            nn.Linear(K, hidden),
            nn.ReLU(),
            nn.Linear(hidden, z_dim),
        )
        self.head = nn.Linear(z_dim, K)

    def encode(self, s_onehot: torch.Tensor) -> torch.Tensor:
        return self.encoder(s_onehot)

    def _per_env_loss_and_penalty(self, s: torch.Tensor, t: torch.Tensor):
        z = self.encode(s)
        logits = self.head(z)
        # Dummy multiplier w for IRMv1 gradient norm
        w = torch.ones(1, requires_grad=True, device=logits.device)
        loss = F.cross_entropy(logits * w, t)
        grad = torch.autograd.grad(loss, [w], create_graph=True)[0]
        penalty = (grad ** 2).sum()
        return loss, penalty

    def fit(self, envs: list[dict], epochs: int = 300, lr: float = 0.01):
        opt = torch.optim.Adam(self.parameters(), lr=lr)

        for ep in range(epochs):
            opt.zero_grad()
            total_loss = 0.0
            total_pen = 0.0
            for env in envs:
                s = onehot(env["S"], self.K)
                t = torch.from_numpy(env["T"]).long()
                loss, pen = self._per_env_loss_and_penalty(s, t)
                total_loss = total_loss + loss
                total_pen = total_pen + pen
            total_loss = total_loss / len(envs)
            total_pen = total_pen / len(envs)
            obj = total_loss + self.lambda_irm * total_pen
            obj.backward()
            opt.step()
        return {"loss": float(total_loss), "penalty": float(total_pen)}

    @torch.no_grad()
    def predict(self, S: np.ndarray) -> np.ndarray:
        s = onehot(S, self.K)
        return self.head(self.encode(s)).argmax(dim=-1).cpu().numpy()

    def error(self, S: np.ndarray, T: np.ndarray) -> float:
        return float((self.predict(S) != T).mean())


if __name__ == "__main__":
    # Quick sanity on K=2, Delta=0.5
    import numpy as np
    from data import generate_experiment

    exp = generate_experiment(K=2, Delta=0.5, n_per_env=500, seed=0)
    target = exp["target"]

    # 1) Oracle
    o = Oracle(K=2)
    print(f"Oracle error:                    {o.error(target['S'], target['T']):.4f}")

    # 2) GLS (trains on source + target data; our construction has S=T so trivial)
    gls = GLSCompliant(K=2)
    train_data = {
        "S": np.concatenate([e["S"] for e in exp["sources"]] + [target["S"]]),
        "T": np.concatenate([e["T"] for e in exp["sources"]] + [target["T"]]),
    }
    gls.fit(train_data["S"], train_data["T"], epochs=100)
    print(f"GLS-compliant error:             {gls.error(target['S'], target['T']):.4f}")

    # 3) Oracle marginal-invariant (theoretical lower bound)
    omi = OracleMarginalInvariant(K=2, pi_T=exp["pi_list"][-1])
    print(f"Oracle marginal-invariant error: {omi.error(target['S'], target['T']):.4f}  (theoretical lower bound = 1 - max_k pi_T(k) = 0.5)")

    # 4) DANN with strong invariance
    for lam in [0.0, 0.1, 1.0, 10.0]:
        torch.manual_seed(0)
        dann = DANN(K=2, M=2, lambda_inv=lam)
        dann.fit(exp["sources"] + [target], epochs=300)
        err = dann.error(target["S"], target["T"])
        js = dann.js_divergence_encoded(exp["sources"] + [target])
        print(f"DANN (lambda={lam:5.2f}): err={err:.4f}, JS={js:.4f}")

    # 5) IRM
    for lam in [0.0, 1.0, 100.0]:
        torch.manual_seed(0)
        irm = IRM(K=2, lambda_irm=lam)
        irm.fit(exp["sources"] + [target], epochs=300)
        err = irm.error(target["S"], target["T"])
        print(f"IRM (lambda={lam:6.2f}):  err={err:.4f}")
