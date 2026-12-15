"""Protection de la confidentialité : agrégation sécurisée par masques appariés, comptabilité DP (RDP)
et attaque d'inférence d'appartenance (évaluation empirique de la fuite d'information)."""
import hashlib
import time

import numpy as np
import torch
from opacus.accountants import RDPAccountant
from sklearn.metrics import roc_auc_score

SCALE = 2 ** 16          # quantification en virgule fixe
MOD = 2 ** 32            # arithmétique modulaire : les masques s'annulent exactement


def _flat(state, keys):
    return np.concatenate([state[k].detach().cpu().numpy().ravel().astype(np.float64) for k in keys])


def _unflat(vec, ref, keys):
    out, i = {}, 0
    for k in keys:
        n = ref[k].numel()
        out[k] = torch.tensor(vec[i:i + n].reshape(ref[k].shape), dtype=ref[k].dtype)
        i += n
    return out


def pair_seed(a, b, rnd, secret="cle-partagee-simulee"):
    """Graine commune aux participants a et b (en pratique : accord de clés Diffie-Hellman)."""
    h = hashlib.sha256(f"{min(a, b)}-{max(a, b)}-{rnd}-{secret}".encode()).digest()
    return int.from_bytes(h[:8], "little")


class SecureAggregator:
    """Variante simplifiée de Bonawitz et al. (2017) sans gestion des abandons : chaque participant i envoie
    q_i + Σ_{j>i} m_ij − Σ_{j<i} m_ji (mod 2^32), où q_i est sa mise à jour pondérée quantifiée.
    Le serveur ne voit que des vecteurs uniformément aléatoires ; la somme révèle seulement l'agrégat."""

    def __init__(self):
        self.log = []

    def __call__(self, states, weights, skip, rnd):
        t0 = time.time()
        keys = [k for k in states[0] if k not in skip and states[0][k].dtype.is_floating_point]
        w = np.asarray(weights, float) / np.sum(weights)
        K = len(states)
        masked, plain = [], []
        for i in range(K):
            v = _flat(states[i], keys) * w[i]
            plain.append(v)
            q = np.round(v * SCALE).astype(np.int64) % MOD
            for j in range(K):
                if j == i:
                    continue
                m = np.random.default_rng(pair_seed(i, j, rnd)).integers(0, MOD, len(q), dtype=np.int64)
                q = (q + m) % MOD if i < j else (q - m) % MOD
            masked.append(q)
        total = np.zeros_like(masked[0])
        for q in masked:
            total = (total + q) % MOD
        total = np.where(total >= MOD // 2, total - MOD, total).astype(np.float64) / SCALE
        exact = np.sum(plain, axis=0)
        corr = [abs(np.corrcoef(masked[i].astype(float), plain[i])[0, 1]) for i in range(K)]
        self.log.append({"round": rnd, "max_abs_error": float(np.abs(total - exact).max()), "mean_abs_corr_masked_vs_true": float(np.mean(corr)),
                         "overhead_s": time.time() - t0})
        out = dict(states[0])
        out.update(_unflat(total, states[0], keys))
        for k in skip:
            out[k] = states[0][k]
        for k in states[0]:
            if not states[0][k].dtype.is_floating_point:
                out[k] = states[0][k]
        return out


def epsilon(sigma, sample_rate, steps, delta):
    acc = RDPAccountant()
    acc.history = [(sigma, sample_rate, steps)]
    return float(acc.get_epsilon(delta))


def sigma_for_epsilon(target_eps, sample_rate, steps, delta, lo=0.3, hi=50.0):
    for _ in range(40):
        mid = (lo + hi) / 2
        if epsilon(mid, sample_rate, steps, delta) > target_eps:
            lo = mid
        else:
            hi = mid
    return hi


def membership_inference(model_predict, X_in, y_in, X_out, y_out, n=2000, seed=0):
    """Attaque par seuil de perte (Yeom et al., 2018) : AUC = 0,5 si le modèle ne révèle rien sur
    l'appartenance d'un individu à l'échantillon d'entraînement."""
    rng = np.random.default_rng(seed)
    i = rng.choice(len(X_in), min(n, len(X_in)), replace=False)
    o = rng.choice(len(X_out), min(n, len(X_out)), replace=False)
    def loss(X, y):
        p = np.clip(model_predict(X), 1e-6, 1 - 1e-6)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    li, lo = loss(X_in[i], y_in[i]), loss(X_out[o], y_out[o])
    score = np.r_[-li, -lo]
    lab = np.r_[np.ones(len(li)), np.zeros(len(lo))]
    return float(roc_auc_score(lab, score))
