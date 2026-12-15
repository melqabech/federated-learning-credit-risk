"""Simulation d'apprentissage fédéré : serveur, participants, FedAvg / FedProx / FedBN,
DP-SGD local (clipping par exemple + bruit gaussien) et participation partielle."""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.func import functional_call, grad, vmap

from . import config as C

torch.set_num_threads(4)


class MLP(nn.Module):
    def __init__(self, d, hidden=(64, 32), bn=True):
        super().__init__()
        layers, h0 = [], d
        for h in hidden:
            layers += [nn.Linear(h0, h)] + ([nn.BatchNorm1d(h)] if bn else []) + [nn.ReLU()]
            h0 = h
        layers.append(nn.Linear(h0, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class Logistic(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, 1)

    def forward(self, x):
        return self.lin(x).squeeze(-1)


def make_model(kind, d, bn=True):
    return MLP(d, bn=bn) if kind == "mlp" else Logistic(d)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def bn_keys(model):
    keys = set()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm1d):
            for k in mod.state_dict():
                keys.add(f"{name}.{k}")
    return keys


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X))).numpy()


def evaluate(y, p, thr=0.5):
    return {"auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "f1": f1_score(y, (p >= thr).astype(int), zero_division=0)}


def best_thr(y, p):
    grid = np.linspace(0.05, 0.8, 76)
    return float(grid[int(np.argmax([f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]))])


def local_train(model, X, y, epochs, lr, batch=C.BATCH, prox_mu=0.0, global_params=None, dp=None, rng=None, pos_weight=None):
    """Entraînement local (SGD). FedProx ajoute (μ/2)||w − w_global||². DP-SGD : gradients par exemple
    écrêtés à la norme `clip` puis bruit N(0, (σ·clip)²) sur la somme (Abadi et al., 2016)."""
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9 if dp is None else 0.0)
    Xt, yt = torch.tensor(X), torch.tensor(y)
    n = len(Xt)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight) if pos_weight else None)
    steps = 0
    for _ in range(epochs):
        if dp is None:
            perm = torch.randperm(n)
            batches = [perm[i:i + batch] for i in range(0, n, batch)]
        else:  # échantillonnage de Poisson, nécessaire à l'analyse de confidentialité
            q = batch / n
            batches = [torch.tensor(np.where(rng.random(n) < q)[0]) for _ in range(int(np.ceil(n / batch)))]
        for b in batches:
            if len(b) < 2:  # BatchNorm exige au moins 2 exemples
                continue
            opt.zero_grad()
            if dp is None:
                loss = lossf(model(Xt[b]), yt[b])
                if prox_mu > 0:
                    loss = loss + prox_mu / 2 * sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
                loss.backward()
            else:
                params = {k: v.detach() for k, v in model.named_parameters()}

                def f(p, x, t):
                    out = functional_call(model, p, (x.unsqueeze(0),))
                    return nn.functional.binary_cross_entropy_with_logits(out, t.unsqueeze(0))
                g = vmap(grad(f), in_dims=(None, 0, 0))(params, Xt[b], yt[b])
                norms = torch.sqrt(sum((v.reshape(len(b), -1) ** 2).sum(1) for v in g.values()))
                factor = torch.clamp(dp["clip"] / (norms + 1e-12), max=1.0)
                expected = batch
                for k, p in model.named_parameters():
                    s = (g[k] * factor.view(-1, *[1] * (g[k].dim() - 1))).sum(0)
                    s = s + torch.randn_like(s) * dp["sigma"] * dp["clip"]
                    p.grad = s / expected
            opt.step()
            steps += 1
    return model, steps


def aggregate(states, weights, skip_keys=()):
    w = np.asarray(weights, float) / np.sum(weights)
    out = copy.deepcopy(states[0])
    for k in out:
        if k in skip_keys:
            continue
        if out[k].dtype in (torch.int64, torch.long):
            out[k] = states[0][k]
            continue
        out[k] = sum(wi * s[k] for wi, s in zip(w, states))
    return out


def run_federated(X, y, splits, algo="fedavg", model_kind="mlp", rounds=C.ROUNDS, local_epochs=C.LOCAL_EPOCHS, lr=C.LR,
                  mu=C.FEDPROX_MU, participation=1.0, dp=None, seed=C.SEED, eval_every=5, secure_agg=None):
    """algo ∈ {fedavg, fedprox, fedbn}. Retourne les modèles (un par participant pour FedBN) et l'historique."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    glob = make_model(model_kind, d, bn=(dp is None))
    K = len(splits)
    local_states = [copy.deepcopy(glob.state_dict()) for _ in range(K)]
    skip = bn_keys(glob) if algo == "fedbn" else set()
    hist, bytes_up, bytes_down, t0, total_steps = [], 0, 0, time.time(), [0] * K
    sizes = [len(s["train"]) for s in splits]
    P = n_params(glob)
    for r in range(rounds):
        k_sel = [k for k in range(K) if rng.random() < participation] or [int(rng.integers(K))]
        states, w = [], []
        g_state = glob.state_dict()
        for k in k_sel:
            m = make_model(model_kind, d, bn=(dp is None))
            st = copy.deepcopy(g_state)
            for key in skip:  # FedBN : chaque banque garde ses statistiques et paramètres de normalisation
                st[key] = local_states[k][key]
            m.load_state_dict(st)
            gp = [p.detach().clone() for p in m.parameters()]
            sp = splits[k]
            m, steps = local_train(m, X[sp["train"]], y[sp["train"]], local_epochs, lr, prox_mu=mu if algo == "fedprox" else 0.0,
                                   global_params=gp, dp=dp, rng=rng)
            total_steps[k] += steps
            local_states[k] = copy.deepcopy(m.state_dict())
            states.append(m.state_dict())
            w.append(sizes[k])
            bytes_down += P * 4
            bytes_up += P * 4
        if secure_agg is not None:
            agg = secure_agg(states, w, skip, r)
        else:
            agg = aggregate(states, w, skip)
        glob.load_state_dict(agg)
        if (r + 1) % eval_every == 0 or r == rounds - 1:
            models = personalised(glob, local_states, skip, model_kind, d, dp)
            pv = np.concatenate([predict(models[k], X[s["valid"]]) for k, s in enumerate(splits)])
            yv = np.concatenate([y[s["valid"]] for s in splits])
            hist.append({"round": r + 1, "valid_auc": roc_auc_score(yv, pv), "bytes": bytes_up + bytes_down, "elapsed_s": time.time() - t0})
    models = personalised(glob, local_states, skip, model_kind, d, dp)
    return models, hist, {"params": P, "bytes_total": bytes_up + bytes_down, "elapsed_s": time.time() - t0, "local_steps": total_steps}


def personalised(glob, local_states, skip, kind, d, dp):
    out = []
    for st_local in local_states:
        m = make_model(kind, d, bn=(dp is None))
        st = copy.deepcopy(glob.state_dict())
        for key in skip:
            st[key] = st_local[key]
        m.load_state_dict(st)
        out.append(m)
    return out


def train_centralised(X, y, splits, model_kind="mlp", epochs=C.ROUNDS * C.LOCAL_EPOCHS // 4, lr=C.LR, seed=C.SEED, dp=None, idx=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr = np.concatenate([s["train"] for s in splits]) if idx is None else idx
    m = make_model(model_kind, X.shape[1], bn=(dp is None))
    best, best_state = -1, None
    va = np.concatenate([s["valid"] for s in splits])
    for ep in range(epochs):
        m, _ = local_train(m, X[tr], y[tr], 1, lr, dp=dp, rng=rng)
        a = roc_auc_score(y[va], predict(m, X[va]))
        if a > best:
            best, best_state = a, copy.deepcopy(m.state_dict())
    m.load_state_dict(best_state)
    return m


def evaluate_models(models, X, y, splits):
    """Seuil choisi sur la validation (union) ; AUC globale et par participant sur les tests locaux."""
    pv = np.concatenate([predict(models[k], X[s["valid"]]) for k, s in enumerate(splits)])
    yv = np.concatenate([y[s["valid"]] for s in splits])
    thr = best_thr(yv, pv)
    pt = [predict(models[k], X[s["test"]]) for k, s in enumerate(splits)]
    yt = [y[s["test"]] for s in splits]
    glob = evaluate(np.concatenate(yt), np.concatenate(pt), thr)
    per = [roc_auc_score(a, b) if 0 < a.mean() < 1 else np.nan for a, b in zip(yt, pt)]
    # AUC moyenne par banque = critère principal : chaque banque classe ses propres clients. L'AUC « globale »
    # (scores de toutes les banques mélangés) est biaisée quand les taux de défaut diffèrent entre banques.
    return {**{f"global_{k}": v for k, v in glob.items()}, "mean_client_auc": float(np.nanmean(per)), "worst_client_auc": float(np.nanmin(per)), "best_client_auc": float(np.nanmax(per)),
            **{f"client{k + 1}_auc": v for k, v in enumerate(per)}, "threshold": thr}
