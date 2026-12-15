"""Données et partitionnement entre participants (« banques »).

Partitions : IID ; déséquilibre de labels (taux de défaut différents, Dirichlet α) ;
déséquilibre de variables (clientèles différentes + unités monétaires différentes) ; tailles inégales.
"""
import numpy as np
import pandas as pd

from . import config as C

AMOUNT_COLS = ["LIMIT_BAL"] + [f"BILL_AMT{i}" for i in range(1, 7)] + [f"PAY_AMT{i}" for i in range(1, 7)]


def load_uci():
    df = pd.read_excel(C.RAW / "uci_credit_default.xls", header=1).set_index("ID")
    df = df.rename(columns={"PAY_0": "PAY_1", "default payment next month": "y"})
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    X = df.drop(columns=["y", "SEX"])
    X = pd.get_dummies(X, columns=["EDUCATION", "MARRIAGE"], drop_first=True, dtype=float)
    for c in AMOUNT_COLS:  # montants très asymétriques : transformation signée log1p
        X[c] = np.sign(X[c]) * np.log1p(np.abs(X[c]))
    return X.astype(np.float32), df["y"].values.astype(np.float32), df["AGE"].values


def load_bank():
    df = pd.read_csv(C.RAW / "bank_additional_full.csv", sep=";")
    y = (df["y"] == "yes").values.astype(np.float32)
    X = df.drop(columns=["y", "duration"])
    X = pd.get_dummies(X, drop_first=True, dtype=float)
    return X.astype(np.float32), y, df["age"].values


def partition(y, kind, n_clients=3, alpha=0.5, seed=C.SEED, age=None, rates=(0.40, 0.10, 0.22), sizes=None):
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = np.arange(n)
    if kind == "iid":
        rng.shuffle(idx)
        return np.array_split(idx, n_clients)
    if kind == "quantity":
        rng.shuffle(idx)
        sizes = sizes or [0.7, 0.2, 0.1]
        cuts = (np.cumsum(sizes)[:-1] * n).astype(int)
        return np.split(idx, cuts)
    if kind == "label_rates":
        # chaque participant a un taux de défaut cible (ex. 40 %, 10 %, 22 %) et une taille égale
        pos, neg = rng.permutation(idx[y == 1]), rng.permutation(idx[y == 0])
        m = n // n_clients
        out, ip, ineg = [], 0, 0
        for r in rates[:n_clients]:
            k = int(r * m)
            k = min(k, len(pos) - ip)
            out.append(np.r_[pos[ip:ip + k], neg[ineg:ineg + m - k]])
            ip, ineg = ip + k, ineg + m - k
        return out
    if kind == "dirichlet":
        out = [[] for _ in range(n_clients)]
        for c in (0, 1):
            ids = rng.permutation(idx[y == c])
            p = rng.dirichlet([alpha] * n_clients)
            cuts = (np.cumsum(p)[:-1] * len(ids)).astype(int)
            for k, part in enumerate(np.split(ids, cuts)):
                out[k] += part.tolist()
        return [np.array(o) for o in out]
    if kind == "feature":
        # clientèles d'âges différents (banque « jeunes », « actifs », « seniors »)
        q = np.quantile(age, np.linspace(0, 1, n_clients + 1))
        b = np.clip(np.searchsorted(q[1:-1], age, side="right"), 0, n_clients - 1)
        return [idx[b == k] for k in range(n_clients)]
    raise ValueError(kind)


def client_splits(parts, seed=C.SEED):
    """Chaque participant découpe localement ses données : 70 % train, 10 % validation, 20 % test."""
    rng = np.random.default_rng(seed)
    out = []
    for p in parts:
        p = rng.permutation(p)
        a, b = int(0.7 * len(p)), int(0.8 * len(p))
        out.append({"train": p[:a], "valid": p[a:b], "test": p[b:]})
    return out


def federated_standardisation(X, splits):
    """Moyenne et variance globales calculées à partir de statistiques agrégées (n, Σx, Σx²) envoyées par
    chaque participant : aucune donnée individuelle ne quitte la banque."""
    n, s1, s2 = 0, 0, 0
    for sp in splits:
        Z = X[sp["train"]]
        n, s1, s2 = n + len(Z), s1 + Z.sum(0), s2 + (Z ** 2).sum(0)
    mu = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - mu ** 2, 1e-8))
    return (X - mu) / sd


def apply_unit_shift(X, splits, cols_idx, factors=(1.0, 0.25, 4.0)):
    """Décalage de mesure propre à chaque banque (ex. devise différente) appliqué *après* standardisation
    locale manquante : simule une hétérogénéité de distribution des variables (cas d'usage de FedBN)."""
    X = X.copy()
    for sp, f in zip(splits, factors):
        for part in ("train", "valid", "test"):
            ids = sp[part]
            X[np.ix_(ids, cols_idx)] = X[np.ix_(ids, cols_idx)] * f + (f - 1.0)
    return X
