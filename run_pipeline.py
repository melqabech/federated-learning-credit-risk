"""Expériences Federated Learning & Privacy-Preserving Analytics.

Usage : python run_pipeline.py [--fast]
"""
import argparse
import json
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src import data as D
from src import fl as F
from src import privacy as PV

warnings.filterwarnings("ignore")
PAL = ["#2a6f97", "#e07a5f", "#3d405b", "#81b29a", "#f2cc8f", "#9c6644", "#6d597a", "#b56576"]
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
                     "font.size": 9.5, "axes.titleweight": "bold", "axes.prop_cycle": matplotlib.cycler(color=PAL)})
T0 = time.time()
R = {}


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIG / name, bbox_inches="tight")
    plt.close(fig)


def tab(df, name):
    df.to_csv(C.TAB / f"{name}.csv", index=False)
    return df


def prepare(Xdf, y, age, kind, n_clients=3, alpha=0.5, seed=C.SEED, unit_shift=False, rates=(0.40, 0.10, 0.22)):
    parts = D.partition(y, kind, n_clients, alpha, seed, age=age, rates=rates)
    splits = D.client_splits(parts, seed)
    X = D.federated_standardisation(Xdf.values, splits).astype(np.float32)
    if unit_shift:
        cols = [Xdf.columns.get_loc(c) for c in D.AMOUNT_COLS if c in Xdf.columns]
        X = D.apply_unit_shift(X, splits, cols).astype(np.float32)
    return X, splits


def client_profile(y, splits):
    return [{"client": k + 1, "n": len(np.concatenate(list(s.values()))), "default_rate": float(y[np.concatenate(list(s.values()))].mean())} for k, s in enumerate(splits)]


def compare_methods(X, y, splits, seed, rounds, model_kind="mlp", methods=("centralisé", "local seul", "FedAvg", "FedProx", "FedBN")):
    rows, hists = [], {}
    for meth in methods:
        t = time.time()
        if meth == "centralisé":
            m = F.train_centralised(X, y, splits, model_kind, epochs=max(10, rounds // 2), seed=seed)
            models, info = [m] * len(splits), {"bytes_total": 0, "params": F.n_params(m)}
        elif meth == "local seul":
            models = [F.train_centralised(X, y, splits, model_kind, epochs=max(10, rounds // 2), seed=seed, idx=s["train"]) for s in splits]
            info = {"bytes_total": 0, "params": F.n_params(models[0])}
        else:
            algo = {"FedAvg": "fedavg", "FedProx": "fedprox", "FedBN": "fedbn"}[meth]
            if algo == "fedbn" and model_kind != "mlp":
                continue
            models, h, info = F.run_federated(X, y, splits, algo, model_kind, rounds=rounds, seed=seed)
            hists[meth] = h
        ev = F.evaluate_models(models, X, y, splits)
        rows.append({"method": meth, "model": model_kind, "seed": seed, **ev, "comm_MB": info["bytes_total"] / 1e6, "fit_s": time.time() - t})
    return rows, hists


def main(fast):
    rounds = 15 if fast else C.ROUNDS
    seeds = (0,) if fast else C.SEEDS
    Xu, yu, age_u = D.load_uci()
    Xb, yb, age_b = D.load_bank()
    R["data"] = {"uci": {"n": len(yu), "d": Xu.shape[1], "default_rate": float(yu.mean())}, "bank": {"n": len(yb), "d": Xb.shape[1], "rate": float(yb.mean())}}

    # ---------- E1 : centralisé vs fédéré selon le type d'hétérogénéité ----------
    log("E1 — comparaison des méthodes (UCI, 3 banques)")
    scen = {"IID": dict(kind="iid"), "labels (40 % / 10 % / 22 % de défauts)": dict(kind="label_rates"),
            "variables (âge + unités monétaires)": dict(kind="feature", unit_shift=True), "tailles (70 / 20 / 10 %)": dict(kind="quantity")}
    rows, profiles, conv = [], [], {}
    for sname, kw in scen.items():
        for seed in seeds:
            X, splits = prepare(Xu, yu, age_u, seed=seed, **kw)
            if seed == seeds[0]:
                profiles += [{"scenario": sname, **p} for p in client_profile(yu, splits)]
            for mk in ("mlp", "logit"):
                rr, hh = compare_methods(X, yu, splits, seed, rounds, mk, methods=("centralisé", "local seul", "FedAvg", "FedProx", "FedBN") if mk == "mlp" else ("centralisé", "FedAvg"))
                rows += [{"scenario": sname, **r} for r in rr]
                if seed == seeds[0] and mk == "mlp":
                    conv[sname] = hh
        log(f"  {sname} terminé")
    e1 = tab(pd.DataFrame(rows), "e1_methods_by_scenario")
    tab(pd.DataFrame(profiles), "e1_client_profiles")
    s1 = e1.groupby(["scenario", "model", "method"], sort=False).agg(auc=("mean_client_auc", "mean"), auc_sd=("mean_client_auc", "std"), auc_pooled=("global_auc", "mean"), f1=("global_f1", "mean"),
                                                                     worst_client=("worst_client_auc", "mean"), comm_MB=("comm_MB", "mean")).reset_index()
    tab(s1, "e1_summary")
    R["e1"] = s1.round(4).to_dict("records")

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.4))
    sm = s1[s1.model == "mlp"]
    meths = ["centralisé", "local seul", "FedAvg", "FedProx", "FedBN"]
    x = np.arange(len(scen))
    for k, mth in enumerate(meths):
        d = sm[sm.method == mth].set_index("scenario").reindex(list(scen))
        ax[0].bar(x + (k - 2) * 0.16, d.auc, 0.16, yerr=d.auc_sd.fillna(0), label=mth, capsize=2)
        ax[1].bar(x + (k - 2) * 0.16, d.worst_client, 0.16, label=mth)
    for a, t in zip(ax, ("AUC moyenne par banque (tests locaux)", "AUC du participant le moins bien servi")):
        a.set_xticks(x, [s.replace(" (", "\n(") for s in scen], fontsize=8)
        a.set_ylim(0.6, 0.8)
        a.set_title(t)
    ax[0].legend(fontsize=8, ncol=3)
    save(fig, "01_methods_by_scenario.png")

    fig, ax = plt.subplots(1, len(conv), figsize=(15, 3.6), sharey=True)
    for a, (sname, hh) in zip(ax, conv.items()):
        for mth, h in hh.items():
            d = pd.DataFrame(h)
            a.plot(d["round"], d.valid_auc, "o-", ms=3, label=mth)
        cen = sm[(sm.scenario == sname) & (sm.method == "centralisé")].auc.iloc[0]
        a.axhline(cen, color="k", ls="--", lw=1, label="centralisé (test)")
        a.set(title=sname, xlabel="cycle de communication")
    ax[0].set_ylabel("AUC validation")
    ax[0].legend(fontsize=7)
    save(fig, "02_convergence.png")

    # ---------- E2 : intensité de l'hétérogénéité (Dirichlet) ----------
    log("E2 — balayage Dirichlet α (5 banques)")
    rows, lab_dist = [], []
    for a_ in ((0.1, 1.0, 100.0) if fast else (0.05, 0.1, 0.3, 1.0, 10.0, 100.0)):
        for seed in seeds:
            X, splits = prepare(Xu, yu, age_u, kind="dirichlet", n_clients=5, alpha=a_, seed=seed)
            if seed == seeds[0]:
                lab_dist += [{"alpha": a_, **p} for p in client_profile(yu, splits)]
            rr, _ = compare_methods(X, yu, splits, seed, rounds, "mlp", methods=("centralisé", "FedAvg", "FedProx", "FedBN"))
            rows += [{"alpha": a_, **r} for r in rr]
    e2 = tab(pd.DataFrame(rows), "e2_dirichlet_sweep")
    tab(pd.DataFrame(lab_dist), "e2_client_label_distribution")
    s2 = e2.groupby(["alpha", "method"]).agg(auc=("mean_client_auc", "mean"), auc_pooled=("global_auc", "mean"), worst=("worst_client_auc", "mean")).reset_index()
    R["e2"] = s2.round(4).to_dict("records")
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    for mth in s2.method.unique():
        d = s2[s2.method == mth]
        ax[0].plot(d.alpha, d.auc, "o-", label=mth)
        ax[1].plot(d.alpha, d.worst, "o-", label=mth)
    for a, t in zip(ax, ("AUC moyenne par banque", "AUC du pire participant")):
        a.set_xscale("log")
        a.set(xlabel="α de Dirichlet (petit = très hétérogène)", title=t)
    ax[0].legend(fontsize=8)
    save(fig, "03_heterogeneity_sweep.png")

    # ---------- E3 : nombre de participants et coût de communication ----------
    log("E3 — nombre de participants et communication")
    rows = []
    for K in ((3, 10) if fast else (3, 5, 10, 20)):
        for kind in ("iid", "dirichlet"):
            X, splits = prepare(Xu, yu, age_u, kind=kind, n_clients=K, alpha=0.5, seed=0)
            models, h, info = F.run_federated(X, yu, splits, "fedavg", "mlp", rounds=rounds, seed=0)
            ev = F.evaluate_models(models, X, yu, splits)
            hd = pd.DataFrame(h)
            target = 0.99 * hd.valid_auc.max()
            r99 = int(hd.loc[hd.valid_auc >= target, "round"].iloc[0])
            rows.append({"n_clients": K, "partition": kind, **ev, "comm_MB": info["bytes_total"] / 1e6, "rounds_to_99pct": r99,
                         "MB_to_99pct": info["bytes_total"] / 1e6 * r99 / rounds, "elapsed_s": info["elapsed_s"], "params": info["params"]})
    e3 = tab(pd.DataFrame(rows), "e3_clients_communication")
    R["e3"] = e3.round(4).to_dict("records")

    # ---------- E4 : disponibilité partielle et E5 : époques locales ----------
    log("E4/E5 — participation partielle et époques locales")
    rows = []
    X10, s10 = prepare(Xu, yu, age_u, kind="dirichlet", n_clients=10, alpha=0.5, seed=0)
    for part in (1.0, 0.7, 0.4, 0.2):
        for algo in ("fedavg", "fedprox"):
            models, h, info = F.run_federated(X10, yu, s10, algo, "mlp", rounds=rounds, participation=part, seed=0)
            rows.append({"experiment": "participation", "value": part, "algo": algo, **F.evaluate_models(models, X10, yu, s10), "comm_MB": info["bytes_total"] / 1e6})
    X3, s3 = prepare(Xu, yu, age_u, kind="label_rates", seed=0)
    for E_ in ((1, 5) if fast else (1, 2, 5, 10)):
        for algo in ("fedavg", "fedprox"):
            models, h, info = F.run_federated(X3, yu, s3, algo, "mlp", rounds=rounds, local_epochs=E_, seed=0)
            rows.append({"experiment": "local_epochs", "value": E_, "algo": algo, **F.evaluate_models(models, X3, yu, s3), "comm_MB": info["bytes_total"] / 1e6})
    e45 = tab(pd.DataFrame(rows), "e4_e5_participation_local_epochs")
    R["e4_e5"] = e45[["experiment", "value", "algo", "mean_client_auc", "global_auc", "worst_client_auc", "comm_MB"]].round(4).to_dict("records")
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for algo in ("fedavg", "fedprox"):
        d = e45[(e45.experiment == "participation") & (e45.algo == algo)]
        ax[0].plot(d.value, d.mean_client_auc, "o-", label=algo)
        d = e45[(e45.experiment == "local_epochs") & (e45.algo == algo)]
        ax[1].plot(d.value, d.mean_client_auc, "o-", label=algo)
    ax[0].set(xlabel="Probabilité de participation par cycle (10 banques)", ylabel="AUC moyenne par banque", title="Disponibilité des participants")
    ax[1].set(xlabel="Époques locales par cycle (hétérogénéité de labels)", title="Dérive des clients (client drift)")
    ax[0].legend()
    for kind in ("iid", "dirichlet"):
        d = e3[e3.partition == kind]
        ax[2].plot(d.n_clients, d.comm_MB, "o-", label=f"{kind} — volume total")
    ax[2].set(xlabel="Nombre de participants", ylabel="Mo échangés", title=f"Coût de communication ({rounds} cycles)")
    ax[2].legend(fontsize=8)
    save(fig, "04_participation_epochs_communication.png")

    # ---------- E6 : confidentialité différentielle ----------
    log("E6 — confidentialité différentielle (DP-SGD local)")
    Xd, sd_ = prepare(Xu, yu, age_u, kind="label_rates", seed=0)
    rows = []
    n_min = min(len(s["train"]) for s in sd_)
    q = C.BATCH / n_min
    dp_rounds = 10 if fast else 30
    steps = int(np.ceil(1 / q)) * C.LOCAL_EPOCHS * dp_rounds
    tr_all = np.concatenate([s["train"] for s in sd_])
    te_all = np.concatenate([s["test"] for s in sd_])
    for eps in ((np.inf, 2.0) if fast else (np.inf, 10.0, 5.0, 2.0, 1.0, 0.5)):
        for mk in ("mlp", "logit"):
            if np.isinf(eps):
                dp = None
                models, h, info = F.run_federated(Xd, yu, sd_, "fedavg", mk, rounds=dp_rounds, seed=0, lr=0.05 if mk == "logit" else C.LR)
                sigma = 0.0
            else:
                sigma = PV.sigma_for_epsilon(eps, q, steps, C.DELTA)
                dp = {"clip": 1.0, "sigma": sigma}
                models, h, info = F.run_federated(Xd, yu, sd_, "fedavg", mk, rounds=dp_rounds, seed=0, dp=dp, lr=0.05)
            ev = F.evaluate_models(models, Xd, yu, sd_)
            mia = PV.membership_inference(lambda Z: F.predict(models[0], Z), Xd[tr_all], yu[tr_all], Xd[te_all], yu[te_all])
            rows.append({"epsilon": eps, "model": mk, "sigma": sigma, "mean_client_auc": ev["mean_client_auc"], "global_auc": ev["global_auc"], "global_f1": ev["global_f1"], "worst_client_auc": ev["worst_client_auc"], "mia_auc": mia})
            log(f"  ε={eps} {mk}: AUC {ev['mean_client_auc']:.4f} | MIA {mia:.3f} | σ={sigma:.2f}")
    e6 = tab(pd.DataFrame(rows), "e6_differential_privacy")
    # Référence de fuite : modèle volontairement sur-ajusté (grand MLP, petit échantillon) — montre ce que l'attaque mesure
    small = sd_[1]["train"][:800]
    Xo = Xd
    big = F.MLP(Xo.shape[1], hidden=(256, 256), bn=False)
    import torch
    torch.manual_seed(0)
    big, _ = F.local_train(big, Xo[small], yu[small], 300, 0.05)
    mia_over = PV.membership_inference(lambda Z: F.predict(big, Z), Xo[small], yu[small], Xo[te_all], yu[te_all], n=800)
    R["e6"] = {"sample_rate": q, "steps": steps, "delta": C.DELTA, "rows": e6.round(4).to_dict("records"), "mia_overfit_reference": mia_over}
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    for mk in ("mlp", "logit"):
        d = e6[e6.model == mk]
        xs = d.epsilon.replace(np.inf, 30)
        ax[0].plot(xs, d.mean_client_auc, "o-", label=mk)
        ax[1].plot(xs, d.mia_auc, "o-", label=mk)
    ax[1].axhline(mia_over, color=PAL[1], ls="--", label="modèle sur-ajusté (référence)")
    ax[1].axhline(0.5, color="k", ls=":", lw=1)
    for a in ax:
        a.set_xscale("log")
        a.set_xticks([0.5, 1, 2, 5, 10, 30], ["0,5", "1", "2", "5", "10", "∞"])
        a.set_xlabel("budget ε (δ = 1e-5), petit = plus protecteur")
    ax[0].set(ylabel="AUC moyenne par banque", title="Compromis confidentialité / performance (FedAvg + DP-SGD)")
    ax[1].set(ylabel="AUC de l'attaque", title="Attaque d'inférence d'appartenance")
    ax[0].legend()
    ax[1].legend(fontsize=8)
    save(fig, "05_differential_privacy.png")

    # ---------- E7 : agrégation sécurisée ----------
    log("E7 — agrégation sécurisée")
    sa = PV.SecureAggregator()
    m_sa, h_sa, info_sa = F.run_federated(X3, yu, s3, "fedavg", "mlp", rounds=rounds, seed=0, secure_agg=sa)
    m_pl, h_pl, info_pl = F.run_federated(X3, yu, s3, "fedavg", "mlp", rounds=rounds, seed=0)
    ev_sa, ev_pl = F.evaluate_models(m_sa, X3, yu, s3), F.evaluate_models(m_pl, X3, yu, s3)
    sal = tab(pd.DataFrame(sa.log), "e7_secure_aggregation_log")
    R["e7"] = {"auc_plain": ev_pl["mean_client_auc"], "auc_secure": ev_sa["mean_client_auc"], "max_abs_aggregation_error": float(sal.max_abs_error.max()),
               "mean_corr_masked_vs_true": float(sal.mean_abs_corr_masked_vs_true.mean()), "overhead_s_per_round": float(sal.overhead_s.mean()),
               "time_plain_s": info_pl["elapsed_s"], "time_secure_s": info_sa["elapsed_s"]}
    log(f"  {R['e7']}")

    # ---------- E8 : réplication sur Bank Marketing ----------
    log("E8 — réplication Bank Marketing")
    rows = []
    for sname, kw in {"IID": dict(kind="iid"), "labels (20 % / 4 % / 10 %)": dict(kind="label_rates", rates=(0.20, 0.04, 0.10)),
                      "variables (âge)": dict(kind="feature")}.items():
        for seed in seeds[:2]:
            X, splits = prepare(Xb, yb, age_b, seed=seed, **kw)
            rr, _ = compare_methods(X, yb, splits, seed, rounds, "mlp")
            rows += [{"scenario": sname, **r} for r in rr]
    e8 = tab(pd.DataFrame(rows), "e8_bank_marketing")
    s8 = e8.groupby(["scenario", "method"], sort=False).agg(auc=("mean_client_auc", "mean"), auc_pooled=("global_auc", "mean"), worst=("worst_client_auc", "mean")).reset_index()
    R["e8"] = s8.round(4).to_dict("records")

    # ---------- Tableau de synthèse centralisé vs fédéré ----------
    lab = s1[(s1.model == "mlp") & (s1.scenario.str.startswith("labels"))].set_index("method")
    synth = pd.DataFrame([
        {"critère": "AUC moyenne par banque (taux de défaut hétérogènes)", "centralisé": lab.loc["centralisé", "auc"], "fédéré (meilleur)": lab.loc[["FedAvg", "FedProx", "FedBN"], "auc"].max()},
        {"critère": "AUC du pire participant", "centralisé": lab.loc["centralisé", "worst_client"], "fédéré (meilleur)": lab.loc[["FedAvg", "FedProx", "FedBN"], "worst_client"].max()},
        {"critère": "Mo échangés", "centralisé": 0.0, "fédéré (meilleur)": lab.loc["FedAvg", "comm_MB"]},
        {"critère": "Données brutes centralisées", "centralisé": "oui", "fédéré (meilleur)": "non"},
        {"critère": "AUC avec DP ε = 2 (MLP)", "centralisé": np.nan, "fédéré (meilleur)": e6[(e6.model == "mlp") & (e6.epsilon == 2.0)].mean_client_auc.iloc[0] if (e6.epsilon == 2.0).any() else np.nan},
    ])
    tab(synth, "synthesis_central_vs_federated")
    R["runtime_s"] = round(time.time() - T0, 1)
    (C.ROOT / "reports" / "results.json").write_text(json.dumps(R, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log("Terminé")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    main(ap.parse_args().fast)
