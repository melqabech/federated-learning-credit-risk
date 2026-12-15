"""Tableau de bord des expériences d'apprentissage fédéré — streamlit run dashboard/app.py

Lit les tables produites par run_pipeline.py (reports/tables) : comparaison centralisé / local / fédéré,
hétérogénéité, communication, confidentialité différentielle, agrégation sécurisée, réplication Bank Marketing.
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "reports" / "tables"
R = json.loads((ROOT / "reports" / "results.json").read_text())
st.set_page_config(page_title="Apprentissage fédéré — risque de crédit", layout="wide")
st.title("Apprentissage fédéré et analyses préservant la confidentialité")
st.caption("Plusieurs banques entraînent ensemble un modèle de défaut de paiement sans partager leurs données clients "
           "(UCI Default of Credit Card Clients, réplication sur Bank Marketing). Critère principal : AUC moyenne par banque, "
           "chaque banque évaluant le modèle sur ses propres clients.")


def t(name):
    return pd.read_csv(T / f"{name}.csv")


tabs = st.tabs(["Synthèse", "Méthodes × hétérogénéité", "Intensité de l'hétérogénéité", "Participants et communication",
                "Confidentialité différentielle", "Agrégation sécurisée", "Bank Marketing"])

with tabs[0]:
    syn = t("synthesis_central_vs_federated")
    st.dataframe(syn, hide_index=True, width="stretch")
    e7 = R.get("e7", {})
    c = st.columns(3)
    c[0].metric("AUC avec agrégation sécurisée", f"{e7.get('auc_secure', float('nan')):.3f}", f"{e7.get('auc_secure', 0) - e7.get('auc_plain', 0):+.4f} vs clair")
    c[1].metric("Erreur max. d'agrégation", f"{e7.get('max_abs_aggregation_error', float('nan')):.1e}")
    e6 = t("e6_differential_privacy")
    if len(e6):
        c[2].metric("AUC de l'attaque d'appartenance (sans DP)", f"{e6[e6.epsilon == float('inf')].mia_auc.mean():.3f}", "0,5 = hasard", delta_color="off")

with tabs[1]:
    s1 = t("e1_summary")
    model = st.radio("Modèle", sorted(s1.model.unique()), horizontal=True)
    d = s1[s1.model == model]
    st.plotly_chart(px.bar(d, x="scenario", y="auc", color="method", barmode="group", error_y="auc_sd",
                           labels={"auc": "AUC moyenne par banque", "scenario": ""}), width="stretch")
    st.plotly_chart(px.bar(d, x="scenario", y="worst_client", color="method", barmode="group",
                           labels={"worst_client": "AUC du participant le moins bien servi", "scenario": ""}), width="stretch")
    st.dataframe(d.round(4), hide_index=True, width="stretch")
    st.subheader("Profil des participants")
    st.dataframe(t("e1_client_profiles"), hide_index=True)

with tabs[2]:
    e2 = t("e2_dirichlet_sweep")
    s2 = e2.groupby(["alpha", "method"], as_index=False)[["mean_client_auc", "worst_client_auc", "global_auc"]].mean()
    col = st.selectbox("Indicateur", ["mean_client_auc", "worst_client_auc", "global_auc"],
                       format_func={"mean_client_auc": "AUC moyenne par banque", "worst_client_auc": "AUC du pire participant",
                                    "global_auc": "AUC poolée (biaisée si taux de défaut différents)"}.get)
    st.plotly_chart(px.line(s2, x="alpha", y=col, color="method", markers=True, log_x=True,
                            labels={"alpha": "α de Dirichlet (petit = très hétérogène)"}), width="stretch")
    st.dataframe(t("e2_client_label_distribution"), hide_index=True)

with tabs[3]:
    st.dataframe(t("e3_clients_communication").dropna(axis=1, how="all").round(4), hide_index=True, width="stretch")
    e45 = t("e4_e5_participation_local_epochs")
    for exp, lab in (("participation", "Probabilité de participation par cycle"), ("local_epochs", "Époques locales par cycle")):
        d = e45[e45.experiment == exp]
        st.plotly_chart(px.line(d, x="value", y="mean_client_auc", color="algo", markers=True,
                                labels={"value": lab, "mean_client_auc": "AUC moyenne par banque"}), width="stretch")

with tabs[4]:
    e6 = t("e6_differential_privacy")
    e6["ε"] = e6.epsilon.astype(str)
    st.plotly_chart(px.line(e6, x="ε", y="mean_client_auc", color="model", markers=True,
                            labels={"mean_client_auc": "AUC moyenne par banque"}), width="stretch")
    st.dataframe(e6.round(4), hide_index=True, width="stretch")
    st.info("ε est calculé avec le comptable RDP d'Opacus pour chaque banque (δ = 1e-5). L'AUC de l'attaque d'inférence d'appartenance "
            "proche de 0,5 signifie que l'attaquant ne distingue pas les clients d'entraînement des autres.")

with tabs[5]:
    st.dataframe(t("e7_secure_aggregation_log").round(6), hide_index=True, width="stretch")
    st.json(R.get("e7", {}))

with tabs[6]:
    e8 = t("e8_bank_marketing")
    s8 = e8.groupby(["scenario", "method"], as_index=False, sort=False)[["mean_client_auc", "worst_client_auc"]].mean()
    st.plotly_chart(px.bar(s8, x="scenario", y="mean_client_auc", color="method", barmode="group",
                           labels={"mean_client_auc": "AUC moyenne par banque", "scenario": ""}), width="stretch")
    st.dataframe(s8.round(4), hide_index=True, width="stretch")
