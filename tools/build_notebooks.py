"""Notebooks de présentation. Usage : python tools/build_notebooks.py && jupyter nbconvert --execute --inplace notebooks/*.ipynb"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbbuild import build, code, md  # noqa: E402

NB = Path(__file__).resolve().parents[1] / "notebooks"
build(NB, "01_centralise_vs_federe.ipynb", [
    md("# 1. Centralisé, local seul ou fédéré ?\n\n3 banques simulées à partir d'UCI Default of Credit Card Clients (30 000 clients), 4 scénarios d'hétérogénéité. "
       "Critère principal : **AUC moyenne par banque** (chaque banque évalue le modèle sur ses propres clients de test). "
       "L'AUC poolée (`auc_pooled`) mélange les scores de banques aux taux de défaut différents : elle récompense un modèle qui reconnaît la banque plutôt que le risque, on la donne pour information."),
    code('tab("e1_client_profiles")'),
    code('tab("e1_summary").round(4)'),
    code('fig("01_methods_by_scenario.png")'),
    code('fig("02_convergence.png")'),
    code('tab("synthesis_central_vs_federated")'),
])
build(NB, "02_heterogeneite_et_communication.ipynb", [
    md("# 2. Intensité de l'hétérogénéité, nombre de participants, disponibilité, époques locales"),
    code('e2 = tab("e2_dirichlet_sweep"); e2.groupby(["alpha", "method"])[["mean_client_auc", "worst_client_auc", "global_auc"]].mean().round(4)'),
    code('fig("03_heterogeneity_sweep.png")'),
    code('tab("e3_clients_communication").dropna(axis=1, how="all").round(4)'),
    code('tab("e4_e5_participation_local_epochs")[["experiment", "value", "algo", "mean_client_auc", "worst_client_auc", "comm_MB"]].round(4)'),
    code('fig("04_participation_epochs_communication.png")'),
])
build(NB, "03_confidentialite.ipynb", [
    md("# 3. Confidentialité : DP-SGD, attaque d'inférence d'appartenance, agrégation sécurisée"),
    code('tab("e6_differential_privacy").round(4)'),
    code('fig("05_differential_privacy.png")'),
    md("Agrégation sécurisée (masques par paires, modulo 2^32) : le serveur ne voit que des vecteurs aléatoires, la somme est exacte à la quantification près."),
    code('R["e7"]'),
    code('tab("e7_secure_aggregation_log").head(10)'),
])
build(NB, "04_replication_bank_marketing.ipynb", [
    md("# 4. Réplication sur Bank Marketing (41 188 clients, souscription d'un dépôt à terme)"),
    code('e8 = tab("e8_bank_marketing"); e8.groupby(["scenario", "method"], sort=False)[["mean_client_auc", "worst_client_auc", "global_auc"]].mean().round(4)'),
])
print("ok")
