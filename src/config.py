from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"
for p in (FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
ROUNDS = 30
LOCAL_EPOCHS = 2
BATCH = 128
LR = 0.01
FEDPROX_MU = 0.1
DELTA = 1e-5          # δ de la confidentialité différentielle
SEEDS = (0, 1)     # répétitions pour les intervalles
