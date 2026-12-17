# Apprentissage fédéré et analyses préservant la confidentialité (risque de crédit)

Projet de portfolio Data Science. Plusieurs banques veulent un meilleur modèle de défaut de paiement, mais elles ne peuvent pas mettre leurs données clients en commun (secret bancaire, loi 09-08, RGPD). L'**apprentissage fédéré** entraîne un modèle commun en échangeant uniquement des paramètres. Le projet mesure ce qu'il coûte et ce qu'il rapporte, selon la façon dont les banques diffèrent entre elles. Il ajoute ensuite deux protections : la **confidentialité différentielle** et l'**agrégation sécurisée**.

## Données
| Jeu | Rôle | Taille |
|---|---|---|
| **UCI Default of Credit Card Clients** (Taïwan, 2005) | jeu principal : défaut de paiement le mois suivant | 30 000 clients, 23 variables, 22 % de défauts |
| **Bank Marketing** (UCI, Portugal) | réplication : souscription d'un dépôt à terme | 41 188 clients, 11 % de positifs |

*Pourquoi ces jeux ?*
- **UCI Default** : c'est un problème de crédit proche du métier, avec assez de clients pour simuler 3 à 20 banques.
- **Bank Marketing** : il vérifie que les conclusions ne tiennent pas à un seul jeu de données.
- **Jeux écartés** :
  - **Lending Club** : très volumineux, il n'apporterait pas d'hétérogénéité naturelle exploitable.
  - **Jeux médicaux FL (FLamby)** : hors du domaine bancaire.

## Simulation des banques
Chaque banque découpe ses propres données : 70 % pour l'entraînement, 10 % pour la validation et 20 % pour le test. Elle évalue le modèle **sur ses propres clients**.

| Scénario | Hétérogénéité simulée |
|---|---|
| IID | aucune (référence) |
| Labels | taux de défaut de 40 %, 10 % et 22 % selon la banque |
| Variables | clientèles d'âges différents, et montants exprimés dans des unités différentes (×1, ×0,25, ×4) |
| Tailles | 70 %, 20 % et 10 % des clients |
| Dirichlet α | répartition des classes de plus en plus déséquilibrée (α de 100 à 0,05), 5 banques |

**Standardisation fédérée** : chaque banque envoie seulement n, Σx et Σx². Aucune donnée individuelle ne quitte la banque.

**Critère principal : AUC moyenne par banque.** L'AUC calculée en mélangeant les scores de toutes les banques est trompeuse quand les taux de défaut diffèrent. Un modèle qui reconnaît *la banque*, et donc son taux de défaut, sans mieux classer *les clients* obtient une AUC poolée élevée.
- Dans le scénario labels, FedBN et les modèles locaux affichent 0,82 à 0,83 en AUC poolée, contre 0,77 à 0,78 en AUC moyenne par banque.
- Avec un α de Dirichlet de 0,05, FedBN atteint même 0,999 en AUC poolée.

Les deux valeurs sont publiées ; seule l'AUC par banque sert aux conclusions.

## Méthodes
- **Modèles** :
  - MLP (2 couches cachées, BatchNorm) ;
  - régression logistique (référence interprétable).
- **Références** :
  - modèle **centralisé** : borne supérieure, mais il suppose de partager les données ;
  - **local seul** : chaque banque entraîne son modèle de son côté.
- **Algorithmes fédérés** :
  - **FedAvg** : moyenne des poids pondérée par la taille de chaque banque.
  - **FedProx** (μ = 0,1) : un terme de proximité limite la dérive des modèles locaux.
  - **FedBN** : les couches BatchNorm restent locales, pour corriger les différences de distribution des variables.
- **Confidentialité différentielle** :
  - **DP-SGD** local, avec écrêtage des gradients par exemple (vmap PyTorch) et bruit gaussien ;
  - échantillonnage de Poisson ;
  - ε calculé avec le comptable RDP d'Opacus (δ = 1e-5), pour ε de 0,5 à 10.
- **Attaque d'inférence d'appartenance** : l'attaquant cherche à savoir si un client donné a servi à l'entraînement. Elle mesure le risque réel de fuite.
- **Agrégation sécurisée** :
  - masques aléatoires par paires de banques, qui s'annulent dans la somme (modulo 2^32, à la manière de Bonawitz et al., 2017) ;
  - le serveur ne voit jamais la mise à jour d'une banque prise isolément.
- **Plan d'expériences** :
  - 30 cycles de communication ;
  - 2 graines ;
  - variation du nombre de banques (3 à 20), de la participation partielle et du nombre d'époques locales.

## Résultats (MLP, AUC moyenne par banque, moyenne sur 2 graines)
| Scénario | Centralisé | Local seul | FedAvg | FedProx | FedBN |
|---|---|---|---|---|---|
| IID | 0,774 | 0,768 | 0,772 | **0,775** | 0,769 |
| Labels (40 / 10 / 22 %) | 0,780 | 0,773 | 0,773 | **0,777** | 0,771 |
| Variables (âge + unités) | 0,758 | 0,755 | 0,727 | 0,733 | **0,756** |
| Tailles (70 / 20 / 10 %) | 0,771 | 0,754 | 0,761 | **0,768** | 0,757 |

### Ce qu'il faut retenir
1. **Le fédéré atteint presque le centralisé.** Avec FedProx, l'écart est de 0 à 0,3 point d'AUC dans 3 scénarios sur 4. Il est obtenu sans déplacer de données, en échangeant 2,9 Mo sur 30 cycles. Pour la régression logistique, l'échange se limite à 19 Ko.
2. **Le gain est le plus net pour les petites banques.** Dans le scénario tailles, FedProx fait mieux que les modèles locaux : AUC moyenne 0,768 contre 0,754. Une banque qui n'a que 10 % des clients profite du savoir des autres.
3. **Chaque type d'hétérogénéité appelle son algorithme** :
   - **Variables mesurées différemment** (unités, clientèles) : FedAvg perd 3 points (0,727). **FedBN** corrige l'écart (0,756, contre 0,758 pour le centralisé), parce que chaque banque garde ses propres statistiques de normalisation.
   - **Nombreuses époques locales** : les modèles locaux dérivent. Avec 10 époques par cycle, FedAvg tombe à 0,712 tandis que **FedProx** tient à 0,752.
   - **Classes très déséquilibrées** (α ≤ 0,3) : FedAvg et FedProx sont plus robustes que FedBN. Sur ces banques presque sans défauts, l'AUC du pire participant devient instable (0,27 à 0,74).
4. **Plus de participants n'est pas toujours mieux.** Avec 20 banques très hétérogènes, la banque la moins bien servie tombe à 0,35 d'AUC. Il faut alors suivre l'**équité entre participants**, et pas seulement la moyenne. La participation partielle (20 à 70 % des banques par cycle) coûte peu : moins d'un point d'AUC, pour une communication divisée par 1,6 à 5.
5. **Le coût de la confidentialité différentielle est faible** : 1,6 point d'AUC pour ε = 2 (0,751 contre 0,767), et 2,4 points pour ε = 0,5.
   - Cet écart vient presque entièrement du **passage à l'entraînement DP-SGD**, pas du niveau de bruit : il apparaît dès ε = 10 (0,751) et ne bouge presque plus jusqu'à ε = 1 (0,749). La référence sans DP garde le BatchNorm, le momentum et un pas de 0,01, alors que les variantes DP utilisent l'écrêtage, l'échantillonnage de Poisson, un MLP sans BatchNorm et un pas de 0,05. Les 1,6 point mesurent donc le coût du pipeline DP complet ; le bruit seul coûte moins de 0,1 point entre ε = 10 et ε = 2.
   - L'attaque d'inférence d'appartenance reste proche du hasard même sans DP (AUC 0,51) : ce MLP régularisé mémorise peu.
   - La DP apporte donc surtout une **garantie formelle et vérifiable**, attendue par un régulateur, plutôt qu'une baisse mesurable du risque sur ce jeu.
6. **L'agrégation sécurisée est quasi gratuite** :
   - même AUC (0,766 contre 0,767) ;
   - erreur d'agrégation maximale de 2·10⁻⁵, due à la quantification ;
   - corrélation de 0,01 entre ce que voit le serveur et la vraie mise à jour d'une banque ;
   - environ 14 % de temps de calcul en plus.
7. **Réplication sur Bank Marketing** : le fédéré se situe à 0,3 à 0,8 point du centralisé, et l'AUC poolée est trompeuse dans le scénario labels (0,82 à 0,84 contre 0,79). En revanche, avec 3 banques de taille suffisante, les **modèles locaux font déjà aussi bien** que le fédéré (IID : 0,783 contre 0,779 pour FedProx ; variables : 0,789 contre 0,784). Le gain de la fédération dépend donc de la taille des participants : il apparaît surtout quand une banque a peu de données (point 2).

## Structure
```
federated_learning/
├── data/raw/                 # uci_credit_default.xls, bank_additional_full.csv
├── src/
│   ├── config.py             # cycles, époques locales, μ FedProx, δ
│   ├── data.py               # chargement, partitions (IID, labels, Dirichlet, variables, tailles), standardisation fédérée
│   ├── fl.py                 # MLP / logistique, entraînement local (FedProx, DP-SGD), FedAvg / FedBN, évaluation par banque
│   └── privacy.py            # agrégation sécurisée, comptable RDP, attaque d'inférence d'appartenance
├── run_pipeline.py           # expériences E1 à E8 (≈ 23 min sur 4 CPU ; --fast ≈ 5 min)
├── dashboard/app.py          # tableau de bord Streamlit (7 onglets)
├── notebooks/                # 01 → 04, exécutés
├── reports/                  # figures, tables, results.json
└── tests/
```

## Reproduire
```bash
pip install -r requirements.txt
python run_pipeline.py            # ou --fast
python tools/build_notebooks.py && jupyter nbconvert --execute --inplace notebooks/*.ipynb
streamlit run dashboard/app.py
pytest -q
```

## Limites
- **Simulation** : les banques sont simulées en découpant un même jeu de données. Entre de vraies banques, les variables, les définitions du défaut et les périodes différeraient davantage. Il faudrait alors un alignement préalable : schéma commun et définition commune du défaut.
- **Agrégation sécurisée simplifiée** : elle ne gère pas les abandons de participants en cours de cycle, et les clés partagées sont simulées au lieu d'être établies par Diffie-Hellman.
- **Garantie de confidentialité** : ε est calculé par banque, au niveau de l'exemple, c'est-à-dire du client. Une garantie au niveau de la banque entière demanderait une DP côté serveur.
- **Attaque simple** : l'attaque d'inférence d'appartenance utilisée (seuil sur la perte) est simple. Des attaques plus fortes (shadow models, LiRA) pourraient révéler davantage.
