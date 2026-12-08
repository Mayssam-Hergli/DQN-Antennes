# DQN-Antennes — Minimisation du SSL d'un réseau d'antennes circulaire par apprentissage par renforcement profond

## Le projet en 5 lignes
1. On reprend le réseau d'antennes du cours : 5 anneaux concentriques, 0 à 10 éléments par anneau, 2,45 GHz, r0 = 0,2λ, Δr = 0,5λ.
2. Le problème : pour un angle de pointage `theta0` et un nombre total d'éléments `N_tot` (donc un gain G = 20·log10(N_tot) fixé),
   trouver la répartition des éléments entre les anneaux qui donne le **SSL** (niveau du lobe secondaire, en dB) **le plus bas possible**.
3. Un agent **DQN** (Deep Q-Network, PyTorch) déplace les éléments d'un anneau à l'autre, pas à pas, et apprend quels déplacements font baisser le SSL.
4. Le diagramme de rayonnement, le gain, le SSL et le HPBW sont toujours calculés avec **le code du professeur** (`calcul_AF_performance_metrics`).
5. L'agent est comparé à l'optimum exact (recherche exhaustive), à une recherche aléatoire et à une recherche locale gloutonne, à budget égal.

## Équipe
Eya Hammami, Isra Abessy, Mayssam Hergli, Malek Soltany, Senda Derouiche, Adem Gharbi, Mowafak Jendli.

Encadrant : **Pr. Naoufel Ismail** — INSAT, année universitaire 2026/2027.

## Organisation du dépôt
```
DQN-Antennes/
├── README.md              ← ce fichier
├── EXPLICATIONS.md        ← explication détaillée de chaque fichier (pour la soutenance)
├── JOURNAL.md             ← journal de bord : ce qui a été fait à chaque module
├── RAPPORT.md             ← rapport de synthèse : démarche, essais, résultat final
├── requirements.txt       ← dépendances Python (versions figées)
├── prof/                  ← scripts originaux du professeur (jamais modifiés)
├── livrable/              ← scripts livrés, à lancer dans l'ordre
│   ├── cas_test_RL.py         ← cas de test + optimum exact par recherche exhaustive
│   ├── DQN_training.py        ← entraînement de l'agent DQN
│   └── test_model_DQN.py      ← évaluation de l'agent face aux références
├── outils/                ← vérifications pour le développement (non livrées) + preparer_livraison.py
└── livraison/             ← dossier et zip à envoyer au professeur (construits, non versionnés)
```

## Installation (Windows, PowerShell)
```powershell
python -m venv .venv
# avec une carte NVIDIA (entraînement sur GPU, CUDA 13.2) :
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
# sans carte NVIDIA (le script bascule tout seul sur le CPU) :
# .\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Comment lancer
Depuis le dossier `livrable/`, dans l'ordre :
```powershell
cd livrable
..\.venv\Scripts\python.exe cas_test_RL.py      # 1. cas de test + optimum exhaustif + références (≈ 15 min)
..\.venv\Scripts\python.exe DQN_training.py     # 2. entraînement de l'agent DQN (≈ 20 min sur GPU)
..\.venv\Scripts\python.exe test_model_DQN.py    # 3. évaluation sur les cas de test, comparaison aux références, figures (≈ 2 min)
```

Vérifications de développement (dossier `outils/`) :
```powershell
.\.venv\Scripts\python.exe outils\verifier_env.py            # tests de l'environnement (≈ 2 s)
.\.venv\Scripts\python.exe outils\verifier_blocs_communs.py  # copies des blocs communs identiques
.\.venv\Scripts\python.exe outils\verifier_cas_test.py      # contrôle des fichiers de cas_test_RL.py (≈ 8 s)
.\.venv\Scripts\python.exe outils\verifier_entrainement_DQN.py  # contrôle de l'entraînement DQN (≈ 25 s)
.\.venv\Scripts\python.exe outils\verifier_test_DQN.py      # contrôle de l'évaluation : re-mesure des architectures du DQN (≈ 25 s)
```

## Préparer la livraison (zip pour le professeur)
Après les 3 scripts de `livrable/` :
```powershell
.\.venv\Scripts\python.exe outils\preparer_livraison.py   # → livraison\DQN-Antennes_livrable.zip
```
Le zip contient un seul dossier `livrable/` : les 3 scripts, les sorties de `cas_test_RL.py` et le modèle entraîné (`dqn_model.pth`,
`dqn_config.json`). `python test_model_DQN.py` y redonne directement nos résultats ; les 3 scripts peuvent aussi être relancés dans l'ordre.
