# Journal de bord (ajout uniquement, on n'efface rien)

## Module 0 — Squelette du dépôt (2026-11-24)
**Fait :**
- Dossiers `livrable/` et `outils/` (avec `.gitkeep`), `README.md`, `requirements.txt`, `.gitignore`, `JOURNAL.md`, `EXPLICATIONS.md`.
- Environnement virtuel `.venv` (Python 3.12.10) avec torch 2.15.0 (CPU), numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2.
- `EXPLICATIONS.md` : introduction à l'apprentissage par renforcement en mots simples, avec des exemples tirés de notre problème d'antennes.

**Décisions :**
- PyTorch en version **CPU** : le réseau Q est minuscule (9 → 128 → 128 → 20), le GPU n'apporte rien, et le coût du projet est dominé par le calcul du SSL (NumPy).
- Seuls les scripts `.py` du professeur sont versionnés ; ses données (`.npy`, `.mat`, `.npz`, `.pth`) restent sur le disque mais sont ignorées par git, comme tous les fichiers générés (règle CLAUDE.md §9).

## Module 1 — L'environnement (2026-11-24)
**Fait :**
- `outils/env_antennes.py` avec 4 BLOCS COMMUNS : `parametres_physiques`, `calcul_AF_performance_metrics` (copie exacte du professeur),
  `mesurer` (fixe la globale `theta0` puis appelle la fonction du professeur), `environnement` (classe `EnvReseauAntennes`).
- `outils/verifier_env.py` (vérifications a à f) et `outils/verifier_blocs_communs.py` (copies identiques + fonction du professeur à l'octet près).

**Résultats des vérifications (sortie réelle) :** 8/8 PASS.
- a. Cas du cours `[6,6,6,5,5]`, θ0 = 112,36° : G = 28,9431 dB, SSL = −9,5801 dB, HPBW = 76,7568° (attendu 28,94 / −9,58 / 76,76).
- b. 1000 coups aléatoires : N_tot conservé, anneaux dans 0..10, écart max de G dans un épisode = 2,68·10⁻⁴ dB.
- c. 14 actions invalides depuis `[0,10,10,0,0]` : état inchangé, récompense −0,1.
- d. 20 coups valides : récompense = SSL_avant − SSL_après (recalcul sans cache, écart < 1e-12).
- e. 420 états : 9 valeurs finies ; SSL/30 ∈ [−0,61 ; −0,03].
- f. Agent aléatoire, 5 épisodes : −8,22 → −9,56 ; −10,65 → −13,53 ; −11,24 → −13,21 ; −10,89 → −18,23 ; −15,29 → −15,49 dB
  (12 à 19 vraies évaluations par épisode de 20 coups grâce au cache et aux actions invalides).
- **Temps par évaluation du SSL : ≈ 0,8 ms** (0,9 ms avec la logique de l'environnement). Durée de `verifier_env.py` : ≈ 2 s.

**Décisions :**
- Ordre des actions : a = 4·i + rang de j parmi les anneaux ≠ i (0:1→2, 1:1→3, …, 19:5→4), documenté dans la docstring.
- Départ tiré **uniformément** parmi toutes les architectures de somme N_tot (table des 161 051 architectures rangées par somme).
- Ajout d'un bloc `mesurer` séparé, pour que le bloc du professeur ne contienne que son code.
- Ajout de `reset(..., archi_depart=None)` et `masque_actions_valides()` (utiles pour les tests et les modules suivants), sans changer le comportement demandé.
- Le contrôle des blocs a révélé que l'outil d'écriture avait supprimé les espaces de fin de ligne dans la fonction du professeur :
  elle a été recopiée directement depuis `prof/test_model_FFNN.py`, à l'octet près.
- Remarque physique notée : la direction 180° − θ0 donne aussi |AF| = N_tot (même sin θ), donc un second lobe principal inévitable,
  que le code du professeur classe parmi les lobes principaux (seuil de 1 dB).
