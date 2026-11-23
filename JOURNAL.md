# Journal de bord (ajout uniquement, on n'efface rien)

## Module 0 — Squelette du dépôt (2026-11-24)
**Fait :**
- Dossiers `livrable/` et `outils/` (avec `.gitkeep`), `README.md`, `requirements.txt`, `.gitignore`, `JOURNAL.md`, `EXPLICATIONS.md`.
- Environnement virtuel `.venv` (Python 3.12.10) avec torch 2.15.0 (CPU), numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2.
- `EXPLICATIONS.md` : introduction à l'apprentissage par renforcement en mots simples, avec des exemples tirés de notre problème d'antennes.

**Décisions :**
- PyTorch en version **CPU** : le réseau Q est minuscule (9 → 128 → 128 → 20), le GPU n'apporte rien, et le coût du projet est dominé par le calcul du SSL (NumPy).
- Seuls les scripts `.py` du professeur sont versionnés ; ses données (`.npy`, `.mat`, `.npz`, `.pth`) restent sur le disque mais sont ignorées par git, comme tous les fichiers générés (règle CLAUDE.md §9).
