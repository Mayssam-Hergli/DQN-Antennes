"""
verifier_test_DQN.py — vérifications du module 4 (évaluation de l'agent DQN). Outil de développement, non livré.

Lancer (après livrable/test_model_DQN.py) :  .venv\\Scripts\\python.exe outils\\verifier_test_DQN.py
Relit les fichiers produits par test_model_DQN.py et RE-MESURE chaque architecture trouvée par le DQN avec le code
du professeur (extrait de livrable/test_model_DQN.py). Affiche PASS / FAIL pour a à f. Code de sortie 1 en cas d'échec.
"""
import json
import os
import re
import sys
import numpy as np
import torch
import torch.nn as nn
from scipy.io import loadmat
from scipy.signal import find_peaks

# affichage des accents même si la sortie est redirigée (console Windows en cp1252)
sys.stdout.reconfigure(encoding="utf-8")

script_dir = os.path.dirname(os.path.abspath(__file__))
dossier_livrable = os.path.join(os.path.dirname(script_dir), "livrable")


def clear_console():
    print("\n" + "=" * 80 + "\n" + " " * 30 + "NOUVELLE EXÉCUTION\n" + "=" * 80 + "\n")


clear_console()
resultats_controles = {}


def bilan(nom, ok, detail=""):
    resultats_controles[nom] = bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {nom}" + (f" — {detail}" if detail else ""))


# === Chargement du code livré (blocs communs seulement) ===
source = open(os.path.join(dossier_livrable, "test_model_DQN.py"), encoding="utf-8").read()
ns = {"np": np, "torch": torch, "nn": nn, "find_peaks": find_peaks}
for bloc in re.findall(r"^# ===== BLOC COMMUN : \S+ .*?^# ===== FIN BLOC COMMUN =====$", source, re.M | re.S):
    exec(bloc, ns)
mesurer = ns["mesurer"]

with open(os.path.join(dossier_livrable, "dqn_config.json"), encoding="utf-8") as f:
    config = json.load(f)
cas = np.load(os.path.join(dossier_livrable, "cas_test.npy"))
res = np.load(os.path.join(dossier_livrable, "dqn_resultats_test.npy"))
archis = np.load(os.path.join(dossier_livrable, "dqn_architectures_test.npy"))
M = cas.shape[1]
B = config["R"] * (config["T"] + 1)

# === a. Formes et .npy = .mat ===
egal_mat = all(np.array_equal(np.load(os.path.join(dossier_livrable, n + ".npy")),
                              loadmat(os.path.join(dossier_livrable, n + ".mat"))[n]) for n in ("dqn_resultats_test", "dqn_architectures_test"))
bilan("a. formes 12 x M et 5 x M, .npy = .mat", res.shape == (12, M) and archis.shape == (5, M) and egal_mat,
      f"{res.shape}, {archis.shape}")

# === b. Architectures valides (somme N_tot, anneaux 0..10) et mêmes cas que cas_test ===
ok_b = (np.array_equal(archis.sum(axis=0), cas[1]) and archis.min() >= 0 and archis.max() <= 10
        and np.array_equal(res[:3], cas))
bilan("b. architectures valides, mêmes (theta0, N_tot, optimum) que cas_test", ok_b)

# === c. Re-mesure de chaque architecture DQN avec le code du professeur ===
ecart_max = 0.0
for m in range(M):
    G, SSL, HPBW = mesurer(archis[:, m].astype(int), cas[0, m])
    ecart_max = max(ecart_max, abs(G - res[4, m]), abs(SSL - res[3, m]), abs(HPBW - res[5, m]))
bilan("c. re-mesure (G, SSL, HPBW) identique", ecart_max < 1e-9, f"écart max {ecart_max:.2e}")

# === d. Aucune méthode sous l'optimum exhaustif ===
sous = [int(np.sum(res[l] < cas[2] - 1e-9)) for l in (3, 8, 9, 10, 11)]
bilan("d. aucune méthode ne bat l'optimum exhaustif", sum(sous) == 0, f"cas sous l'optimum par méthode : {sous}")

# === e. Budget respecté ===
bilan("e. évaluations du DQN ≤ B = R × (T + 1)", res[6].max() <= B, f"max {int(res[6].max())}, moyenne {res[6].mean():.1f}, B = {B}")

# === f. Gain conservé (propriété P1) ===
ecart_G = np.max(np.abs(res[4] - 20 * np.log10(res[1])))
bilan("f. G = 20·log10(N_tot) (à 0,01 dB près)", ecart_G < 0.01, f"écart max {ecart_G:.4f} dB")

print(f"\nBILAN : {sum(resultats_controles.values())}/{len(resultats_controles)} PASS")
sys.exit(0 if all(resultats_controles.values()) else 1)
