"""
verifier_cas_test.py — vérifications des fichiers produits par livrable/cas_test_RL.py (module 2). Outil de développement, non livré.

Lancer (après livrable/cas_test_RL.py) :  .venv\\Scripts\\python.exe outils\\verifier_cas_test.py
Affiche PASS / FAIL pour les vérifications a à e et se termine avec le code 1 s'il y a un échec.
"""
import os
import sys
import time
from math import comb
import numpy as np
from scipy.io import loadmat

# affichage des accents et des flèches même si la sortie est redirigée (console Windows en cp1252)
sys.stdout.reconfigure(encoding="utf-8")

script_dir = os.path.dirname(os.path.abspath(__file__))
dossier_livrable = os.path.join(os.path.dirname(script_dir), "livrable")
sys.path.insert(0, script_dir)
from env_antennes import mesurer, max_elements, max_rings  # noqa: E402


def clear_console():
    print("\n" + "=" * 80 + "\n" + " " * 30 + "NOUVELLE EXÉCUTION\n" + "=" * 80 + "\n")


clear_console()
resultats = {}


def bilan(nom, ok, detail=""):
    resultats[nom] = bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {nom}" + (f" — {detail}" if detail else ""))


def nb_architectures_theorie(N_tot, n=max_rings, m=max_elements):
    """Nombre de façons d'écrire N_tot = N1 + ... + Nn avec 0 <= Ni <= m (formule d'inclusion-exclusion)."""
    return sum((-1) ** q * comb(n, q) * comb(N_tot - q * (m + 1) + n - 1, n - 1)
               for q in range(n + 1) if N_tot - q * (m + 1) >= 0)


noms = ["cas_test", "cas_test_architectures_optimales", "cas_test_difficulte",
        "cas_test_references", "cas_test_references_architectures"]
donnees = {nom: np.load(os.path.join(dossier_livrable, nom + ".npy")) for nom in noms}
cas_test = donnees["cas_test"]
M = cas_test.shape[1]
theta0_cas, N_tot_cas, SSL_opt = cas_test[0], cas_test[1].astype(int), cas_test[2]
archis_opt = donnees["cas_test_architectures_optimales"].astype(int)
print(f"{M} cas de test chargés depuis livrable/\n")

# === a. Nombre d'architectures = théorie ===
print("--- a. Nombre d'architectures ---")
grille = np.indices([max_elements + 1] * max_rings).reshape(max_rings, -1).T
sommes = grille.sum(axis=1)
attendus = {25: 8801, 8: 495, 42: 495}
ok_a = True
for N_tot, attendu in attendus.items():
    formule, enumeration = nb_architectures_theorie(N_tot), int(np.sum(sommes == N_tot))
    print(f"N_tot = {N_tot:2d} : formule {formule}, énumération {enumeration}, attendu {attendu}")
    ok_a &= formule == enumeration == attendu
ok_a &= sum(nb_architectures_theorie(s) for s in range(51)) == 11 ** 5
nb_archis_sauves = donnees["cas_test_difficulte"][0].astype(int)
ok_cas = all(nb_archis_sauves[m] == nb_architectures_theorie(N_tot_cas[m]) for m in range(M))
print(f"nombre d'architectures enregistré = formule pour les {M} cas : {ok_cas}")
bilan("a. nombre d'architectures conforme à la théorie", ok_a and ok_cas)

# === b. Re-mesure des architectures optimales ===
print("\n--- b. Re-mesure des architectures optimales ---")
ecart_max, ok_somme = 0.0, True
for m in range(M):
    ok_somme &= archis_opt[:, m].sum() == N_tot_cas[m] and archis_opt[:, m].max() <= max_elements
    ecart_max = max(ecart_max, abs(mesurer(archis_opt[:, m], theta0_cas[m])[1] - SSL_opt[m]))
print(f"écart maximal SSL re-mesuré / SSL enregistré : {ecart_max:.2e} dB")
bilan("b. chaque architecture optimale redonne son SSL (et a bien la somme N_tot)", ecart_max < 1e-9 and ok_somme)

# === c. Aucune référence ne bat l'optimum ===
print("\n--- c. Références vs optimum ---")
ref = donnees["cas_test_references"]
ref_archis = donnees["cas_test_references_architectures"].astype(int)
ok_c = bool(np.all(ref[0] >= SSL_opt - 1e-9) and np.all(ref[1] >= SSL_opt - 1e-9))
ecart_ref_max = 0.0
for m in range(M):
    for ligne, debut in [(0, 0), (1, 5)]:
        archi = ref_archis[debut:debut + 5, m]
        ok_c &= archi.sum() == N_tot_cas[m]
        ecart_ref_max = max(ecart_ref_max, abs(mesurer(archi, theta0_cas[m])[1] - ref[ligne, m]))
ok_c &= ecart_ref_max < 1e-9
print(f"écart min (aléatoire - optimum) : {np.min(ref[0] - SSL_opt):.2e} dB, "
      f"(glouton - optimum) : {np.min(ref[1] - SSL_opt):.2e} dB")
print(f"évaluations : aléatoire {ref[2].min():.0f}..{ref[2].max():.0f}, glouton {ref[3].min():.0f}..{ref[3].max():.0f}")
bilan("c. aucune référence ne bat l'optimum (et leurs architectures redonnent leur SSL)", ok_c)

# === d. Cas du cours : theta0 = 112.36°, N_tot = 28 ===
print("\n--- d. Cas du cours (theta0 = 112.36°, N_tot = 28), recherche exhaustive ---")
t0 = time.time()
candidates = grille[sommes == 28]
tous_SSL = np.array([mesurer(a, 112.36)[1] for a in candidates])
idx = np.argmin(tous_SSL)
G, SSL, HPBW = mesurer(candidates[idx], 112.36)
G_c, SSL_c, HPBW_c = mesurer([6, 6, 6, 5, 5], 112.36)
rang = int(np.sum(tous_SSL < SSL_c)) + 1
print(f"{len(candidates)} architectures en {time.time() - t0:.1f} s")
print(f"architecture du cours [6 6 6 5 5] : G = {G_c:.2f} dB, SSL = {SSL_c:.2f} dB, HPBW = {HPBW_c:.2f}° (rang {rang}/{len(candidates)})")
print(f"architecture optimale {candidates[idx]} : G = {G:.2f} dB, SSL = {SSL:.2f} dB, HPBW = {HPBW:.2f}°")
bilan("d. optimum exhaustif du cas du cours <= -9.58 dB", SSL <= -9.58 and SSL <= SSL_c)

# === e. Fichiers .npy et .mat : formes et contenu identiques ===
print("\n--- e. Fichiers .npy / .mat ---")
formes = {"cas_test": (3, M), "cas_test_architectures_optimales": (5, M), "cas_test_difficulte": (3, M),
          "cas_test_references": (4, M), "cas_test_references_architectures": (10, M)}
ok_e = True
for nom in noms:
    mat = loadmat(os.path.join(dossier_livrable, nom + ".mat"))[nom]
    ok = donnees[nom].shape == formes[nom] and mat.shape == formes[nom] and np.array_equal(donnees[nom], mat)
    ok_e &= ok
    print(f"{nom:36s} npy {donnees[nom].shape}  mat {mat.shape}  identiques : {ok}")
bilan("e. .npy et .mat de bonnes formes et identiques", ok_e)

# === Bilan ===
nb_fail = sum(not ok for ok in resultats.values())
print("\n" + "=" * 80)
print(f"BILAN : {len(resultats) - nb_fail}/{len(resultats)} PASS" + ("" if nb_fail == 0 else f", {nb_fail} FAIL"))
sys.exit(1 if nb_fail else 0)
