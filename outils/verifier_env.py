"""
verifier_env.py — vérifications de l'environnement (module 1). Outil de développement, non livré.

Lancer :  .venv\\Scripts\\python.exe outils\\verifier_env.py
Affiche PASS / FAIL pour chaque vérification a. à f. et se termine avec le code 1 s'il y a un échec.
"""
import os
import sys
import time
import numpy as np

# affichage des accents et des flèches même si la sortie est redirigée (console Windows en cp1252)
sys.stdout.reconfigure(encoding="utf-8")

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)
from env_antennes import EnvReseauAntennes, mesurer, max_elements  # noqa: E402


def clear_console():
    print("\n" + "=" * 80 + "\n" + " " * 30 + "NOUVELLE EXÉCUTION\n" + "=" * 80 + "\n")


clear_console()
np.random.seed(46)
resultats = {}


def bilan(nom, ok, detail=""):
    resultats[nom] = ok
    print(f"[{'PASS' if ok else 'FAIL'}] {nom}" + (f" — {detail}" if detail else ""))


# === a. Cas du cours : [6,6,6,5,5], theta0 = 112.36° ===
print("--- a. Cas du cours ---")
G, SSL, HPBW = mesurer([6, 6, 6, 5, 5], 112.36)
print(f"G = {G:.4f} dB   SSL = {SSL:.4f} dB   HPBW = {HPBW:.4f}°")
ok_a = abs(G - 28.94) < 0.01 and abs(SSL - (-9.58)) < 0.01 and abs(HPBW - 76.76) < 0.01
bilan("a. cas du cours (G ≈ 28.94, SSL ≈ -9.58, HPBW ≈ 76.76)", ok_a)

# === b. 1000 pas aléatoires : N_tot conservé, 0 <= N <= 10, G constant dans un épisode ===
print("\n--- b. 1000 pas aléatoires ---")
env = EnvReseauAntennes(graine=46)
env.reset()
ok_somme, ok_bornes = True, True
G_episode = env.G
ecart_G_max = 0.0
for _ in range(1000):
    _, _, fini, info = env.step(env.rng.integers(env.nb_actions))
    ok_somme &= int(info["archi"].sum()) == env.N_tot
    ok_bornes &= bool(info["archi"].min() >= 0 and info["archi"].max() <= max_elements)
    ecart_G_max = max(ecart_G_max, abs(info["G"] - G_episode))
    if fini:
        env.reset()
        G_episode = env.G
print(f"écart maximal de G à l'intérieur d'un épisode : {ecart_G_max:.2e} dB")
bilan("b1. N_tot toujours conservé", ok_somme)
bilan("b2. chaque anneau reste dans 0..10", ok_bornes)
bilan("b3. G constant dans un épisode (tolérance 1e-2 dB)", ecart_G_max < 1e-2, f"écart max {ecart_G_max:.2e} dB")

# === c. Actions invalides : état inchangé, récompense -0.1 ===
print("\n--- c. Actions invalides ---")
env = EnvReseauAntennes(graine=46)
env.reset(theta0_deg=60.0, N_tot=20, archi_depart=[0, 10, 10, 0, 0])
ok_c = True
for a, (i, j) in enumerate(env.actions):
    if env.action_valide(a):
        continue
    etat_avant, archi_avant, SSL_avant = env._etat(), env.archi.copy(), env.SSL
    t_avant = env.t
    etat, r, fini, info = env.step(a)
    # seul le dernier nombre de l'état (fraction de coups restants) doit bouger
    ok_c &= (np.array_equal(archi_avant, env.archi) and r == -0.1 and env.SSL == SSL_avant
             and np.array_equal(etat[:-1], etat_avant[:-1]) and not info["action_valide"])
    print(f"action {a:2d} ({i + 1}→{j + 1}) invalide : archi {env.archi}, récompense {r}")
    if fini:
        break
bilan("c. action invalide → état inchangé et récompense -0.1", ok_c)

# === d. Récompense = SSL_avant - SSL_après sur 20 actions valides ===
print("\n--- d. Récompense ---")
env = EnvReseauAntennes(T=1000, graine=46)
env.reset()
ok_d, n = True, 0
while n < 20:
    a = env.rng.integers(env.nb_actions)
    if not env.action_valide(a):
        continue
    SSL_avant = env.SSL
    _, r, _, info = env.step(a)
    SSL_apres_direct = mesurer(info["archi"], env.theta0_deg)[1]      # recalcul indépendant, sans cache
    ok_d &= abs(r - (SSL_avant - SSL_apres_direct)) < 1e-12
    n += 1
print(f"dernier exemple : SSL {SSL_avant:.3f} → {SSL_apres_direct:.3f} dB, récompense {r:+.3f}")
bilan("d. récompense = SSL_avant - SSL_après (20 coups valides)", ok_d)

# === e. Vecteur d'état : 9 valeurs finies dans des plages raisonnables ===
print("\n--- e. Vecteur d'état ---")
env = EnvReseauAntennes(graine=46)
etats = []
for _ in range(20):
    etats.append(env.reset())
    for _ in range(env.T):
        etat, _, _, _ = env.step(env.rng.integers(env.nb_actions))
        etats.append(etat)
etats = np.array(etats)
mins, maxs = etats.min(axis=0), etats.max(axis=0)
noms = ["N1/10", "N2/10", "N3/10", "N4/10", "N5/10", "sin(theta0)", "N_tot/50", "SSL/30", "coups restants"]
bornes = [(0, 1)] * 5 + [(0, 1), (8 / 50, 42 / 50), (-2, 0), (0, 1)]
ok_e = etats.shape[1] == 9 and np.all(np.isfinite(etats))
for nom, mi, ma, (bi, bs) in zip(noms, mins, maxs, bornes):
    ok = bi - 1e-6 <= mi and ma <= bs + 1e-6
    ok_e &= ok
    print(f"{nom:15s} : min {mi:+.3f}  max {ma:+.3f}   (attendu dans [{bi:.2f}, {bs:.2f}])")
bilan("e. état de 9 valeurs finies, dans les plages attendues", bool(ok_e), f"{len(etats)} états testés")

# === f. Agent aléatoire sur 5 épisodes ===
print("\n--- f. Agent aléatoire (5 épisodes) ---")
env = EnvReseauAntennes(graine=46)
duree_totale, nb_eval_total = 0.0, 0
for ep in range(5):
    t0 = time.perf_counter()
    env.reset()
    SSL_depart, archi_depart = env.SSL, env.archi.copy()
    fini = False
    while not fini:
        _, _, fini, info = env.step(env.rng.integers(env.nb_actions))
    duree = time.perf_counter() - t0
    duree_totale += duree
    nb_eval_total += info["nb_evaluations"]
    print(f"épisode {ep + 1} : theta0 = {env.theta0_deg:6.2f}°, N_tot = {env.N_tot:2d} | "
          f"départ {archi_depart} SSL {SSL_depart:6.2f} dB → meilleur {info['meilleure_archi']} "
          f"SSL {info['meilleur_SSL']:6.2f} dB | {info['nb_evaluations']} évaluations")

# temps par évaluation mesuré proprement sur 200 architectures aléatoires
archis = [env.archis_par_somme[n][env.rng.integers(len(env.archis_par_somme[n]))]
          for n in env.rng.integers(8, 43, size=200)]
t0 = time.perf_counter()
for archi in archis:
    mesurer(archi, 75.0)
t_eval = (time.perf_counter() - t0) / len(archis)
print(f"\nTemps moyen par évaluation du SSL : {1000 * t_eval:.2f} ms "
      f"(boucle d'épisodes : {1000 * duree_totale / nb_eval_total:.2f} ms par évaluation, overhead compris)")
bilan("f. agent aléatoire sur 5 épisodes", True)

# === Bilan ===
nb_fail = sum(not ok for ok in resultats.values())
print("\n" + "=" * 80)
print(f"BILAN : {len(resultats) - nb_fail}/{len(resultats)} PASS" + ("" if nb_fail == 0 else f", {nb_fail} FAIL"))
sys.exit(1 if nb_fail else 0)
