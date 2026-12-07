"""
verifier_entrainement_DQN.py — vérifications du module 3 (entraînement DQN). Outil de développement, non livré.

Lancer (après livrable/DQN_training.py) :  .venv\\Scripts\\python.exe outils\\verifier_entrainement_DQN.py
Le code testé est EXTRAIT de livrable/DQN_training.py (blocs communs + MemoireRejeu, valeur_epsilon, cible_bellman,
q_suivant_max) sans relancer l'entraînement : on teste donc exactement le code livré.
Affiche PASS / FAIL pour a à f, et une comparaison (sans PASS/FAIL) pour g. Code de sortie 1 en cas d'échec.
"""
import ast
import json
import os
import re
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import find_peaks

# affichage des accents et des flèches même si la sortie est redirigée (console Windows en cp1252)
sys.stdout.reconfigure(encoding="utf-8")
torch.set_num_threads(1)

script_dir = os.path.dirname(os.path.abspath(__file__))
dossier_livrable = os.path.join(os.path.dirname(script_dir), "livrable")
chemin_script = os.path.join(dossier_livrable, "DQN_training.py")


def clear_console():
    print("\n" + "=" * 80 + "\n" + " " * 30 + "NOUVELLE EXÉCUTION\n" + "=" * 80 + "\n")


clear_console()
resultats = {}


def bilan(nom, ok, detail=""):
    resultats[nom] = bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {nom}" + (f" — {detail}" if detail else ""))


# === Chargement du code livré, sans exécuter l'entraînement ===
source = open(chemin_script, encoding="utf-8").read()
ns = {"np": np, "torch": torch, "nn": nn, "F": F, "find_peaks": find_peaks}
for bloc in re.findall(r"^# ===== BLOC COMMUN : \S+ .*?^# ===== FIN BLOC COMMUN =====$", source, re.M | re.S):
    exec(bloc, ns)
arbre = ast.parse(source)
for noeud in arbre.body:
    if isinstance(noeud, (ast.ClassDef, ast.FunctionDef)) and noeud.name in (
            "MemoireRejeu", "valeur_epsilon", "cible_bellman", "q_suivant_max"):
        exec(ast.get_source_segment(source, noeud), ns)
ReseauQ, MemoireRejeu, EnvReseauAntennes = ns["ReseauQ"], ns["MemoireRejeu"], ns["EnvReseauAntennes"]
evaluer_politique, action_gloutonne = ns["evaluer_politique"], ns["action_gloutonne"]

with open(os.path.join(dossier_livrable, "dqn_config.json"), encoding="utf-8") as f:
    config = json.load(f)
print(f"Code chargé depuis livrable/DQN_training.py, configuration depuis livrable/dqn_config.json\n")

# === a. ReseauQ : forme de sortie et nombre de paramètres ===
print("--- a. Réseau Q ---")
reseau = ReseauQ(config["TAILLE_ETAT"], config["NB_ACTIONS"], config["TAILLE_CACHEE"])
sortie = reseau(torch.zeros(64, config["TAILLE_ETAT"]))
nb_param = sum(p.numel() for p in reseau.parameters())
theorie = (9 * 128 + 128) + (128 * 128 + 128) + (128 * 20 + 20)
print(f"sortie pour un batch de 64 états : {tuple(sortie.shape)} ; paramètres : {nb_param} "
      f"(théorie 9·128+128 + 128·128+128 + 128·20+20 = {theorie})")
bilan("a. ReseauQ renvoie (batch, 20)", tuple(sortie.shape) == (64, 20) and nb_param == theorie == config["resultats"]["nb_parametres"])

# === b. Mémoire de rejeu ===
print("\n--- b. Mémoire de rejeu ---")
memoire = MemoireRejeu(5, 9)
for n in range(8):                                  # 8 transitions dans une mémoire de capacité 5
    memoire.ajouter(np.full(9, n, np.float32), n % 20, float(n), np.full(9, n + 1, np.float32), n == 7)
gardees = sorted(memoire.recompenses.tolist())
s, a, r, s2, fini = memoire.echantillon(16)
print(f"après 8 ajouts : taille {len(memoire)}, récompenses gardées {gardees} (attendu [3..7] : les 3 plus anciennes ont disparu)")
print(f"batch : s {tuple(s.shape)}, a {tuple(a.shape)} {a.dtype}, r {tuple(r.shape)}, s' {tuple(s2.shape)}, fini {tuple(fini.shape)}")
ok_b = (len(memoire) == 5 and gardees == [3.0, 4.0, 5.0, 6.0, 7.0]
        and tuple(s.shape) == (16, 9) and tuple(a.shape) == (16,) and a.dtype == torch.int64
        and tuple(r.shape) == (16,) and tuple(s2.shape) == (16, 9) and tuple(fini.shape) == (16,)
        and set(r.tolist()) <= {3.0, 4.0, 5.0, 6.0, 7.0}
        and torch.all(s2[:, 0] == s[:, 0] + 1)          # chaque s' reste associé à son s
        and torch.all((fini == 1) == (r == 7)))
bilan("b. capacité respectée, plus anciennes supprimées d'abord, batch de bonnes formes", ok_b)

# === c. Calendrier d'epsilon ===
print("\n--- c. Epsilon ---")
nb_pas = config["N_EPISODES"] * config["T"]
attendus = {0.0: 1.0, 0.35: 0.525, 0.70: 0.05, 1.0: 0.05}
ok_c = True
for frac, attendu in attendus.items():
    eps = ns["valeur_epsilon"](int(frac * nb_pas), nb_pas, config["EPS_DEBUT"], config["EPS_FIN"], config["FRACTION_EXPLORATION"])
    ok_c &= abs(eps - attendu) < 1e-9
    print(f"{100 * frac:5.0f} % des pas ({int(frac * nb_pas):6d}) : epsilon = {eps:.4f} (attendu {attendu})")
bilan("c. epsilon 1.0 → 0.05 sur 70 % des pas, puis constant", ok_c)

# === d. Cible de Bellman ===
print("\n--- d. Cible de Bellman ---")
r_ex = torch.tensor([1.0, 2.0, -0.1])
fini_ex = torch.tensor([0.0, 1.0, 0.0])
qmax_ex = torch.tensor([10.0, 10.0, -3.0])
cible = ns["cible_bellman"](r_ex, fini_ex, qmax_ex, 0.9)
print(f"r = {r_ex.tolist()}, fini = {fini_ex.tolist()}, max Q(s') = {qmax_ex.tolist()}, gamma = 0.9")
print(f"cible = {[round(x, 4) for x in cible.tolist()]} (attendu [1 + 0.9·10, 2 (pas de futur), -0.1 + 0.9·(-3)] = [10.0, 2.0, -2.8])")
# q_suivant_max doit renvoyer le max du réseau CIBLE (DQN classique)
torch.manual_seed(0)
r1, r2 = ReseauQ(), ReseauQ()
x = torch.rand(7, 9)
ok_max = torch.allclose(ns["q_suivant_max"](r1, r2, x, False, False), r2(x).max(dim=1).values)
print(f"q_suivant_max = max_a' du réseau cible : {bool(ok_max)}")
bilan("d. cible de Bellman correcte, sans terme gamma·max quand fini = 1",
      torch.allclose(cible, torch.tensor([10.0, 2.0, -2.8])) and ok_max)

# === e. Rechargement du modèle depuis dqn_config.json ===
print("\n--- e. Rechargement du modèle ---")
modele = ReseauQ(config["TAILLE_ETAT"], config["NB_ACTIONS"], config["TAILLE_CACHEE"])
modele.load_state_dict(torch.load(os.path.join(dossier_livrable, "dqn_model.pth"), map_location="cpu"))
modele.eval()
val = config["validation_problemes"]
# même politique que la validation : options d'inférence (ou d'entraînement pour une configuration du module 3)
masque = config.get("INFERENCE_MASQUE", config["MASQUE_ACTIONS"])
sans_revisite = config.get("INFERENCE_SANS_REVISITE", config.get("SANS_REVISITE", False))
politique_dqn = lambda etat, env: action_gloutonne(modele, etat, masque, env if sans_revisite else None)


def nouvel_env():
    return EnvReseauAntennes(T=config["T"], recompense_invalide=config["RECOMPENSE_INVALIDE"], graine=config["GRAINE_VALIDATION"])


def jouer(politique, p):
    return evaluer_politique(politique, nouvel_env(), val["theta0_deg"][p], val["N_tot"][p], np.array(val["departs"][p]),
                             config.get("INFERENCE_CACHE_COMMUN", False))


ok_e = True
for p in range(3):
    res1, res2 = jouer(politique_dqn, p), jouer(politique_dqn, p)
    identiques = np.array_equal(res1["archi"], res2["archi"]) and res1["SSL"] == res2["SSL"]
    ok_e &= identiques
    print(f"problème {p + 1} (theta0 = {val['theta0_deg'][p]:6.2f}°, N_tot = {val['N_tot'][p]:2d}) : "
          f"{res1['archi']} SSL {res1['SSL']:.4f} / {res2['archi']} SSL {res2['SSL']:.4f} → identiques : {identiques}")
resultats_dqn = [jouer(politique_dqn, p) for p in range(len(val["N_tot"]))]
score = float(np.mean([res["SSL"] for res in resultats_dqn]))
score_enregistre = config["resultats"]["meilleur_score_validation_dB"]
print(f"score de validation recalculé {score:.6f} dB, enregistré {score_enregistre:.6f} dB "
      f"(épisode {config['resultats']['meilleur_episode_validation']})")
bilan("e. le modèle se recharge depuis dqn_config.json et donne deux fois le même résultat",
      ok_e and abs(score - score_enregistre) < 1e-9)

# === f. Problèmes de validation ≠ cas de test ===
print("\n--- f. Validation vs cas de test ---")
cas_test = np.load(os.path.join(dossier_livrable, "cas_test.npy"))
paires_test = set(zip(np.round(cas_test[0], 2).tolist(), cas_test[1].astype(int).tolist()))
paires_val = list(zip(val["theta0_deg"], val["N_tot"]))
communs = [pv for pv in paires_val if pv in paires_test]
# information : problèmes « équivalents » (même N_tot et même sin(theta0) à 1e-3 près)
equivalents = [(tv, nv, tt) for tv, nv in paires_val for tt, nt in zip(cas_test[0], cas_test[1].astype(int))
               if nv == nt and abs(np.sin(np.deg2rad(tv)) - np.sin(np.deg2rad(tt))) < 1e-3]
print(f"{len(paires_val)} problèmes de validation, {len(paires_test)} cas de test, problèmes identiques : {len(communs)}")
print(f"(information) paires de même N_tot avec |sin θ0 val - sin θ0 test| < 1e-3 : {len(equivalents)} {equivalents}")
bilan("f. aucun problème de validation n'est un cas de test", len(communs) == 0)

# === h. Option « sans revisite » : jamais de retour sur une architecture déjà mesurée tant qu'un voisin nouveau existe ===
print("\n--- h. Sans revisite ---")
torch.manual_seed(0)
reseau_h = ReseauQ(config["TAILLE_ETAT"], config["NB_ACTIONS"], config["TAILLE_CACHEE"]).eval()   # poids quelconques
env_h = nouvel_env()
nb_coups, nb_revisites, nb_revisites_injustifiees = 0, 0, 0
for episode in range(40):
    etat = env_h.reset()
    fini = False
    while not fini:
        action = action_gloutonne(reseau_h, etat, True, env_h)
        i, j = env_h.actions[action]
        voisins_nouveaux = [a for a in range(env_h.nb_actions) if env_h.action_valide(a) and tuple(
            int(n) for n in env_h.archi + np.eye(5, dtype=int)[env_h.actions[a][1]] - np.eye(5, dtype=int)[env_h.actions[a][0]])
            not in env_h.cache]
        avant = env_h.nb_evaluations
        etat, _, fini, info = env_h.step(action)
        nb_coups += 1
        if env_h.nb_evaluations == avant:              # aucune nouvelle mesure : c'est une revisite
            nb_revisites += 1
            nb_revisites_injustifiees += len(voisins_nouveaux) > 0
print(f"{nb_coups} coups, {nb_revisites} revisites (toutes quand aucun voisin n'était nouveau : {nb_revisites_injustifiees == 0})")
bilan("h. sans revisite : chaque coup mesure une architecture nouvelle dès qu'il en existe une", nb_revisites_injustifiees == 0)

# === g. Agent entraîné vs agent aléatoire (même budget, mêmes problèmes, mêmes départs) ===
print("\n--- g. Agent entraîné vs agent aléatoire (information, pas de PASS/FAIL) ---")
rng = np.random.default_rng(46)
politique_aleatoire = lambda etat, env: int(rng.integers(env.nb_actions))
resultats_alea = [jouer(politique_aleatoire, p) for p in range(len(val["N_tot"]))]
print(f"{'problème':>8} {'theta0':>7} {'N_tot':>5} | {'DQN (dB)':>9} {'évals':>5} | {'aléatoire (dB)':>14} {'évals':>5}")
for p, (rd, ra) in enumerate(zip(resultats_dqn, resultats_alea)):
    print(f"{p + 1:8d} {val['theta0_deg'][p]:7.2f} {val['N_tot'][p]:5d} | {rd['SSL']:9.2f} {rd['nb_evaluations']:5d} | "
          f"{ra['SSL']:14.2f} {ra['nb_evaluations']:5d}")
ssl_dqn = np.array([res["SSL"] for res in resultats_dqn])
ssl_alea = np.array([res["SSL"] for res in resultats_alea])
print(f"SSL moyen : DQN {ssl_dqn.mean():.2f} dB ({np.mean([res['nb_evaluations'] for res in resultats_dqn]):.0f} évaluations), "
      f"agent aléatoire {ssl_alea.mean():.2f} dB ({np.mean([res['nb_evaluations'] for res in resultats_alea]):.0f} évaluations)")
print(f"DQN meilleur sur {int(np.sum(ssl_dqn < ssl_alea - 1e-9))} problèmes, égal sur {int(np.sum(np.abs(ssl_dqn - ssl_alea) <= 1e-9))}, "
      f"moins bon sur {int(np.sum(ssl_dqn > ssl_alea + 1e-9))}")

# === Bilan ===
nb_fail = sum(not ok for ok in resultats.values())
print("\n" + "=" * 80)
print(f"BILAN : {len(resultats) - nb_fail}/{len(resultats)} PASS" + ("" if nb_fail == 0 else f", {nb_fail} FAIL"))
sys.exit(1 if nb_fail else 0)
