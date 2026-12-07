import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import json
import random
import time
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.io import savemat

### Affichage visuel de démarcation (alternative à l'effacement console)
def clear_console():
    print("\n" + "="*80 + "\n" + " "*30 + "NOUVELLE EXÉCUTION\n" + "="*80 + "\n")

# Appel immédiat au début du script
clear_console()

# =====================================================================================================
# DQN_training.py — entraîne un agent DQN qui déplace les éléments entre les anneaux pour baisser le SSL.
# Fichiers créés dans le dossier du script :
#   dqn_config.json                 tous les hyperparamètres (+ problèmes de validation, meilleur épisode)
#   dqn_model.pth                   poids du réseau Q ayant le meilleur score de VALIDATION
#   dqn_courbes.npy / .mat          5 x N_EPISODES : épisode, récompense totale, meilleur SSL, epsilon, perte moyenne
#   dqn_validation.npy / .mat       2 x nb_validations : épisode, SSL moyen de validation
#   dqn_courbes_entrainement.png    courbes d'entraînement
# =====================================================================================================

# === Hyperparamètres (tous ici, enregistrés dans dqn_config.json) ===
###########################
# --- problème (CLAUDE.md §4) ---
T = 20                        # nombre de coups par épisode
THETA0_MIN_DEG = 0.0          # theta0 tiré uniformément dans [0°, 180°] à chaque épisode
THETA0_MAX_DEG = 180.0
N_TOT_MIN = 8                 # N_tot tiré uniformément (entier) dans [8, 42] à chaque épisode
N_TOT_MAX = 42
RECOMPENSE_INVALIDE = -0.1    # récompense d'une action invalide (état inchangé)
# --- réseau Q (CLAUDE.md §5) ---
TAILLE_ETAT = 9               # entrée : N1..N5/10, sin(theta0), N_tot/50, SSL/30, fraction de coups restants
NB_ACTIONS = 20               # sortie : une valeur Q par déplacement i→j
TAILLE_CACHEE = 128           # deux couches cachées de 128 neurones, ReLU
# --- apprentissage ---
N_EPISODES = 3000             # nombre d'épisodes d'entraînement (= problèmes tirés au hasard)
TAILLE_MEMOIRE = 50000        # capacité de la mémoire de rejeu (transitions)
TAILLE_BATCH = 64             # nombre de transitions tirées à chaque pas d'apprentissage
GAMMA = 0.9                   # facteur d'actualisation : poids des récompenses futures
LR = 1e-3                     # pas d'apprentissage d'Adam
SYNC_CIBLE = 500              # copie du réseau Q vers le réseau cible tous les 500 pas
EPS_DEBUT = 1.0               # epsilon-greedy : 100 % d'actions au hasard au début...
EPS_FIN = 0.05                # ... 5 % à la fin...
FRACTION_EXPLORATION = 0.7    # ... décroissance linéaire sur les 70 % premiers pas, puis constant
ECHAUFFEMENT = 1000           # pas d'apprentissage tant que la mémoire contient moins de 1000 transitions
CLIP_GRADIENT = 10.0          # norme maximale du gradient (évite les mises à jour explosives)
GRAINE = 46                   # graine de random, NumPy, PyTorch et de l'environnement
# --- validation (choix du modèle, jamais sur les cas de test) ---
R = 8                         # nombre de départs aléatoires par problème (politique gloutonne, epsilon = 0)
VALIDATION_TOUS = 500         # validation tous les VALIDATION_TOUS épisodes (et avant l'entraînement)
NB_PROBLEMES_VALIDATION = 100 # problèmes fixes de validation (20 au module 3 : trop peu, le choix du modèle suivait le bruit)...
GRAINE_VALIDATION = 47        # ... tirés avec leur propre graine (différente des cas de test)
# --- améliorations du module 5 (toutes désactivées ici) ---
DOUBLE_DQN = False            # True : Double DQN (le réseau Q choisit a', le réseau cible l'évalue)
MASQUE_ACTIONS = False        # True : les actions invalides sont interdites au lieu d'être pénalisées
SANS_REVISITE = False         # True : l'action gloutonne ne revient jamais sur une architecture déjà mesurée dans l'épisode
RECOMPENSE_MEILLEUR = False   # True : récompense = amélioration du MEILLEUR SSL vu, max(0, meilleur_avant − SSL_après)
# --- inférence (validation ici, test dans test_model_DQN.py) : indépendante des options d'entraînement ci-dessus ---
INFERENCE_MASQUE = True       # True : à l'inférence, les actions invalides sont exclues de l'argmax
INFERENCE_SANS_REVISITE = True   # True : à l'inférence, l'agent ne revient jamais sur une architecture déjà mesurée
INFERENCE_CACHE_COMMUN = True    # True : les R départs d'un problème partagent les architectures déjà mesurées
# --- matériel ---
PERIPHERIQUE = "cuda" if torch.cuda.is_available() else "cpu"   # carte graphique NVIDIA si disponible (CUDA), sinon CPU
# --- affichage ---
AFFICHAGE_TOUS = 50           # une ligne de suivi tous les 50 épisodes
FENETRE_MOYENNE = 100         # largeur de la moyenne glissante des courbes
###########################

random.seed(GRAINE)
np.random.seed(GRAINE)
torch.manual_seed(GRAINE)
torch.set_num_threads(1)      # réseau minuscule : un seul thread CPU est plus rapide (mesuré)
script_dir = os.path.dirname(os.path.abspath(__file__))


# ===== BLOC COMMUN : parametres_physiques — identique dans env_antennes.py, cas_test_RL.py, DQN_training.py, test_model_DQN.py — ne pas modifier ici seul =====
# === Paramètres modifiables : ces paramètres doivent être similaires à ceux utilisés en dataset.py ===
###########################
carrierFreq = 2.45e9
c = 3e8
lambda_ = c / carrierFreq
r0 = 0.2 * lambda_
delta_r = 0.5 * lambda_
max_rings = 5
###########################
max_elements = 10          # nombre maximal d'éléments par anneau (comme dans dataset.py)

# === Constantes === (lues comme variables globales par calcul_AF_performance_metrics)
k = 2 * np.pi / lambda_
theta0 = 0.0               # angle de pointage en radians : il est fixé par mesurer() avant chaque calcul
phi0 = 0
phi = 0
theta = np.linspace(0, 2 * np.pi, 1000)
theta_deg = np.rad2deg(theta)
# ===== FIN BLOC COMMUN =====


# ===== BLOC COMMUN : calcul_AF_performance_metrics — identique dans env_antennes.py, cas_test_RL.py, DQN_training.py, test_model_DQN.py — ne pas modifier ici seul =====
# Code du professeur (prof/test_model_FFNN.py), copié mot pour mot. NE PAS MODIFIER.
# === Fonction : calcul du diagramme et des métriques ===
def calcul_AF_performance_metrics(elements_per_ring):
    rings = len(elements_per_ring)
    radii = r0 + delta_r * np.arange(max_rings)
    
    AF_az = np.zeros_like(theta, dtype=complex)
    
    for ring in range(rings):
        a = radii[ring]
        N = elements_per_ring[ring]
        if N == 0:
            continue
        phi_n = 2 * np.pi * np.arange(N) / N
        for n in range(N):
            phase = k * a * (np.sin(theta) * np.cos(phi - phi_n[n]) -
                             np.sin(theta0) * np.cos(phi0 - phi_n[n]))
            AF_az += np.exp(1j * phase)
    
    
    AF_norm_az = np.abs(AF_az) / (np.max(np.abs(AF_az)) + np.finfo(float).eps)
    AF_dB_az = 20 * np.log10(AF_norm_az + np.finfo(float).eps)
    AF_dB_az[AF_dB_az < -40] = -40
    theta_deg = np.rad2deg(theta)
    
    #calcul du gain max non normalisé du lobe principale
    AF_abs_az = np.abs(AF_az)
    maxVal = np.max(AF_abs_az)
    maxVal_non_norm = 20 * np.log10(maxVal + np.finfo(float).eps)
    
    # --- HPBW ---
    maxVal_dB = np.max(AF_dB_az)
    maxIdx = np.argmax(AF_dB_az)
    halfPower = maxVal_dB - 3#
    AF_dB_ext = np.concatenate((AF_dB_az, AF_dB_az, AF_dB_az))# 
    theta_deg_ext = np.concatenate((theta_deg - 360, theta_deg, theta_deg + 360))# 
    maxIdx_ext = maxIdx + len(theta_deg)#
    

    leftIdx_ext = np.where(AF_dB_ext[:maxIdx_ext] <= halfPower)[0][-1] if np.any(
        AF_dB_ext[:maxIdx_ext] <= halfPower) else None #
    
    rightIdx_ext = np.where(AF_dB_ext[maxIdx_ext:] <= halfPower)[0]
    
        
    rightIdx_ext = rightIdx_ext[0] + maxIdx_ext if len(rightIdx_ext) > 0 else None
    
    if leftIdx_ext is None or rightIdx_ext is None:
        HPBW = 180
    else:
        HPBW = theta_deg_ext[rightIdx_ext] - theta_deg_ext[leftIdx_ext]

    # --- Gain lobe principal & SSL ---
    responseLin = AF_norm_az#
    peaks, _ = find_peaks(responseLin, distance=5)
    
    pk = responseLin[peaks]#
    if len(pk) == 0:#
        main_lobe_gain = maxVal_non_norm 
        true_SSL_gain = 0# 
    else: 
        sorted_idx = np.argsort(pk)[::-1]#
        sorted_pk = pk[sorted_idx]#
        sorted_angles = theta_deg[peaks][sorted_idx]#

        threshold_dB = 1#
        main_lobes_idx = np.where(
            20 * np.log10(sorted_pk + np.finfo(float).eps) >=
            20 * np.log10(sorted_pk[0] + np.finfo(float).eps) - threshold_dB)[0]#
        side_lobe_idx = np.setdiff1d(np.arange(len(sorted_pk)), main_lobes_idx)#
        
        main_lobe_gain = maxVal_non_norm
        
        true_SSL_gain = 20 * np.log10(sorted_pk[side_lobe_idx[0]] + np.finfo(float).eps) if len(
            side_lobe_idx) > 0 else 0
        
    return AF_dB_az, HPBW, maxVal_non_norm, true_SSL_gain
# ===== FIN BLOC COMMUN =====


# ===== BLOC COMMUN : mesurer — identique dans env_antennes.py, cas_test_RL.py, DQN_training.py, test_model_DQN.py — ne pas modifier ici seul =====
def mesurer(archi, theta0_deg):
    """Mesure une architecture avec le code du professeur.

    archi      : 5 entiers, nombre d'éléments sur chaque anneau (ex. [6, 6, 6, 5, 5])
    theta0_deg : angle de pointage en degrés
    retourne   : (G, SSL, HPBW) = (gain du lobe principal non normalisé en dB, SSL en dB, HPBW en degrés)

    La fonction du professeur lit theta0 comme variable GLOBALE : on la fixe ici (en radians),
    juste avant l'appel, sans toucher au code du professeur.
    """
    global theta0
    theta0 = np.deg2rad(theta0_deg)
    _, HPBW, G, SSL = calcul_AF_performance_metrics(np.asarray(archi, dtype=int))
    return float(G), float(SSL), float(HPBW)
# ===== FIN BLOC COMMUN =====


# ===== BLOC COMMUN : environnement — identique dans env_antennes.py, DQN_training.py, test_model_DQN.py — ne pas modifier ici seul =====
class EnvReseauAntennes:
    """Environnement d'apprentissage par renforcement : « déplacer des éléments entre les anneaux pour baisser le SSL ».

    Un épisode = un problème (theta0, N_tot). On part d'une architecture aléatoire de somme N_tot
    et l'agent joue T coups. Chaque coup déplace UN élément d'un anneau i vers un anneau j (i ≠ j).

    Les 20 actions, dans un ordre fixe (anneaux numérotés de 1 à 5) :
        action  0 : 1→2    action  4 : 2→1    action  8 : 3→1    action 12 : 4→1    action 16 : 5→1
        action  1 : 1→3    action  5 : 2→3    action  9 : 3→2    action 13 : 4→2    action 17 : 5→2
        action  2 : 1→4    action  6 : 2→4    action 10 : 3→4    action 14 : 4→3    action 18 : 5→3
        action  3 : 1→5    action  7 : 2→5    action 11 : 3→5    action 15 : 4→5    action 19 : 5→4

    État (9 nombres) : [N1/10, N2/10, N3/10, N4/10, N5/10, sin(theta0), N_tot/50, SSL/30, fraction de coups restants]
    Récompense       : SSL_avant − SSL_après (dB), > 0 quand le SSL baisse. Action invalide : −0,1 et état inchangé.
    """

    nb_anneaux = max_rings
    nb_actions = max_rings * (max_rings - 1)      # 5 × 4 = 20
    taille_etat = max_rings + 4                    # 9

    def __init__(self, T=20, theta0_min_deg=0.0, theta0_max_deg=180.0, N_tot_min=8, N_tot_max=42,
                 recompense_invalide=-0.1, graine=46):
        self.T = T
        self.theta0_min_deg = theta0_min_deg
        self.theta0_max_deg = theta0_max_deg
        self.N_tot_min = N_tot_min
        self.N_tot_max = N_tot_max
        self.recompense_invalide = recompense_invalide
        self.rng = np.random.default_rng(graine)

        # Table des actions : action a → (anneau de départ i, anneau d'arrivée j), indices 0..4
        self.actions = [(i, j) for i in range(self.nb_anneaux) for j in range(self.nb_anneaux) if i != j]

        # Toutes les architectures possibles (11^5 = 161 051), rangées par somme : sert à tirer
        # une architecture de départ uniformément parmi celles qui ont exactement N_tot éléments.
        grille = np.indices([max_elements + 1] * self.nb_anneaux).reshape(self.nb_anneaux, -1).T
        sommes = grille.sum(axis=1)
        self.archis_par_somme = {int(s): grille[sommes == s] for s in np.unique(sommes)}

        self.nb_evaluations_total = 0              # nombre de vrais calculs de SSL depuis la création
        self.theta0_deg = None
        self.N_tot = None

    # ---------- mesure avec cache ----------
    def _mesurer(self, archi):
        """(G, SSL, HPBW) de archi ; on ne recalcule pas une architecture déjà mesurée dans l'épisode."""
        cle = tuple(int(n) for n in archi)
        if cle not in self.cache:
            self.cache[cle] = mesurer(cle, self.theta0_deg)
            self.nb_evaluations += 1
            self.nb_evaluations_total += 1
        return self.cache[cle]

    def _etat(self):
        """Vecteur d'état de 9 nombres (float32), tous d'ordre de grandeur ~1."""
        return np.array(list(self.archi / 10.0) + [
            np.sin(np.deg2rad(self.theta0_deg)),
            self.N_tot / 50.0,
            self.SSL / 30.0,
            (self.T - self.t) / self.T,
        ], dtype=np.float32)

    def _info(self, valide):
        return {
            "archi": self.archi.copy(), "G": self.G, "SSL": self.SSL, "HPBW": self.HPBW,
            "action_valide": valide,
            "meilleure_archi": self.meilleure_archi.copy(), "meilleur_G": self.meilleur_G,
            "meilleur_SSL": self.meilleur_SSL, "meilleur_HPBW": self.meilleur_HPBW,
            "nb_evaluations": self.nb_evaluations,
        }

    # ---------- interface RL ----------
    def reset(self, theta0_deg=None, N_tot=None, archi_depart=None, cache=None):
        """Commence un épisode. theta0_deg / N_tot tirés au hasard si None. Retourne l'état (9 nombres).
        cache : dictionnaire des architectures déjà mesurées POUR CE PROBLÈME, partagé entre plusieurs départs
        (option « cache commun » de l'inférence) ; None = cache neuf, comme avant."""
        if theta0_deg is None:
            theta0_deg = self.rng.uniform(self.theta0_min_deg, self.theta0_max_deg)
        if N_tot is None:
            N_tot = int(self.rng.integers(self.N_tot_min, self.N_tot_max + 1))
        if not (0 < N_tot <= max_elements * self.nb_anneaux):
            raise ValueError(f"N_tot = {N_tot} impossible avec {self.nb_anneaux} anneaux de {max_elements} éléments")
        self.theta0_deg = float(theta0_deg)
        self.N_tot = int(N_tot)

        if archi_depart is None:
            candidates = self.archis_par_somme[self.N_tot]
            archi_depart = candidates[self.rng.integers(len(candidates))]
        self.archi = np.array(archi_depart, dtype=int)
        if self.archi.sum() != self.N_tot or self.archi.min() < 0 or self.archi.max() > max_elements:
            raise ValueError(f"architecture de départ invalide : {self.archi}")

        self.t = 0
        self.cache = {} if cache is None else cache
        self.nb_evaluations = 0                    # mesures NOUVELLES de cet épisode (une archi du cache ne coûte rien)
        self.G, self.SSL, self.HPBW = self._mesurer(self.archi)
        self.meilleure_archi = self.archi.copy()
        self.meilleur_G, self.meilleur_SSL, self.meilleur_HPBW = self.G, self.SSL, self.HPBW
        return self._etat()

    def action_valide(self, action):
        """Une action i→j est invalide si l'anneau i est vide ou si l'anneau j est déjà plein (10 éléments)."""
        i, j = self.actions[action]
        return self.archi[i] > 0 and self.archi[j] < max_elements

    def masque_actions_valides(self):
        """Tableau de 20 booléens : True pour les actions valides dans l'état actuel."""
        return np.array([self.action_valide(a) for a in range(self.nb_actions)])

    def step(self, action):
        """Joue une action. Retourne (nouvel_etat, recompense, fini, info)."""
        if self.t >= self.T:
            raise RuntimeError("épisode terminé : appeler reset()")
        action = int(action)
        if not (0 <= action < self.nb_actions):
            raise ValueError(f"action {action} hors de 0..{self.nb_actions - 1}")

        if self.action_valide(action):
            i, j = self.actions[action]
            SSL_avant = self.SSL
            self.archi[i] -= 1
            self.archi[j] += 1
            self.G, self.SSL, self.HPBW = self._mesurer(self.archi)
            recompense = SSL_avant - self.SSL          # > 0 si le SSL a baissé (amélioration)
            if self.SSL < self.meilleur_SSL:
                self.meilleure_archi = self.archi.copy()
                self.meilleur_G, self.meilleur_SSL, self.meilleur_HPBW = self.G, self.SSL, self.HPBW
            valide = True
        else:
            recompense = self.recompense_invalide      # état inchangé, petite pénalité
            valide = False

        self.t += 1
        fini = self.t >= self.T
        return self._etat(), float(recompense), fini, self._info(valide)
# ===== FIN BLOC COMMUN =====


# ===== BLOC COMMUN : reseau_Q — identique dans DQN_training.py, test_model_DQN.py — ne pas modifier ici seul =====
class ReseauQ(nn.Module):
    """Réseau Q : reçoit l'état (9 nombres) et renvoie 20 valeurs Q, une par déplacement i→j.
    Architecture : 9 → 128 → 128 → 20, ReLU après les couches cachées, sortie brute (pas d'activation)."""
    def __init__(self, taille_etat=9, nb_actions=20, taille_cachee=128):
        super(ReseauQ, self).__init__()
        self.fc1 = nn.Linear(taille_etat, taille_cachee)    # couche cachée 1
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(taille_cachee, taille_cachee)  # couche cachée 2
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(taille_cachee, nb_actions)     # sortie : une valeur Q par action

    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        return self.fc3(x)

# Les 20 actions dans le même ordre que EnvReseauAntennes : action a = déplacement de l'anneau I[a] vers l'anneau J[a]
ACTIONS_I = torch.tensor([i for i in range(max_rings) for j in range(max_rings) if i != j])
ACTIONS_J = torch.tensor([j for i in range(max_rings) for j in range(max_rings) if i != j])

def masque_actions_depuis_etats(etats):
    """Masque des actions valides (batch x 20, booléens) calculé à partir des états : N = 10 x (5 premiers nombres)."""
    N = torch.round(etats[:, :max_rings] * 10)
    return (N[:, ACTIONS_I.to(N.device)] > 0) & (N[:, ACTIONS_J.to(N.device)] < max_elements)

def action_gloutonne(reseau, etat, utiliser_masque=False, env=None):
    """Action de plus grande valeur Q (epsilon = 0). Avec le masque, les actions invalides sont exclues.
    Option « sans revisite » (env donné) : on parcourt les actions de la meilleure valeur Q à la moins bonne et on garde
    la première action valide qui mène à une architecture PAS ENCORE MESURÉE dans l'épisode (env.cache).
    L'agent ne tourne donc plus en rond : chaque coup apporte une nouvelle mesure. Si tous les voisins sont déjà
    connus, on revient à l'action de plus grande valeur Q."""
    with torch.no_grad():
        x = torch.as_tensor(etat, dtype=torch.float32, device=next(reseau.parameters()).device).unsqueeze(0)
        q = reseau(x)
        if utiliser_masque:
            q = q.masked_fill(~masque_actions_depuis_etats(x), -float('inf'))
    q = q[0].cpu()
    if env is not None:
        for a in torch.argsort(q, descending=True).tolist():
            if not env.action_valide(a):
                continue
            i, j = env.actions[a]
            suivante = env.archi.copy()
            suivante[i] -= 1
            suivante[j] += 1
            if tuple(int(n) for n in suivante) not in env.cache:
                return a
    return int(torch.argmax(q))
# ===== FIN BLOC COMMUN =====


# ===== BLOC COMMUN : evaluation_agent — identique dans DQN_training.py, test_model_DQN.py — ne pas modifier ici seul =====
def evaluer_politique(politique, env, theta0_deg, N_tot, departs, cache_commun=False):
    """Joue `politique` sur le problème (theta0_deg, N_tot) depuis chacun des `departs` (T coups chacun)
    et garde la meilleure architecture vue sur tous les départs.
    politique(etat, env) -> action. Retourne un dictionnaire (archi, G, SSL, HPBW, nb_evaluations).
    cache_commun = True : les R départs partagent la mémoire des architectures déjà mesurées sur ce problème ;
    une architecture n'est jamais mesurée (ni comptée) deux fois, comme pour les références."""
    meilleur = None
    nb_evaluations = 0
    cache = {} if cache_commun else None
    for archi_depart in departs:
        etat = env.reset(theta0_deg=theta0_deg, N_tot=N_tot, archi_depart=archi_depart, cache=cache)
        fini = False
        while not fini:
            etat, _, fini, info = env.step(politique(etat, env))
        nb_evaluations += info["nb_evaluations"]
        if meilleur is None or info["meilleur_SSL"] < meilleur["SSL"]:
            meilleur = {"archi": info["meilleure_archi"].copy(), "G": info["meilleur_G"],
                        "SSL": info["meilleur_SSL"], "HPBW": info["meilleur_HPBW"]}
    meilleur["nb_evaluations"] = nb_evaluations
    return meilleur
# ===== FIN BLOC COMMUN =====


# === Mémoire de rejeu (replay buffer) ===
class MemoireRejeu:
    """Stocke les dernières transitions (s, a, r, s', fini). Quand elle est pleine, la plus ancienne est écrasée (FIFO).
    echantillon() tire un batch au hasard : les transitions d'un batch ne se suivent pas, ce qui stabilise l'apprentissage."""
    def __init__(self, capacite, taille_etat):
        self.capacite = capacite
        self.etats = np.zeros((capacite, taille_etat), dtype=np.float32)
        self.actions = np.zeros(capacite, dtype=np.int64)
        self.recompenses = np.zeros(capacite, dtype=np.float32)
        self.etats_suivants = np.zeros((capacite, taille_etat), dtype=np.float32)
        self.finis = np.zeros(capacite, dtype=np.float32)
        self.position = 0                    # prochaine case à écrire (la plus ancienne quand la mémoire est pleine)
        self.taille = 0                      # nombre de transitions stockées

    def ajouter(self, etat, action, recompense, etat_suivant, fini):
        p = self.position
        self.etats[p], self.actions[p], self.recompenses[p] = etat, action, recompense
        self.etats_suivants[p], self.finis[p] = etat_suivant, float(fini)
        self.position = (p + 1) % self.capacite
        self.taille = min(self.taille + 1, self.capacite)

    def __len__(self):
        return self.taille

    def echantillon(self, taille_batch):
        idx = np.random.randint(0, self.taille, size=taille_batch)
        return (torch.from_numpy(self.etats[idx]), torch.from_numpy(self.actions[idx]),
                torch.from_numpy(self.recompenses[idx]), torch.from_numpy(self.etats_suivants[idx]),
                torch.from_numpy(self.finis[idx]))


# === Fonctions de l'apprentissage ===
def valeur_epsilon(pas, nb_pas_total, eps_debut, eps_fin, fraction_exploration):
    """Epsilon décroît linéairement de eps_debut à eps_fin sur les `fraction_exploration` premiers pas, puis reste à eps_fin."""
    progression = min(1.0, pas / (fraction_exploration * nb_pas_total))
    return eps_debut + progression * (eps_fin - eps_debut)

def cible_bellman(recompenses, finis, q_suivant_max, gamma):
    """Cible de Bellman : r + gamma * (1 - fini) * max_a' Q_cible(s', a'). Si fini = 1, il n'y a pas de futur : cible = r."""
    return recompenses + gamma * (1.0 - finis) * q_suivant_max

def q_suivant_max(reseau, reseau_cible, etats_suivants, double_dqn, utiliser_masque):
    """max_a' Q(s', a') estimé par le réseau cible (DQN classique), ou Double DQN si demandé."""
    with torch.no_grad():
        q_cible = reseau_cible(etats_suivants)
        masque = masque_actions_depuis_etats(etats_suivants) if utiliser_masque else None
        if masque is not None:
            q_cible = q_cible.masked_fill(~masque, -float('inf'))
        if not double_dqn:
            return q_cible.max(dim=1).values
        q_en_ligne = reseau(etats_suivants)                  # Double DQN : le réseau Q choisit a'...
        if masque is not None:
            q_en_ligne = q_en_ligne.masked_fill(~masque, -float('inf'))
        a_etoile = q_en_ligne.argmax(dim=1, keepdim=True)
        return q_cible.gather(1, a_etoile).squeeze(1)       # ... et le réseau cible l'évalue

def etape_apprentissage(reseau, reseau_cible, optimiseur, memoire):
    """Un pas de descente de gradient sur un batch tiré de la mémoire. Retourne la perte (Huber)."""
    s, a, r, s2, fini = (x.to(PERIPHERIQUE) for x in memoire.echantillon(TAILLE_BATCH))   # batch envoyé sur le GPU (ou CPU)
    q_joue = reseau(s).gather(1, a.unsqueeze(1)).squeeze(1)          # Q(s, a) des actions réellement jouées
    cible = cible_bellman(r, fini, q_suivant_max(reseau, reseau_cible, s2, DOUBLE_DQN, MASQUE_ACTIONS), GAMMA)
    perte = F.smooth_l1_loss(q_joue, cible)                          # perte de Huber (delta = 1)
    optimiseur.zero_grad()
    perte.backward()
    torch.nn.utils.clip_grad_norm_(reseau.parameters(), CLIP_GRADIENT)
    optimiseur.step()
    return perte.item()

def action_aleatoire(env, utiliser_masque):
    """Action d'exploration : au hasard parmi les 20 (ou parmi les valides si le masque est activé)."""
    if utiliser_masque:
        return int(np.random.choice(np.flatnonzero(env.masque_actions_valides())))
    return int(np.random.randint(env.nb_actions))


# === Problèmes de validation : 20 problèmes fixes + R départs fixes chacun (graine 47, indépendante des cas de test) ===
rng_validation = np.random.default_rng(GRAINE_VALIDATION)
env_validation = EnvReseauAntennes(T=T, recompense_invalide=RECOMPENSE_INVALIDE, graine=GRAINE_VALIDATION)
validation_theta0 = np.round(rng_validation.uniform(THETA0_MIN_DEG, THETA0_MAX_DEG, NB_PROBLEMES_VALIDATION), 2)
validation_N_tot = rng_validation.integers(N_TOT_MIN, N_TOT_MAX + 1, NB_PROBLEMES_VALIDATION)
validation_departs = []
for n in validation_N_tot:
    candidates = env_validation.archis_par_somme[int(n)]
    validation_departs.append(candidates[rng_validation.integers(len(candidates), size=R)])

def score_validation(reseau):
    """SSL moyen (meilleur vu sur R départs, politique gloutonne d'inférence) sur les problèmes de validation."""
    reseau.eval()
    politique = lambda etat, env: action_gloutonne(reseau, etat, INFERENCE_MASQUE, env if INFERENCE_SANS_REVISITE else None)
    ssl = [evaluer_politique(politique, env_validation, validation_theta0[p], int(validation_N_tot[p]),
                             validation_departs[p], INFERENCE_CACHE_COMMUN)["SSL"] for p in range(NB_PROBLEMES_VALIDATION)]
    reseau.train()
    return float(np.mean(ssl))


# === Création de l'agent ===
env = EnvReseauAntennes(T=T, theta0_min_deg=THETA0_MIN_DEG, theta0_max_deg=THETA0_MAX_DEG, N_tot_min=N_TOT_MIN,
                        N_tot_max=N_TOT_MAX, recompense_invalide=RECOMPENSE_INVALIDE, graine=GRAINE)
reseau = ReseauQ(TAILLE_ETAT, NB_ACTIONS, TAILLE_CACHEE).to(PERIPHERIQUE)
reseau_cible = ReseauQ(TAILLE_ETAT, NB_ACTIONS, TAILLE_CACHEE).to(PERIPHERIQUE)
reseau_cible.load_state_dict(reseau.state_dict())     # au départ, le réseau cible est une copie du réseau Q
reseau_cible.eval()
optimiseur = torch.optim.Adam(reseau.parameters(), lr=LR)
memoire = MemoireRejeu(TAILLE_MEMOIRE, TAILLE_ETAT)
nb_pas_total = N_EPISODES * T

nb_parametres = sum(p.numel() for p in reseau.parameters())
print(f"Réseau Q : {TAILLE_ETAT} → {TAILLE_CACHEE} → {TAILLE_CACHEE} → {NB_ACTIONS}, {nb_parametres} paramètres, calcul sur {PERIPHERIQUE}"
      + (f" ({torch.cuda.get_device_name(0)})" if PERIPHERIQUE == "cuda" else ""))
print(f"{N_EPISODES} épisodes de {T} coups = {nb_pas_total} pas ; DOUBLE_DQN = {DOUBLE_DQN}, MASQUE_ACTIONS = {MASQUE_ACTIONS}, "
      f"SANS_REVISITE = {SANS_REVISITE}, RECOMPENSE_MEILLEUR = {RECOMPENSE_MEILLEUR}\n")

courbes = np.full((5, N_EPISODES), np.nan)            # épisode, récompense totale, meilleur SSL, epsilon, perte moyenne
SSL_depart_episodes = np.zeros(N_EPISODES)
historique_validation = []                            # [épisode, SSL moyen de validation]
meilleur_score_validation, meilleur_episode_validation = np.inf, None

def valider(episode):
    """Validation + sauvegarde du modèle s'il bat le meilleur score de validation."""
    global meilleur_score_validation, meilleur_episode_validation
    score = score_validation(reseau)
    historique_validation.append([episode, score])
    message = ""
    if score < meilleur_score_validation:
        meilleur_score_validation, meilleur_episode_validation = score, episode
        torch.save(reseau.state_dict(), os.path.join(script_dir, 'dqn_model.pth'))
        message = "  ← meilleur score : modèle enregistré (dqn_model.pth)"
    print(f"   >>> Validation (épisode {episode:5d}) : SSL moyen = {score:7.2f} dB sur {NB_PROBLEMES_VALIDATION} problèmes{message}")

# === Boucle d'entraînement ===
t_debut = time.time()
pas = 0
valider(0)                                            # score du réseau non entraîné, pour comparaison
for episode in range(1, N_EPISODES + 1):
    etat = env.reset()                                # nouveau problème au hasard (theta0, N_tot, départ)
    SSL_depart_episodes[episode - 1] = env.SSL
    recompense_totale, pertes, fini = 0.0, [], False
    while not fini:
        epsilon = valeur_epsilon(pas, nb_pas_total, EPS_DEBUT, EPS_FIN, FRACTION_EXPLORATION)
        if np.random.rand() < epsilon:
            action = action_aleatoire(env, MASQUE_ACTIONS)               # exploration
        else:
            action = action_gloutonne(reseau, etat, MASQUE_ACTIONS, env if SANS_REVISITE else None)  # exploitation
        meilleur_avant = env.meilleur_SSL
        etat_suivant, recompense, fini, info = env.step(action)
        if RECOMPENSE_MEILLEUR and info["action_valide"]:
            recompense = max(0.0, meilleur_avant - info["SSL"])          # seul un NOUVEAU record est récompensé
        memoire.ajouter(etat, action, recompense, etat_suivant, fini)
        etat = etat_suivant
        recompense_totale += recompense
        pas += 1
        if len(memoire) >= ECHAUFFEMENT:
            pertes.append(etape_apprentissage(reseau, reseau_cible, optimiseur, memoire))
        if pas % SYNC_CIBLE == 0:
            reseau_cible.load_state_dict(reseau.state_dict())           # mise à jour du réseau cible

    courbes[:, episode - 1] = [episode, recompense_totale, info["meilleur_SSL"], epsilon,
                               np.mean(pertes) if pertes else np.nan]

    if episode % AFFICHAGE_TOUS == 0:
        d = slice(episode - AFFICHAGE_TOUS, episode)
        perte_moy = np.nanmean(courbes[4, d]) if np.any(np.isfinite(courbes[4, d])) else np.nan
        print(f"Épisode {episode:5d}/{N_EPISODES} | récompense moy. {np.mean(courbes[1, d]):+6.2f} | "
              f"SSL départ {np.mean(SSL_depart_episodes[d]):6.2f} → meilleur vu {np.mean(courbes[2, d]):6.2f} dB | "
              f"epsilon {epsilon:.3f} | perte {perte_moy:.4f} | {(time.time() - t_debut) / 60:4.1f} min")
    if episode % VALIDATION_TOUS == 0 or episode == N_EPISODES:
        valider(episode)

duree_entrainement = time.time() - t_debut
validation = np.array(historique_validation).T        # 2 x nb_validations


# === Enregistrement en .npy et .mat dans le dossier contenant le script ===
for nom, matrice in {'dqn_courbes': courbes, 'dqn_validation': validation}.items():
    np.save(os.path.join(script_dir, nom + '.npy'), matrice)
    savemat(os.path.join(script_dir, nom + '.mat'), {nom: matrice})

config = {
    "T": T, "THETA0_MIN_DEG": THETA0_MIN_DEG, "THETA0_MAX_DEG": THETA0_MAX_DEG, "N_TOT_MIN": N_TOT_MIN,
    "N_TOT_MAX": N_TOT_MAX, "RECOMPENSE_INVALIDE": RECOMPENSE_INVALIDE,
    "TAILLE_ETAT": TAILLE_ETAT, "NB_ACTIONS": NB_ACTIONS, "TAILLE_CACHEE": TAILLE_CACHEE,
    "N_EPISODES": N_EPISODES, "TAILLE_MEMOIRE": TAILLE_MEMOIRE, "TAILLE_BATCH": TAILLE_BATCH, "GAMMA": GAMMA,
    "LR": LR, "PERTE": "Huber (smooth_l1_loss, delta = 1)", "OPTIMISEUR": "Adam", "SYNC_CIBLE": SYNC_CIBLE,
    "EPS_DEBUT": EPS_DEBUT, "EPS_FIN": EPS_FIN, "FRACTION_EXPLORATION": FRACTION_EXPLORATION,
    "ECHAUFFEMENT": ECHAUFFEMENT, "CLIP_GRADIENT": CLIP_GRADIENT, "GRAINE": GRAINE,
    "R": R, "VALIDATION_TOUS": VALIDATION_TOUS, "NB_PROBLEMES_VALIDATION": NB_PROBLEMES_VALIDATION,
    "GRAINE_VALIDATION": GRAINE_VALIDATION, "DOUBLE_DQN": DOUBLE_DQN, "MASQUE_ACTIONS": MASQUE_ACTIONS,
    "SANS_REVISITE": SANS_REVISITE, "RECOMPENSE_MEILLEUR": RECOMPENSE_MEILLEUR,
    "INFERENCE_MASQUE": INFERENCE_MASQUE, "INFERENCE_SANS_REVISITE": INFERENCE_SANS_REVISITE,
    "INFERENCE_CACHE_COMMUN": INFERENCE_CACHE_COMMUN, "PERIPHERIQUE": PERIPHERIQUE,
    "validation_problemes": {"theta0_deg": validation_theta0.tolist(), "N_tot": validation_N_tot.tolist(),
                             "departs": [d.tolist() for d in validation_departs]},
    "resultats": {"meilleur_episode_validation": meilleur_episode_validation,
                  "meilleur_score_validation_dB": meilleur_score_validation,
                  "duree_entrainement_s": duree_entrainement, "nb_parametres": nb_parametres,
                  "nb_evaluations_SSL_entrainement": env.nb_evaluations_total},
}
with open(os.path.join(script_dir, 'dqn_config.json'), 'w', encoding='utf-8') as f:
    json.dump(config, f, indent=2, ensure_ascii=False)


# === Courbes d'entraînement ===
def moyenne_glissante(x, fenetre):
    x = np.asarray(x, dtype=float)
    sortie = np.full_like(x, np.nan)
    for i in range(len(x)):
        morceau = x[max(0, i - fenetre + 1):i + 1]
        if np.any(np.isfinite(morceau)):
            sortie[i] = np.nanmean(morceau)
    return sortie

bleu_clair, bleu, orange, gris = '#b7d3f6', '#2a78d6', '#eb6834', '#52514e'
episodes = courbes[0]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
panneaux = [(axes[0, 0], courbes[1], "Récompense totale par épisode", "Récompense (dB)"),
            (axes[0, 1], courbes[2], "Meilleur SSL vu par épisode", "SSL (dB)"),
            (axes[1, 0], courbes[4], "Perte de Huber moyenne par épisode", "Perte")]
for ax, y, titre, ylabel in panneaux:
    ax.plot(episodes, y, color=bleu_clair, linewidth=1, label="par épisode")
    ax.plot(episodes, moyenne_glissante(y, FENETRE_MOYENNE), color=bleu, linewidth=2,
            label=f"moyenne glissante ({FENETRE_MOYENNE} épisodes)")
    ax.set_title(titre)
    ax.set_xlabel("Épisode")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
axes[1, 0].set_yscale('log')
axes[1, 1].plot(episodes, courbes[3], color=bleu, linewidth=2)
axes[1, 1].set_title("Exploration epsilon")
axes[1, 1].set_xlabel("Épisode")
axes[1, 1].set_ylabel("epsilon")
ax = axes[0, 2]
ax.plot(validation[0], validation[1], color=bleu, linewidth=2, marker='o', markersize=6)
ax.plot([meilleur_episode_validation], [meilleur_score_validation], 'o', color=orange, markersize=10,
        label=f"modèle retenu (épisode {meilleur_episode_validation}) : {meilleur_score_validation:.2f} dB")
ax.set_title(f"Validation ({NB_PROBLEMES_VALIDATION} problèmes, R = {R}, ε = 0)")
ax.set_xlabel("Épisode")
ax.set_ylabel("SSL moyen (dB)")
ax.legend(fontsize=8)
axes[1, 2].axis('off')
axes[1, 2].text(0.0, 0.9, f"Durée : {duree_entrainement / 60:.1f} min\n{N_EPISODES} épisodes, {nb_pas_total} pas\n"
                f"gamma = {GAMMA}, lr = {LR}, batch = {TAILLE_BATCH}\nmémoire = {TAILLE_MEMOIRE}, cible tous les {SYNC_CIBLE} pas\n"
                f"Double DQN = {DOUBLE_DQN}, masque = {MASQUE_ACTIONS}\n"
                f"sans revisite = {SANS_REVISITE}, récompense meilleur = {RECOMPENSE_MEILLEUR}",
                va='top', fontsize=10, color=gris)
for ax in axes.flat:
    ax.grid(True, color='#e0e0e0', linewidth=0.8)
plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'dqn_courbes_entrainement.png'), dpi=120)


# === Résumé ===
print("\n" + "=" * 80)
print("RÉSUMÉ DE L'ENTRAÎNEMENT")
print("=" * 80)
print(f"Durée : {duree_entrainement / 60:.1f} min ({N_EPISODES} épisodes, {nb_pas_total} pas, "
      f"{env.nb_evaluations_total} évaluations du SSL)")
print(f"Validation avant entraînement : {validation[1, 0]:.2f} dB")
print(f"Meilleure validation          : {meilleur_score_validation:.2f} dB (épisode {meilleur_episode_validation})")
print(f"Dernière validation           : {validation[1, -1]:.2f} dB (épisode {int(validation[0, -1])})")
print(f"Récompense moyenne des {FENETRE_MOYENNE} derniers épisodes : {np.mean(courbes[1, -FENETRE_MOYENNE:]):+.2f} dB")
print("✅ dqn_model.pth, dqn_config.json, dqn_courbes, dqn_validation (.npy/.mat) et dqn_courbes_entrainement.png enregistrés.")
plt.show()
