import torch
import torch.nn as nn
import numpy as np
import os
import json
import random
import time
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.io import savemat
import sys
sys.stdout.reconfigure(encoding='utf-8')   # accents et symboles (→, ✅) affichés sans erreur, même si la sortie est redirigée (fichier, IDE)

### Affichage visuel de démarcation (alternative à l'effacement console)
def clear_console():
    print("\n" + "="*80 + "\n" + " "*30 + "NOUVELLE EXÉCUTION\n" + "="*80 + "\n")

# Appel immédiat au début du script
clear_console()

# =====================================================================================================
# test_model_DQN.py — évalue l'agent DQN entraîné sur les cas de test et le compare à l'optimum exact
#                     et aux deux références (recherche aléatoire, recherche gloutonne).
# Lit (dans le dossier du script) : dqn_config.json, dqn_model.pth (DQN_training.py),
#                                   cas_test.npy, cas_test_references.npy (cas_test_RL.py)
# Fichiers créés dans le dossier du script :
#   dqn_resultats_test.npy / .mat       12 x M : voir la liste des lignes plus bas
#   dqn_architectures_test.npy / .mat    5 x M : architecture trouvée par le DQN [N1..N5]
#   dqn_test_comparaison.png             SSL par cas et écarts à l'optimum
#   dqn_test_diagramme.png               diagramme de rayonnement d'un cas (DQN contre optimum)
# =====================================================================================================

# === Paramètres modifiables ===
###########################
GRAINE = 46              # graine de random, NumPy, PyTorch et des départs de l'agent
seuil_dB = 0.5           # un résultat est « proche de l'optimum » s'il est à moins de 0.5 dB de l'optimum
cas_diagramme = None     # numéro du cas (0..M-1) dont on trace le diagramme ; None = le cas du cours (θ0 = 112.36°, N_tot = 28)
###########################

random.seed(GRAINE)
np.random.seed(GRAINE)
torch.manual_seed(GRAINE)
torch.set_num_threads(1)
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


# ===== BLOC COMMUN : references — identique dans cas_test_RL.py, test_model_DQN.py — ne pas modifier ici seul =====
# === Toutes les architectures possibles ===
# 11^5 = 161 051 vecteurs [N1..N5] avec chaque Ni dans 0..10, rangés dans l'ordre « lexicographique »
# ([0,0,0,0,0], [0,0,0,0,1], ..., [10,10,10,10,10]). C'est l'ordre d'énumération utilisé partout.
toutes_archis = np.indices([max_elements + 1] * max_rings).reshape(max_rings, -1).T
somme_archis = toutes_archis.sum(axis=1)

def architectures_de_somme(N_tot):
    """Toutes les architectures dont la somme vaut N_tot (ordre d'énumération conservé)."""
    return toutes_archis[somme_archis == N_tot]


# === Évaluateur avec budget ===
class EvaluateurBudget:
    """Mesure des architectures avec le code du professeur, en comptant les évaluations DISTINCTES.
    Une architecture déjà mesurée ne coûte rien (cache). Quand le budget est atteint, ssl() renvoie None."""
    def __init__(self, theta0_deg, budget):
        self.theta0_deg = theta0_deg
        self.budget = budget
        self.cache = {}                      # architecture (tuple) -> SSL
        self.meilleure_archi = None
        self.meilleur_SSL = np.inf

    def nb_evaluations(self):
        return len(self.cache)

    def epuise(self):
        return len(self.cache) >= self.budget

    def ssl(self, archi):
        cle = tuple(int(n) for n in archi)
        if cle not in self.cache:
            if self.epuise():
                return None
            _, SSL, _ = mesurer(cle, self.theta0_deg)
            self.cache[cle] = SSL
            if SSL < self.meilleur_SSL:          # inégalité stricte : en cas d'égalité on garde la première trouvée
                self.meilleur_SSL = SSL
                self.meilleure_archi = np.array(cle)
        return self.cache[cle]


# === Référence 0 : optimum exact par recherche exhaustive ===
def recherche_exhaustive(theta0_deg, N_tot):
    """Mesure TOUTES les architectures de somme N_tot. Retourne (archi optimale, SSL optimal, tableau de tous les SSL)."""
    candidates = architectures_de_somme(N_tot)
    tous_SSL = np.zeros(len(candidates))
    for idx, archi in enumerate(candidates):
        _, tous_SSL[idx], _ = mesurer(archi, theta0_deg)
    idx_opt = np.argmin(tous_SSL)                # argmin renvoie le PREMIER minimum : égalité → premier dans l'ordre d'énumération
    return candidates[idx_opt].copy(), tous_SSL[idx_opt], tous_SSL


# === Référence 1 : recherche aléatoire ===
def recherche_aleatoire(theta0_deg, N_tot, budget):
    """Tire des architectures au hasard (somme N_tot) jusqu'à avoir mesuré `budget` architectures distinctes."""
    candidates = architectures_de_somme(N_tot)
    ev = EvaluateurBudget(theta0_deg, min(budget, len(candidates)))
    while not ev.epuise():
        ev.ssl(candidates[np.random.randint(len(candidates))])
    return ev


# === Référence 2 : recherche locale gloutonne avec redémarrages ===
def voisins(archi):
    """Les architectures atteignables en déplaçant UN élément de l'anneau i vers l'anneau j (mêmes 20 coups que l'agent)."""
    liste = []
    for i in range(max_rings):
        for j in range(max_rings):
            if i != j and archi[i] > 0 and archi[j] < max_elements:
                v = archi.copy()
                v[i] -= 1
                v[j] += 1
                liste.append(v)
    return liste

def recherche_gloutonne(theta0_deg, N_tot, budget):
    """Part d'une architecture aléatoire ; à chaque pas, mesure tous les voisins et va au meilleur.
    Si aucun voisin n'améliore le SSL (optimum local), redémarre d'une nouvelle architecture aléatoire.
    S'arrête quand `budget` évaluations distinctes ont été faites. Retourne (évaluateur, nombre de redémarrages)."""
    candidates = architectures_de_somme(N_tot)
    ev = EvaluateurBudget(theta0_deg, min(budget, len(candidates)))
    nb_departs = 0
    while not ev.epuise():
        # nouveau départ : une architecture aléatoire encore jamais mesurée
        while True:
            courante = candidates[np.random.randint(len(candidates))].copy()
            if tuple(int(n) for n in courante) not in ev.cache:
                break
        SSL_courant = ev.ssl(courante)
        nb_departs += 1
        while not ev.epuise():
            meilleur_voisin, SSL_meilleur_voisin = None, SSL_courant
            for v in voisins(courante):
                s = ev.ssl(v)
                if s is None:                    # budget épuisé au milieu du voisinage
                    break
                if s < SSL_meilleur_voisin:
                    meilleur_voisin, SSL_meilleur_voisin = v, s
            if meilleur_voisin is None:          # aucun voisin meilleur : optimum local → redémarrage
                break
            courante, SSL_courant = meilleur_voisin, SSL_meilleur_voisin
    return ev, nb_departs - 1
# ===== FIN BLOC COMMUN =====


# === Chargement de la configuration, du modèle et des cas de test ===
with open(os.path.join(script_dir, 'dqn_config.json'), encoding='utf-8') as f:
    config = json.load(f)
# options d'inférence ; absentes des configurations du module 3 : on reprend alors les options d'entraînement (False)
INFERENCE_MASQUE = config.get("INFERENCE_MASQUE", config.get("MASQUE_ACTIONS", False))
INFERENCE_SANS_REVISITE = config.get("INFERENCE_SANS_REVISITE", config.get("SANS_REVISITE", False))
INFERENCE_CACHE_COMMUN = config.get("INFERENCE_CACHE_COMMUN", False)
T, R = config["T"], config["R"]

reseau = ReseauQ(config["TAILLE_ETAT"], config["NB_ACTIONS"], config["TAILLE_CACHEE"])
reseau.load_state_dict(torch.load(os.path.join(script_dir, 'dqn_model.pth'), map_location='cpu'))   # inférence sur CPU
reseau.eval()                                              # inférence : pas d'apprentissage
env = EnvReseauAntennes(T=T, recompense_invalide=config["RECOMPENSE_INVALIDE"], graine=GRAINE)

def politique_DQN(etat, env):
    """Politique gloutonne (epsilon = 0) reconstruite depuis dqn_config.json."""
    return action_gloutonne(reseau, etat, INFERENCE_MASQUE, env if INFERENCE_SANS_REVISITE else None)

cas_test = np.load(os.path.join(script_dir, 'cas_test.npy'))                       # 3 x M : theta0, N_tot, SSL optimal
cas_test_references = np.load(os.path.join(script_dir, 'cas_test_references.npy'))  # 4 x M : SSL aléa, SSL glouton, évals, évals
M = cas_test.shape[1]
B = R * (T + 1)                                            # budget des références enregistrées par cas_test_RL.py

print(f"Modèle : dqn_model.pth (épisode {config['resultats']['meilleur_episode_validation']} sur {config['N_EPISODES']}, "
      f"validation {config['resultats']['meilleur_score_validation_dB']:.2f} dB)")
print(f"Inférence : R = {R} départs de T = {T} coups, epsilon = 0, INFERENCE_MASQUE = {INFERENCE_MASQUE}, "
      f"INFERENCE_SANS_REVISITE = {INFERENCE_SANS_REVISITE}, INFERENCE_CACHE_COMMUN = {INFERENCE_CACHE_COMMUN}")
print(f"{M} cas de test\n")


# === Boucle sur les cas de test ===
# Lignes de dqn_resultats_test (12 x M) :
#   0 theta0 (°)   1 N_tot   2 SSL optimal   3 SSL DQN   4 G DQN   5 HPBW DQN   6 évaluations DQN   7 temps DQN (s)
#   8 SSL aléatoire au même nombre d'évaluations que le DQN   9 SSL glouton au même nombre d'évaluations que le DQN
#   10 SSL aléatoire (budget B)   11 SSL glouton (budget B)
resultats = np.zeros((12, M))
dqn_architectures_test = np.zeros((5, M))
t_debut = time.time()
for m in range(M):
    theta0_deg, N_tot, SSL_opt = cas_test[0, m], int(cas_test[1, m]), cas_test[2, m]

    # --- agent DQN : R départs aléatoires, on garde la meilleure architecture vue ---
    candidates = env.archis_par_somme[N_tot]
    departs = candidates[env.rng.integers(len(candidates), size=R)]
    t0 = time.time()
    res = evaluer_politique(politique_DQN, env, theta0_deg, N_tot, departs, INFERENCE_CACHE_COMMUN)
    temps_DQN = time.time() - t0

    # --- références avec EXACTEMENT le même nombre d'évaluations du SSL que le DQN sur ce cas ---
    budget = res["nb_evaluations"]
    ev_alea = recherche_aleatoire(theta0_deg, N_tot, budget)
    ev_glou, _ = recherche_gloutonne(theta0_deg, N_tot, budget)

    resultats[:, m] = [theta0_deg, N_tot, SSL_opt, res["SSL"], res["G"], res["HPBW"], budget, temps_DQN,
                       ev_alea.meilleur_SSL, ev_glou.meilleur_SSL, cas_test_references[0, m], cas_test_references[1, m]]
    dqn_architectures_test[:, m] = res["archi"]
    print(f"Cas {m + 1:3d}/{M} | theta0 = {theta0_deg:6.2f}°  N_tot = {N_tot:2d} | optimum {SSL_opt:6.2f} dB | "
          f"DQN {res['SSL']:6.2f} dB {res['archi']} ({budget:3d} évals) | aléatoire {ev_alea.meilleur_SSL:6.2f} | "
          f"glouton {ev_glou.meilleur_SSL:6.2f}")
duree = time.time() - t_debut


# === Enregistrement en .npy et .mat dans le dossier contenant le script ===
for nom, matrice in {'dqn_resultats_test': resultats, 'dqn_architectures_test': dqn_architectures_test}.items():
    np.save(os.path.join(script_dir, nom + '.npy'), matrice)
    savemat(os.path.join(script_dir, nom + '.mat'), {nom: matrice})


# === Métriques (CLAUDE.md §6) ===
SSL_opt_tous = resultats[2]
methodes = [  # nom, SSL, nombre d'évaluations
    ("Agent DQN", resultats[3], resultats[6]),
    ("Aléatoire (même nb d'évals que le DQN)", resultats[8], resultats[6]),
    ("Glouton (même nb d'évals que le DQN)", resultats[9], resultats[6]),
    (f"Aléatoire (budget B = {B})", resultats[10], cas_test_references[2]),
    (f"Glouton (budget B = {B})", resultats[11], cas_test_references[3]),
]
print("\n" + "=" * 110)
print(f"RÉSUMÉ sur {M} cas de test — optimum exhaustif : SSL moyen {np.mean(SSL_opt_tous):.2f} dB, "
      f"médian {np.median(SSL_opt_tous):.2f} dB")
print("=" * 110)
print(f"{'Méthode':42s} | {'SSL moy.':>8s} | {'SSL méd.':>8s} | {'écart moy.':>10s} | {'écart méd.':>10s} | "
      f"{'< ' + str(seuil_dB) + ' dB':>8s} | {'optimum':>7s} | {'évals':>5s}")
for nom, SSL, evals in methodes:
    ecart = SSL - SSL_opt_tous
    print(f"{nom:42s} | {np.mean(SSL):8.2f} | {np.median(SSL):8.2f} | {np.mean(ecart):10.2f} | {np.median(ecart):10.2f} | "
          f"{100 * np.mean(ecart <= seuil_dB):7.0f}% | {100 * np.mean(ecart <= 1e-9):6.0f}% | {np.mean(evals):5.0f}")
ecart_DQN = resultats[3] - SSL_opt_tous
print(f"\nDQN : meilleur que le glouton (même budget) dans {np.sum(resultats[3] < resultats[9] - 1e-9)} cas, "
      f"égal dans {np.sum(np.abs(resultats[3] - resultats[9]) <= 1e-9)}, moins bon dans {np.sum(resultats[3] > resultats[9] + 1e-9)}")
print(f"DQN : cas sous −20 dB : {np.sum(resultats[3] <= -20)} / {M} (optimum sous −20 dB : {np.sum(SSL_opt_tous <= -20)} / {M})")
print(f"DQN : pire écart à l'optimum {np.max(ecart_DQN):.2f} dB (cas {np.argmax(ecart_DQN) + 1})")
print(f"G conservé : écart max |G − 20·log10(N_tot)| = {np.max(np.abs(resultats[4] - 20 * np.log10(resultats[1]))):.4f} dB ; "
      f"HPBW moyen {np.mean(resultats[5]):.2f}°")
print(f"Temps moyen par cas : DQN {np.mean(resultats[7]):.3f} s ; durée totale (DQN + références) {duree / 60:.1f} min")


# === Figure 1 : SSL par cas et écarts à l'optimum ===
bleu, orange, vert, gris = '#2a78d6', '#eb6834', '#3a9a5b', '#52514e'
ordre = np.argsort(SSL_opt_tous)
x = np.arange(1, M + 1)
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
ax = axes[0]
ax.plot(x, SSL_opt_tous[ordre], color=gris, linewidth=2, label=f"optimum exhaustif (moy. {np.mean(SSL_opt_tous):.2f} dB)")
ax.plot(x, resultats[3, ordre], 'o', color=bleu, markersize=4, label=f"DQN (moy. {np.mean(resultats[3]):.2f} dB)")
ax.plot(x, resultats[9, ordre], 'x', color=orange, markersize=4, label=f"glouton, même budget (moy. {np.mean(resultats[9]):.2f} dB)")
ax.plot(x, resultats[8, ordre], '.', color=vert, markersize=4, label=f"aléatoire, même budget (moy. {np.mean(resultats[8]):.2f} dB)")
ax.set_title("SSL par cas de test (cas triés par SSL optimal)")
ax.set_xlabel("Cas (trié)")
ax.set_ylabel("SSL (dB)")
ax.legend(fontsize=8)
ax = axes[1]
bornes = np.linspace(0, max(1.0, np.max(resultats[[3, 8, 9]] - SSL_opt_tous)), 30)
for ligne, couleur, nom in [(3, bleu, "DQN"), (9, orange, "glouton, même budget"), (8, vert, "aléatoire, même budget")]:
    ax.hist(resultats[ligne] - SSL_opt_tous, bins=bornes, histtype='step', linewidth=2, color=couleur,
            label=f"{nom} : {100 * np.mean(resultats[ligne] - SSL_opt_tous <= seuil_dB):.0f} % à < {seuil_dB} dB")
ax.axvline(seuil_dB, color=gris, linestyle='--', linewidth=1)
ax.set_title("Écart à l'optimum (SSL trouvé − SSL optimal)")
ax.set_xlabel("Écart (dB)")
ax.set_ylabel("Nombre de cas")
ax.legend(fontsize=8)
for ax in axes:
    ax.grid(True, color='#e0e0e0', linewidth=0.8)
plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'dqn_test_comparaison.png'), dpi=120)


# === Figure 2 : diagramme de rayonnement d'un cas (DQN contre optimum) ===
def diagramme(archi, theta0_deg):
    """Diagramme AF (dB) du code du professeur ; theta0 global fixé comme dans mesurer()."""
    global theta0
    theta0 = np.deg2rad(theta0_deg)
    AF_dB, _, _, _ = calcul_AF_performance_metrics(np.asarray(archi, dtype=int))
    return AF_dB

if cas_diagramme is None:                     # cas du cours : on calcule ici son optimum exhaustif
    theta0_deg, N_tot = 112.36, 28
    candidates = env.archis_par_somme[N_tot]
    archi_DQN = evaluer_politique(politique_DQN, env, theta0_deg, N_tot,
                                  candidates[env.rng.integers(len(candidates), size=R)], INFERENCE_CACHE_COMMUN)["archi"]
    archi_opt, _, _ = recherche_exhaustive(theta0_deg, N_tot)
    courbes_diag = [(np.array([6, 6, 6, 5, 5]), "architecture du cours", gris, ':')]
else:
    theta0_deg, N_tot = cas_test[0, cas_diagramme], int(cas_test[1, cas_diagramme])
    archi_DQN = dqn_architectures_test[:, cas_diagramme].astype(int)
    archi_opt = np.load(os.path.join(script_dir, 'cas_test_architectures_optimales.npy'))[:, cas_diagramme].astype(int)
    courbes_diag = []
courbes_diag = [(archi_opt, "optimum exhaustif", gris, '-'), (archi_DQN, "DQN", bleu, '--')] + courbes_diag

print(f"\n--- Diagramme : theta0 = {theta0_deg:.2f}°, N_tot = {N_tot} ---")
plt.figure(figsize=(10, 5))
for archi, nom, couleur, style in courbes_diag:
    G, SSL, HPBW = mesurer(archi, theta0_deg)
    print(f"{nom:22s} {np.asarray(archi)} : G = {G:.2f} dB, SSL = {SSL:.2f} dB, HPBW = {HPBW:.2f}°")
    plt.plot(theta_deg, diagramme(archi, theta0_deg), color=couleur, linestyle=style, linewidth=2,
             label=f"{nom} {[int(n) for n in archi]} : SSL = {SSL:.2f} dB")
plt.xlabel("Azimut (°)")
plt.ylabel("Gain (dB)")
plt.title(f"Diagramme de rayonnement - Azimut (θ0 = {theta0_deg:.2f}°, N_tot = {N_tot})")
plt.xlim([0, 360])
plt.ylim([-40, 0])
plt.grid(True)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'dqn_test_diagramme.png'), dpi=120)

print("\n✅ dqn_resultats_test, dqn_architectures_test (.npy/.mat), dqn_test_comparaison.png et dqn_test_diagramme.png enregistrés.")
plt.show()
