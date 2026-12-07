"""
env_antennes.py — module de développement (non livré).

Contient les BLOCS COMMUNS qui seront copiés tels quels dans les scripts du dossier livrable/ :
  - parametres_physiques           : constantes physiques du réseau (identiques au cours) ;
  - calcul_AF_performance_metrics  : la fonction du professeur, copiée MOT POUR MOT depuis prof/test_model_FFNN.py ;
  - mesurer                        : petite enveloppe qui fixe theta0 puis appelle la fonction du professeur ;
  - environnement                  : la classe EnvReseauAntennes (l'« environnement » de l'apprentissage par renforcement).

Les vérifications sont dans outils/verifier_env.py.
"""
import numpy as np
from scipy.signal import find_peaks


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
