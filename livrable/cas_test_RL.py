import numpy as np
import os
import random
import time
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
# cas_test_RL.py — cas de test (theta0, N_tot) + optimum exact par recherche exhaustive
#                  + deux références à budget égal : recherche aléatoire et recherche locale gloutonne.
# Fichiers créés dans le dossier du script (.npy et .mat, même contenu) :
#   cas_test                            3 x M : theta0 (°), N_tot, SSL optimal (dB)
#   cas_test_architectures_optimales    5 x M : architecture optimale [N1..N5]
#   cas_test_difficulte                 3 x M : nb d'architectures testées, SSL moyen, % d'architectures à moins de 0.5 dB de l'optimum
#   cas_test_references                 4 x M : SSL aléatoire, SSL glouton, nb d'évaluations aléatoire, nb d'évaluations glouton
#   cas_test_references_architectures  10 x M : lignes 0-4 meilleure archi aléatoire, lignes 5-9 meilleure archi gloutonne
# =====================================================================================================

# === Paramètres modifiables ===
###########################
M = 100                  # nombre de cas de test (theta0, N_tot)
graine = 46              # graine des générateurs aléatoires (random et NumPy)
theta0_min_deg = 0       # theta0 tiré uniformément dans [0°, 180°], arrondi à 0.01°
theta0_max_deg = 180
N_tot_min = 8            # N_tot tiré uniformément (entier) dans [8, 42]
N_tot_max = 42
R = 16                   # nombre de départs de l'agent DQN à l'inférence (8 aux modules 2-5)
T = 20                   # nombre de coups par épisode
B = R * (T + 1)          # budget = 16 x 21 = 336 évaluations du SSL : le maximum que le DQN utilisera
                         # (à chaque départ : 1 mesure de l'architecture de départ + 20 coups)
seuil_dB = 0.5           # un résultat est « proche de l'optimum » s'il est à moins de 0.5 dB de l'optimum
###########################

random.seed(graine)
np.random.seed(graine)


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


# === Tirage des cas de test ===
theta0_cas = np.round(np.random.uniform(theta0_min_deg, theta0_max_deg, M), 2)
N_tot_cas = np.random.randint(N_tot_min, N_tot_max + 1, M)

cas_test = np.zeros((3, M))                              # theta0, N_tot, SSL optimal
cas_test_architectures_optimales = np.zeros((5, M))
cas_test_difficulte = np.zeros((3, M))                   # nb archis, SSL moyen, % à moins de seuil_dB
cas_test_references = np.zeros((4, M))                   # SSL aléatoire, SSL glouton, évals aléatoire, évals glouton
cas_test_references_architectures = np.zeros((10, M))    # archi aléatoire (0-4), archi gloutonne (5-9)
temps_exhaustif = np.zeros(M)
temps_references = np.zeros(M)
redemarrages_glouton = np.zeros(M)

print(f"{M} cas de test, budget des références B = {B} évaluations du SSL, seuil = {seuil_dB} dB\n")
t_debut = time.time()

# === Boucle principale ===
for m in range(M):
    theta0_deg, N_tot = theta0_cas[m], int(N_tot_cas[m])

    # --- optimum exhaustif ---
    t0 = time.time()
    archi_opt, SSL_opt, tous_SSL = recherche_exhaustive(theta0_deg, N_tot)
    temps_exhaustif[m] = time.time() - t0

    # --- références à budget égal ---
    t0 = time.time()
    ev_alea = recherche_aleatoire(theta0_deg, N_tot, B)
    ev_glou, redemarrages_glouton[m] = recherche_gloutonne(theta0_deg, N_tot, B)
    temps_references[m] = time.time() - t0

    # --- stockage ---
    cas_test[:, m] = [theta0_deg, N_tot, SSL_opt]
    cas_test_architectures_optimales[:, m] = archi_opt
    cas_test_difficulte[:, m] = [len(tous_SSL), np.mean(tous_SSL), 100 * np.mean(tous_SSL <= SSL_opt + seuil_dB)]
    cas_test_references[:, m] = [ev_alea.meilleur_SSL, ev_glou.meilleur_SSL, ev_alea.nb_evaluations(), ev_glou.nb_evaluations()]
    cas_test_references_architectures[:5, m] = ev_alea.meilleure_archi
    cas_test_references_architectures[5:, m] = ev_glou.meilleure_archi

    duree_totale = time.time() - t_debut
    print(f"Cas {m + 1:3d}/{M} | theta0 = {theta0_deg:6.2f}°  N_tot = {N_tot:2d} | {len(tous_SSL):5d} archis | "
          f"optimum {archi_opt} SSL = {SSL_opt:6.2f} dB | aléatoire {ev_alea.meilleur_SSL:6.2f} | "
          f"glouton {ev_glou.meilleur_SSL:6.2f} | {temps_exhaustif[m] + temps_references[m]:5.1f} s "
          f"(écoulé {duree_totale / 60:4.1f} min, reste ≈ {duree_totale / (m + 1) * (M - m - 1) / 60:4.1f} min)")


# === Enregistrement en .npy et .mat dans le dossier contenant le script ===
script_dir = os.path.dirname(os.path.abspath(__file__))
matrices = {
    'cas_test': cas_test,
    'cas_test_architectures_optimales': cas_test_architectures_optimales,
    'cas_test_difficulte': cas_test_difficulte,
    'cas_test_references': cas_test_references,
    'cas_test_references_architectures': cas_test_references_architectures,
}
for nom, matrice in matrices.items():
    np.save(os.path.join(script_dir, nom + '.npy'), matrice)
    savemat(os.path.join(script_dir, nom + '.mat'), {nom: matrice})


# === Résumé ===
SSL_opt_tous = cas_test[2]
print("\n" + "=" * 80)
print(f"RÉSUMÉ sur {M} cas de test (budget des références : {B} évaluations du SSL)")
print("=" * 80)
print(f"SSL optimal moyen (recherche exhaustive)        : {np.mean(SSL_opt_tous):7.2f} dB")
print(f"Nombre moyen d'architectures testées par cas    : {np.mean(cas_test_difficulte[0]):7.0f}")
print(f"% moyen d'architectures à moins de {seuil_dB} dB de l'optimum : {np.mean(cas_test_difficulte[2]):5.2f} %")
for nom, ligne_SSL, ligne_eval in [("Recherche aléatoire", 0, 2), ("Recherche gloutonne", 1, 3)]:
    SSL_ref = cas_test_references[ligne_SSL]
    ecart = SSL_ref - SSL_opt_tous
    print(f"\n--- {nom} ---")
    print(f"SSL moyen                        : {np.mean(SSL_ref):7.2f} dB")
    print(f"Écart moyen à l'optimum          : {np.mean(ecart):7.2f} dB")
    print(f"% de cas à moins de {seuil_dB} dB        : {100 * np.mean(ecart <= seuil_dB):6.1f} %")
    print(f"% de cas où l'optimum est trouvé : {100 * np.mean(ecart <= 1e-9):6.1f} %")
    print(f"Évaluations du SSL par cas       : {np.mean(cas_test_references[ligne_eval]):7.1f}")
print(f"\nRedémarrages moyens du glouton (optimums locaux rencontrés) : {np.mean(redemarrages_glouton):.1f}")
print(f"\nTemps moyen par cas : exhaustif {np.mean(temps_exhaustif):.2f} s, références {np.mean(temps_references):.2f} s")
print(f"Temps total : {(time.time() - t_debut) / 60:.1f} min")
print("✅ Fichiers cas_test*.npy et cas_test*.mat enregistrés dans le dossier du script.")
