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

## Module 2 — Cas de test, optimum exhaustif, références (2026-11-24)
**Fait :**
- `livrable/cas_test_RL.py` : 100 cas (θ0 ~ U[0°,180°] arrondi à 0,01°, N_tot ~ U{8..42}, graine 46), optimum exhaustif avec le code du professeur,
  recherche aléatoire et recherche gloutonne (avec redémarrages) au même budget B = 8 × 21 = 168 évaluations distinctes.
  Enregistre `cas_test`, `cas_test_architectures_optimales`, `cas_test_difficulte`, `cas_test_references`, `cas_test_references_architectures` en .npy et .mat.
- `outils/verifier_cas_test.py` : vérifications a à e.

**Temps :** estimation préalable sur 3 cas → 5,8 min prévues pour M = 100 (coût mesuré ≈ 0,09 + 0,026·N_tot ms par évaluation) ; durée réelle **5,8 min**.
`verifier_cas_test.py` : ≈ 8 s.

**Résultats (sortie réelle, M = 100) :**
- SSL optimal moyen **−21,54 dB** (médiane −18,51 ; min −51,62 ; max −10,02). SSL moyen de toutes les architectures : −8,59 dB.
- 4 320 architectures par cas en moyenne ; **0,08 %** d'architectures à moins de 0,5 dB de l'optimum (médiane 0,047 % ≈ l'optimum seul).
- Aléatoire : SSL moyen −16,68 dB, écart moyen 4,86 dB (médian 3,01), 12 % des cas à < 0,5 dB, optimum exact 8 %.
- Glouton : SSL moyen −16,97 dB, écart moyen 4,58 dB (médian 2,87), 24 % des cas à < 0,5 dB, optimum exact 18 % ; 4,5 redémarrages par cas en moyenne.
  Meilleur que l'aléatoire dans 53 cas, égal dans 4, pire dans 43.
- Vérifications : 5/5 PASS (nombres d'architectures = formule, re-mesure exacte à 0 dB près, aucune référence sous l'optimum, .npy = .mat).
- Cas du cours (θ0 = 112,36°, N_tot = 28) : optimum `[7,6,6,6,3]` SSL −17,12 dB, G 28,94 dB, HPBW 78,92° ; `[6,6,6,5,5]` (−9,58 dB) est 2 503e sur 8 135.

**Observations / décisions :**
- Les cas sont **difficiles** : la cible à < 0,5 dB est presque toujours une seule architecture. Le seuil « à 0,5 dB » sera exigeant pour le DQN.
- Les SSL optimaux extrêmes (jusqu'à −51,6 dB) apparaissent pour θ0 proche de 0° ou 180°. Ils tirent la moyenne : au module 4, donner aussi la **médiane**.
- Le SSL dépend peu de θ0 sur de larges plages (AF ne dépend que de u = sin θ − sin θ0 dans la coupe φ = 0 ; θ0 ne fait que décaler la fenêtre visible).
  Vérifié : les cas 2 et 5 (θ0 = 114,27° / 56,35°, N_tot = 31) ont le même optimum à 10⁻⁴ dB près, alors que le HPBW change (78° / 31°).
- Le tirage des θ0 se fait en un seul tableau de taille M : changer M change aussi les N_tot tirés (reproductible à M fixé).
- Les deux références utilisent la même règle de comptage que l'environnement : seules les architectures distinctes comptent.

## Module 3 — Entraînement DQN (2026-11-24)
**Fait :**
- `livrable/DQN_training.py` : blocs communs du module 1 + 2 nouveaux blocs communs `reseau_Q` (ReseauQ 9 → 128 → 128 → 20, masque des actions
  calculé depuis l'état, action gloutonne) et `evaluation_agent` (`evaluer_politique`, réutilisé au module 4) ; `MemoireRejeu` ; boucle DQN
  (ε-greedy, Huber, Adam, cible tous les 500 pas, échauffement 1000, gradient coupé à 10) ; validation tous les 250 épisodes sur 20 problèmes fixes
  (graine 47, 8 départs fixes chacun) ; sauvegarde du meilleur modèle de validation ; `dqn_config.json`, `dqn_courbes`, `dqn_validation` (.npy/.mat), figure.
- `outils/verifier_entrainement_DQN.py` : extrait le code livré (blocs + `ast`) sans relancer l'entraînement ; contrôles a à f + comparaison g.
- En-tête du bloc `environnement` corrigé (il n'est pas dans `cas_test_RL.py`), dans toutes ses copies.

**Temps :** chronométrage préalable : 1 thread CPU 36 s contre 66 s avec le réglage par défaut (100 épisodes) ; pas d'apprentissage ≈ 3,5 ms
(Adam `foreach` testé : aucun gain) ; estimation ≈ 13 min pour 3000 épisodes. Durée réelle : **4,8 min**, puis **11,8 min** lors d'une seconde exécution
(ordinateur chargé par d'autres programmes). Les deux exécutions donnent des sorties **identiques** (reproductibilité vérifiée).
`verifier_entrainement_DQN.py` : ≈ 25 s.

**Résultats (sortie réelle) :**
- 20 372 paramètres ; 60 000 pas ; 38 347 évaluations du SSL.
- Validation (SSL moyen, 20 problèmes, R = 8, ε = 0), épisodes 0 → 3000 par pas de 250 :
  −14,69 ; −15,57 ; −16,62 ; −18,03 ; −17,82 ; −17,24 ; −17,16 ; −18,11 ; −18,35 ; −18,05 ; −18,16 ; −18,71 ; **−19,32** dB. Modèle retenu : épisode 3000.
- Récompense moyenne (100 épisodes) : +0,03 (début) → +6,41 dB (fin) ; meilleur SSL moyen par épisode −12,25 → −15,98 dB ; perte de Huber 0,86 → 0,12.
- Agent entraîné vs agent aléatoire (mêmes problèmes de validation et départs) : −19,32 dB contre −16,18 dB ; meilleur sur 16/20, égal 1, moins bon 3 ;
  76 évaluations du SSL en moyenne contre 118.
- Contrôles : 6/6 PASS ; blocs communs identiques ; `verifier_env.py` toujours 8/8.

**Observations / décisions :**
- **55 % des coups de l'agent entraîné sont invalides** (validation) : il améliore pendant ≈ 9 coups (médiane), puis rejoue un coup invalide en boucle
  (l'état ne change presque pas). Ces coups ne coûtent aucune évaluation mais sont perdus. → candidat n° 1 du module 5 : `MASQUE_ACTIONS = True`.
- La validation descend encore à l'épisode 3000 (meilleur score = dernier) → « plus d'épisodes » est aussi un candidat du module 5.
- Le DQN n'utilise que 76 des 168 évaluations du budget : au module 4, comparer aussi les références au **même nombre réel** d'évaluations.
- Un seul problème de validation est « presque équivalent » à un cas de test (N_tot = 24, sin θ0 identique à 10⁻³ près : 92,37° vs 88,98°) ; aucun n'est identique.

## Module 4 — Évaluation de l'agent sur les cas de test (2026-12-07)
**Fait :**
- `livrable/test_model_DQN.py` : reconstruit le réseau et la politique depuis `dqn_config.json`, joue les 100 cas de test (R = 8 départs, graine 46),
  relance l'aléatoire et le glouton **au même nombre d'évaluations que le DQN, cas par cas**, reprend les références à B = 168,
  enregistre `dqn_resultats_test` (12 × M) et `dqn_architectures_test` (5 × M) en .npy/.mat, figures `dqn_test_comparaison.png` et `dqn_test_diagramme.png`.
- Nouveau BLOC COMMUN `references` (`cas_test_RL.py` ↔ `test_model_DQN.py`) : seulement des marqueurs ajoutés dans `cas_test_RL.py`.
- BLOC COMMUN `reseau_Q` : paramètre optionnel `env` de `action_gloutonne` (option « sans revisite », utilisée au module 5) ; comportement inchangé sans lui.
- `outils/verifier_test_DQN.py` : contrôles a à f (re-mesure de chaque architecture DQN avec le code du professeur).

**Temps :** `test_model_DQN.py` 3,0 min ; `verifier_test_DQN.py` ≈ 25 s.

**Résultats (sortie réelle, modèle du module 3, inférence du cahier des charges) :**
- DQN : SSL moyen **−18,35 dB** (médian −17,61), écart moyen 3,19 dB (médian 1,10), 40 % à < 0,5 dB, optimum exact 27 %, 78 évaluations.
- Même nombre d'évaluations : aléatoire −15,06 dB, glouton −14,35 dB. Budget B = 168 : aléatoire −16,68, glouton −16,97. Optimum : −21,54.
- DQN meilleur que le glouton (même budget) dans 92 cas, égal 2, moins bon 6. 19 cas sous −20 dB (l'optimum : 37 cas).
- G conservé à 0,0004 dB près ; 0,68 s par cas. Cas du cours : DQN `[7,10,10,1,0]` −17,05 dB, optimum `[7,6,6,6,3]` −17,12 dB.
- Contrôles : 6/6 PASS ; blocs communs identiques.

**Observations :**
- Les 15 cas à l'optimum le plus profond (θ0 proche de 0°/180°) font la moitié de l'écart total (161 dB sur 319).
  Cas 40 : DQN `[8,9,6,1,0]` −25,28 dB, optimum `[9,9,6,0,0]` −51,62 dB à UN déplacement. L'agent boucle au lieu d'explorer.
- Diagnostic préalable (même modèle, autres départs) : masque à l'inférence −18,97 dB ; masque + « sans revisite » **−19,98 dB** (66 % à < 0,5 dB, 167 évaluations).
  → priorités du module 5 : masque, sans revisite, puis entraînement avec ces options.
- Avec peu d'évaluations (78), le glouton est pire que l'aléatoire : il dépense ≈ 20 évaluations par pas.

## Module 5 — Améliorations mesurées une par une + GPU (2026-12-07)
**Fait :**
- Drapeaux d'entraînement `SANS_REVISITE`, `RECOMPENSE_MEILLEUR` (en plus de `DOUBLE_DQN`, `MASQUE_ACTIONS`) ; drapeaux d'inférence `INFERENCE_MASQUE`,
  `INFERENCE_SANS_REVISITE`, `INFERENCE_CACHE_COMMUN` ; `reset(..., cache)` (bloc environnement), `evaluer_politique(..., cache_commun)`.
- Entraînement sur GPU : torch 2.15.0+cu132 (RTX 4060 Laptop, pilote CUDA 13.3) ; bascule automatique sur CPU sans carte NVIDIA.
- Validation : 100 problèmes tous les 500 épisodes (au lieu de 20 tous les 250).
- `outils/verifier_entrainement_DQN.py` : contrôle h (sans revisite) ; e rejoue avec le cache commun.

**Mesures (hors cas de test) :**
- Inférence, modèle du module 3, 100 cas : simple −18,17 ; + masque −18,97 ; + sans revisite −19,98 dB.
- Tour 1 (validation 20 problèmes, puis 100 problèmes de comparaison graine 48) : masque −17,89 ; masque+SR −18,14 ; +meilleur −19,45 ;
  +Double −17,90 ; γ 0,95 −18,66 ; module 3 −19,69. → la validation à 20 problèmes choisissait le bruit.
- Tour 2 (2 graines, validation 100) : aucun drapeau d'entraînement ne dépasse la variation due à la graine (−18,99 à −19,78 dB).
- 12 000 épisodes : validation plafonne vers −19,6 dB. Ensemble de 8 réseaux : −19,11 dB (écarté).
- **Cache commun** : seulement ≈ 98 architectures distinctes sur 168 évaluations avec un cache par départ ; ≈ 167 avec le cache commun ;
  module 3 −19,69 → −19,84, masque −18,82 → −19,68, D −19,42 → −19,71 (comparaison).
- Optimum exhaustif des 100 problèmes de comparaison : −22,73 dB (médian −19,61).

**Final (sortie réelle) :** entraînement GPU 3000 épisodes, meilleure validation −20,48 dB (épisode 1500) ; 34,9 min affichées dont ≈ 17 min de veille.
Test : DQN **−19,87 dB** (médian −18,20), écart moyen 1,68 dB, **écart médian 0,00**, 68 % à < 0,5 dB, **optimum exact 57 %**, 167 évaluations,
0,2 s par cas. Même budget : aléatoire −16,46, glouton −16,47. Meilleur que le glouton 80, égal 16, moins bon 4.
Contrôles : blocs identiques, verifier_env 8/8, verifier_entrainement 7/7, verifier_test 6/6.

**Observations :** −20 dB de moyenne manqué de 0,13 dB ; l'écart restant est concentré sur les optimums très profonds (θ0 ≈ 0°/180°).
Les machines se sont mises en veille deux fois pendant les essais (sauts d'horloge dans les journaux).

## Module 5 bis — R = 16, meilleure de 4 graines, nettoyage, rapport (2026-12-07)
**Fait (accord de l'équipe pour R = 16) :**
- R = 16 départs (DQN_training.py, cas_test_RL.py → références à B = 336, relancées : 14,7 min, mêmes cas, même optimum).
- Retrait des options d'entraînement sans gain prouvé : DOUBLE_DQN, MASQUE_ACTIONS, SANS_REVISITE, RECOMPENSE_MEILLEUR.
- 4 entraînements GPU en parallèle (≈ 20-21 min chacun) ; meilleure validation : g46 −21,23 (ép. 1500), g146 −21,03, g246 −20,87, g346 −20,75.
  Graine 46 retenue (= graine par défaut ; script identique à l'octet près à celui de l'essai).
- `RAPPORT.md` : synthèse du projet.
- CLAUDE.md §5 indique toujours « R = 8 » : modification refusée à l'outil (le fichier ne se modifie que sur demande explicite) → à mettre à jour par l'équipe.

**Résultats (sortie réelle, 100 cas de test) :** DQN **−20,72 dB** (médian −18,28), écart moyen 0,82 dB, médian 0,00, 78 % à < 0,5 dB, **optimum exact 67 %**,
328 mesures, 0,36 s par cas. Même budget : aléatoire −17,37, glouton −17,46. B = 336 : aléatoire −17,72, glouton −17,71.
Meilleur que le glouton 68, égal 28, moins bon 4. Pire écart 16,20 dB (cas 75).
Contrôles : blocs identiques, env 8/8, cas_test 5/5, entraînement 7/7, test 6/6.

## Module 6 — Livraison au professeur (2026-12-08)
**Fait :**
- `outils/preparer_livraison.py` → `livraison/DQN-Antennes_livrable.zip` (0,12 Mo) : un seul dossier `livrable/` (3 scripts + sorties de
  `cas_test_RL.py` + `dqn_model.pth` + `dqn_config.json`). Version simplifiée à la demande de l'équipe (d'abord : LISEZMOI, rapport,
  `code/` + `nos_resultats/` ; jugé trop chargé → LISEZMOI.md supprimé).
- Bogue trouvé : sortie redirigée sous Windows (cp1252) → `UnicodeEncodeError` sur « → » au premier `print`. Corrigé par
  `sys.stdout.reconfigure(encoding='utf-8')` dans les 3 scripts (+2 lignes : les cartes du code d'EXPLICATIONS sont décalées de 2).
- Paquet testé : zip décompressé dans un dossier vide → `test_model_DQN.py` : **−20,72 dB**, architectures et SSL identiques aux nôtres
  (seule la ligne « temps » diffère). Ce test a trouvé un fichier manquant (`cas_test_references.npy`), corrigé.
- Reproductibilité de l'entraînement : ré-entraînement GPU → exactement le même modèle (validation −21,23, test −20,72) ;
  ré-entraînement **CPU** : 25,6 min, validation −21,14 (ép. 2000), test **−20,39 dB** (écart moyen 1,15, optimum exact 66 %).
- `RAPPORT.md` : remarque interne sur CLAUDE.md retirée, « Comment reproduire » mis à jour.
