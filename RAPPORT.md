# Rapport — DQN pour minimiser le SSL d'un réseau d'antennes circulaire

INSAT, année 2026/2027 — encadrant : Pr. Naoufel Ismail.
Ce rapport résume **tout le travail fait**, les essais qui ont marché, ceux qui n'ont pas marché, et le résultat final.
Les détails de chaque fichier sont dans `EXPLICATIONS.md`, l'historique jour par jour dans `JOURNAL.md`.

---

## 1. Le problème

- Réseau du cours : 5 anneaux concentriques, 0 à 10 éléments par anneau, 2,45 GHz, r0 = 0,2λ, Δr = 0,5λ.
- Données : un angle de pointage θ0 ∈ [0°, 180°] et un nombre total d'éléments N_tot ∈ [8, 42] (donc un gain fixé G = 20·log10(N_tot)).
- But : trouver la répartition des N_tot éléments entre les anneaux qui donne le **SSL le plus bas** (niveau du plus grand lobe secondaire, en dB).
- Le SSL, le gain et le HPBW sont **toujours** calculés avec la fonction du professeur `calcul_AF_performance_metrics`, recopiée mot pour mot.

### À propos de « −21,54 dB »
**−21,54 dB n'est pas un score de l'agent.** C'est la moyenne, sur les 100 cas de test, de l'**optimum exact** trouvé en mesurant
**toutes** les architectures possibles (≈ 4 320 par cas). C'est donc le **plafond** : aucune méthode ne peut faire mieux en moyenne.
De plus, pour 63 cas sur 100, même l'optimum est au-dessus de −20 dB : « chaque cas sous −20 dB » est physiquement impossible.
L'objectif atteignable est une **moyenne** sous −20 dB, le plus près possible de −21,54 dB.

---

## 2. La méthode : apprentissage par renforcement (DQN)

| Élément | Choix |
|---|---|
| Épisode | un problème (θ0, N_tot) tiré au hasard, départ d'une architecture aléatoire de somme N_tot, **T = 20 coups** |
| Action (20) | déplacer **un** élément de l'anneau i vers l'anneau j (i ≠ j). N_tot ne change pas, donc **G reste fixé** |
| État (9 nombres) | N1..N5 / 10, sin θ0, N_tot / 50, SSL / 30, fraction de coups restants |
| Récompense | SSL_avant − SSL_après (dB) : positive quand le SSL baisse ; −0,1 pour un coup impossible |
| Réseau Q | MLP 9 → 128 → 128 → 20 (ReLU), PyTorch |
| Apprentissage | mémoire de rejeu 50 000, batch 64, γ = 0,9, perte de Huber, Adam lr 10⁻³, réseau cible tous les 500 pas, ε de 1 à 0,05 sur 70 % des pas, 3000 épisodes |
| Inférence | politique gloutonne (ε = 0) depuis R départs aléatoires, on garde la meilleure architecture vue |

**Références au même budget** (même nombre de mesures du SSL, en comptant les architectures **distinctes**) :
recherche aléatoire, et recherche locale gloutonne (essayer les 20 voisins, aller au meilleur, redémarrer en cas d'optimum local).

---

## 3. Ce qui a été fait, module par module

| Module | Contenu | Commit |
|---|---|---|
| 0 | Dépôt, README, requirements, journal, explications (le RL en mots simples) | `1f1f4dc` |
| 1 | Environnement `EnvReseauAntennes` + 8 contrôles (cas du cours : G 28,94 dB, SSL −9,58 dB, HPBW 76,76°) | `d42f34f` |
| 2 | `cas_test_RL.py` : 100 cas de test, optimum exhaustif, références aléatoire et gloutonne | `a81921e` |
| 3 | `DQN_training.py` : réseau Q, mémoire de rejeu, ε-greedy, réseau cible, courbes | `7ba826e` |
| 4 | `test_model_DQN.py` : DQN contre optimum et références, figures, contrôles (re-mesure des architectures) | `c0c746b` |
| 5 | Améliorations mesurées une par une, entraînement sur GPU | `60b1059` |
| 5 bis | R = 16 départs, plusieurs graines, nettoyage des options inutiles, ce rapport | (dernier commit) |

---

## 4. Le diagnostic : pourquoi l'agent du module 3 plafonnait

Agent du module 3 sur les 100 cas de test : **−18,35 dB**, alors que l'optimum est à −21,54 dB. Trois défauts mesurés :

1. **55 % de ses coups étaient impossibles** (vider un anneau vide, remplir un anneau plein). Il rejouait le même coup invalide en boucle.
2. **Il tournait en rond** : « 1→2 » puis « 2→1 », etc. Exemple, cas 40 (θ0 = 176,22°, N_tot = 24) : il s'arrête à `[8,9,6,1,0]` (−25,3 dB)
   alors que l'optimum `[9,9,6,0,0]` (−51,6 dB) est **à un seul déplacement**.
3. **Les 8 départs se gênaient** : ils retombaient dans les mêmes vallées et re-mesuraient les mêmes architectures.
   Sur 168 mesures, seules ≈ 98 étaient des architectures différentes : **40 % du budget était gaspillé**.

---

## 5. Les essais (tous mesurés hors des cas de test)

Pour ne pas tricher, tous les choix ont été faits sur des problèmes **qui ne sont pas les cas de test** :
100 problèmes de validation (graine 47) et 100 problèmes de comparaison (graine 48, optimum exhaustif moyen −22,73 dB).

### 5.1 Ce qui a marché (inférence)
Même réseau (module 3), 100 cas, même budget :

| Inférence | SSL moyen | Cas à < 0,5 dB de l'optimum |
|---|---|---|
| gloutonne simple | −18,17 dB | 39 % |
| + masque des coups impossibles | −18,97 dB | 46 % |
| + « sans revisite » (jamais une architecture déjà mesurée) | −19,98 dB | 66 % |

Puis le **cache commun aux départs** (problèmes de comparaison) : −19,69 → −19,84 dB pour le modèle du module 3,
et de +0,3 à +0,9 dB pour les autres modèles. Chaque mesure du SSL porte enfin sur une architecture nouvelle.

Ces trois idées ne changent pas le DQN : l'ordre des coups vient toujours des valeurs Q. On interdit seulement ce qui est
impossible ou déjà connu, comme un ingénieur ne relance pas une simulation déjà faite.

### 5.2 Ce qui n'a pas marché (entraînement) — retiré du code
| Essai | Résultat |
|---|---|
| Masque des coups impossibles **pendant l'entraînement** | −19,27 / −19,63 dB (2 graines) contre −19,36 / −19,45 sans : pas de gain net |
| « Sans revisite » + récompense « nouveau record » pendant l'entraînement | −19,78 / −19,67 dB : dans le bruit |
| Récompense « nouveau record » seule | −19,15 / −18,99 dB : moins bien |
| Double DQN | −17,90 dB (comparaison) contre −19,69 : moins bien |
| γ = 0,95 | −18,66 dB (comparaison) : moins bien |
| 12 000 épisodes au lieu de 3000 | la validation plafonne vers −19,6 dB |
| Ensemble de 8 réseaux (moyenne des Q) | −19,11 dB : moins bien que le meilleur réseau seul |

**Leçon principale : la graine compte autant que les réglages.** Deux entraînements identiques sauf la graine donnent jusqu'à 1,4 dB d'écart.
Avec seulement 20 problèmes de validation (module 3), on choisissait le modèle qui avait eu de la chance. D'où :
- validation sur **100** problèmes (au lieu de 20) ;
- **plusieurs graines**, et on garde la meilleure **sur la validation** ;
- les options d'entraînement sans gain prouvé ont été **retirées** du code (moins de code à défendre, aucun effet caché).

### 5.3 Le budget : R = 16 départs
Avec la mémoire commune, chaque départ apporte des architectures nouvelles. Passer de 8 à 16 départs double le budget (168 → 336 mesures,
soit ≈ 8 % des architectures d'un cas). **Les références reçoivent exactement le même budget**, donc la comparaison reste équitable.

### 5.4 Le GPU
L'entraînement utilise la carte graphique (RTX 4060 Laptop, PyTorch 2.15.0 + CUDA 13.2) ; il bascule seul sur le CPU sans carte NVIDIA.
Le gain de temps est limité : le réseau est petit, et le coût principal reste le calcul du SSL par le code du professeur (NumPy, CPU).

---

## 6. Résultat final (100 cas de test, lancé une seule fois)

Réglage final : agent DQN de base (options d'entraînement du module 3), inférence avec masque + sans revisite + cache commun, **R = 16 départs**,
validation sur 100 problèmes. 4 entraînements de 3000 épisodes sur GPU (graines 46, 146, 246, 346, ≈ 20 min chacun, en parallèle) :

| Graine | Meilleure validation (100 problèmes) |
|---|---|
| **46 (retenue)** | **−21,23 dB** (épisode 1500) |
| 146 | −21,03 dB |
| 246 | −20,87 dB |
| 346 | −20,75 dB |

La graine 46 est retenue sur la **validation** ; c'est aussi la graine par défaut du script, qui reproduit donc exactement ce modèle.

**Test sur les 100 cas (exécution réelle) :**

| Méthode | SSL moyen | SSL médian | Écart moyen à l'optimum | Écart médian | < 0,5 dB | Optimum exact | Mesures du SSL |
|---|---|---|---|---|---|---|---|
| Optimum exhaustif (plafond) | −21,54 dB | −18,51 dB | 0 | 0 | 100 % | 100 % | ≈ 4 320 |
| **DQN final** | **−20,72 dB** | **−18,28 dB** | **0,82 dB** | **0,00** | **78 %** | **67 %** | **328** |
| Aléatoire (même budget) | −17,37 dB | −16,35 dB | 4,18 dB | 2,44 | 15 % | 12 % | 328 |
| Glouton (même budget) | −17,46 dB | −16,73 dB | 4,09 dB | 1,97 | 30 % | 26 % | 328 |
| Aléatoire (B = 336) | −17,72 dB | −16,86 dB | 3,83 dB | 1,89 | 24 % | 16 % | 336 |
| Glouton (B = 336) | −17,71 dB | −16,85 dB | 3,83 dB | 1,57 | 37 % | 28 % | 336 |

- **Objectif atteint : SSL moyen −20,72 dB < −20 dB**, à 0,82 dB du plafond physique (−21,54 dB).
- L'agent trouve **l'optimum exact dans 67 cas sur 100** en mesurant ≈ 7,6 % des architectures (328 sur ≈ 4 320).
- Meilleur que le glouton dans 68 cas, égal dans 28, moins bon dans 4. 32 cas sous −20 dB (l'optimum lui-même : 37).
- G conservé (écart max à 20·log10(N_tot) : 0,0005 dB). 0,36 s par cas.
- Cas du cours (θ0 = 112,36°, N_tot = 28) : DQN `[7,10,10,1,0]` −17,05 dB, optimum `[7,6,6,6,3]` −17,12 dB, architecture du cours `[6,6,6,5,5]` −9,58 dB.

**Progression sur les cas de test :**

| Étape | SSL moyen | Optimum exact trouvé |
|---|---|---|
| Module 3 (R = 8, inférence simple) | −18,35 dB | 27 % |
| Module 5 (R = 8, masque + sans revisite + cache commun) | −19,87 dB | 57 % |
| **Final (R = 16, meilleure de 4 graines)** | **−20,72 dB** | **67 %** |

Contrôles : blocs communs identiques ; `verifier_env` 8/8, `verifier_cas_test` 5/5, `verifier_entrainement_DQN` 7/7 (score de validation
recalculé à l'identique : −21,2289 dB), `verifier_test_DQN` 6/6 (chaque architecture re-mesurée avec le code du professeur, écart 0).

---

## 7. Limites et suites possibles

- **Les optimums très profonds** (θ0 proche de 0° ou 180°, jusqu'à −51,6 dB) restent les cas les plus difficiles : ce sont des « aiguilles »
  dans l'espace des architectures, et ils pèsent lourd dans la moyenne.
- **Variance d'un entraînement à l'autre** : on y répond en gardant la meilleure de plusieurs graines sur la validation.
- **CLAUDE.md §5** indique encore « R = 8 départs » : à mettre à jour (R = 16, masque, sans revisite, cache commun) — l'outil de
  développement n'avait pas le droit de modifier ce fichier.
- Pistes : plus de graines ; un état enrichi (meilleur SSL vu) ; un budget plus grand si le professeur l'accepte.

---

## 8. Comment reproduire

```powershell
cd livrable
..\.venv\Scripts\python.exe cas_test_RL.py      # cas de test + optimum exhaustif + références (≈ 12 min)
..\.venv\Scripts\python.exe DQN_training.py     # entraînement (GPU si disponible)
..\.venv\Scripts\python.exe test_model_DQN.py   # évaluation, tableau, figures
```
Contrôles : `outils\verifier_env.py`, `verifier_blocs_communs.py`, `verifier_cas_test.py`, `verifier_entrainement_DQN.py`, `verifier_test_DQN.py`.
