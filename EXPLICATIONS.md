# EXPLICATIONS — DQN pour minimiser le SSL d'un réseau d'antennes circulaire

Ce document explique **chaque fichier** du projet et **chaque notion** utilisée, pour qu'un étudiant de 3e année
qui connaît Python mais découvre l'apprentissage par renforcement puisse tout défendre à l'oral.

---

## Introduction : l'apprentissage par renforcement en mots simples

### Le problème, vu comme un jeu
On a 5 anneaux d'antennes. On nous donne un angle de pointage `theta0` (où l'antenne doit « regarder »)
et un nombre total d'éléments `N_tot` (par exemple 28). Il faut répartir ces 28 éléments entre les 5 anneaux
(chaque anneau en contient de 0 à 10) pour que le **lobe secondaire le plus fort soit le plus bas possible** (SSL le plus négatif).

Le nombre de répartitions possibles est fini mais grand (plusieurs centaines ou milliers selon `N_tot`).
Au lieu de prédire directement la réponse (comme le FFNN du cours), on apprend à un « joueur » à **améliorer une
répartition pas à pas** : à chaque coup, il déplace **un** élément d'un anneau vers un autre, et regarde si le SSL baisse.
C'est exactement le cadre de l'**apprentissage par renforcement** (RL, *reinforcement learning*).

### Les mots du vocabulaire

| Notion | En mots simples | Dans notre problème d'antennes |
|---|---|---|
| **Agent** | Celui qui prend les décisions et qui apprend. | Le programme (un petit réseau de neurones) qui choisit quel élément déplacer. |
| **Environnement** | Le « monde » qui réagit aux décisions de l'agent. | Le réseau d'antennes + le code du professeur qui calcule le diagramme et le SSL. |
| **État** (*state*) | Ce que l'agent voit de la situation actuelle, sous forme de nombres. | La répartition actuelle (ex. `[6,6,6,5,5]`), `sin(theta0)`, `N_tot`, le SSL actuel, le nombre de coups restants. |
| **Action** | Un coup que l'agent peut jouer. | « Déplacer un élément de l'anneau 2 vers l'anneau 4 ». Il y a 5 × 4 = 20 actions possibles. |
| **Récompense** (*reward*) | Une note immédiate donnée après chaque action : positive si c'est bien, négative si c'est mal. | La baisse du SSL : si le SSL passe de −9,6 dB à −11,0 dB, la récompense vaut +1,4. |
| **Épisode** | Une partie complète, du début à la fin. | Un problème (theta0, N_tot) : on part d'une répartition au hasard et on joue 20 coups. |
| **Politique** (*policy*) | La « stratégie » de l'agent : quelle action choisir dans chaque état. | La règle « dans cette situation, déplace un élément de l'anneau 1 vers l'anneau 5 ». |
| **Valeur Q** (*Q-value*) | Q(s, a) = le total des récompenses qu'on peut espérer si on joue l'action a dans l'état s, puis qu'on joue bien ensuite. | Q(`[6,6,6,5,5]`, « 1→5 ») ≈ « de combien de dB je peux encore espérer faire baisser le SSL si je commence par ce déplacement ». |
| **DQN** (*Deep Q-Network*) | Un réseau de neurones qui **estime** toutes les valeurs Q d'un état d'un seul coup. L'agent joue l'action dont le Q estimé est le plus grand. | Réseau 9 → 128 → 128 → 20 : il reçoit les 9 nombres de l'état et sort 20 notes, une par déplacement possible. |

### La boucle de l'apprentissage par renforcement

```
                 ┌──────────────────────────────────────────────┐
                 │                    AGENT                     │
                 │   (réseau Q : 9 nombres → 20 valeurs Q)      │
                 │   choisit l'action dont le Q est le plus grand│
                 └──────────────┬───────────────────────────────┘
          état s_t              │ action a_t
   (répartition, sin θ0,        │ (« déplacer 1 élément
    N_tot, SSL, temps)          │   de l'anneau i vers j »)
          ▲                     ▼
          │      ┌──────────────────────────────────────────────┐
          │      │                ENVIRONNEMENT                 │
          │      │  applique le déplacement → nouvelle archi    │
          │      │  calcule le SSL avec le code du professeur   │
          │      └──────────────┬───────────────────────────────┘
          │                     │
          └─────────────────────┘
        nouvel état s_{t+1}  +  récompense r_t = SSL_avant − SSL_après
```

À chaque tour : l'agent regarde l'état, choisit une action, l'environnement applique l'action et renvoie
le nouvel état et la récompense. L'agent se sert de ces expériences pour corriger ses valeurs Q.
Après des milliers d'épisodes, il a appris quels déplacements font généralement baisser le SSL.

### Pourquoi c'est différent du FFNN du cours
- Le **FFNN** apprend par **supervision** : on lui donne des milliers de couples (performances → architecture) et il imite les bonnes réponses.
- Le **DQN** n'a jamais la « bonne réponse » : il **essaie**, reçoit une note (la baisse du SSL), et apprend par essais et erreurs.
  L'optimum exact (recherche exhaustive) ne sert **qu'à évaluer** l'agent à la fin, jamais à l'entraîner.

---

## Module 1 : l'environnement

Trois fichiers, tous dans `outils/` (outils de développement, non livrés) :
`env_antennes.py` (le contenu qui sera recopié dans les scripts livrés), `verifier_env.py` (les tests) et
`verifier_blocs_communs.py` (le contrôle des copies).

### Fichier `outils/env_antennes.py`

#### À quoi sert ce fichier
Il définit l'**environnement** du problème : le « monde » dans lequel l'agent DQN joue.
Il contient la physique du réseau, la fonction du professeur qui calcule G, SSL et HPBW, et la classe `EnvReseauAntennes`
(début d'épisode, coups, récompense). Ses quatre BLOCS COMMUNS seront recopiés à l'identique dans les scripts de `livrable/`.

#### Carte du code
| Lignes | Ce que fait cette partie |
|---|---|
| 1–13 | En-tête et imports (NumPy, et `find_peaks` de SciPy dont la fonction du professeur a besoin). |
| 16–35 | BLOC `parametres_physiques` : fréquence, λ, r0, Δr, 5 anneaux, 10 éléments max, et la grille de 1000 angles `theta`. |
| 30 | `theta0` est une variable globale lue par la fonction du professeur ; elle est fixée par `mesurer()`. |
| 38–116 | BLOC `calcul_AF_performance_metrics` : la fonction du professeur, copiée caractère par caractère (espaces compris). |
| 119–134 | BLOC `mesurer` : fixe `theta0` (en radians), appelle la fonction du professeur et renvoie (G, SSL, HPBW). |
| 137–156 | Début du BLOC `environnement` : la classe et la documentation des 20 actions, de l'état et de la récompense. |
| 158–180 | `__init__` : paramètres de l'épisode (T = 20, plages de θ0 et N_tot, pénalité −0,1, graine 46), table des 20 actions, table de toutes les architectures rangées par somme. |
| 182–189 | `_mesurer` : mesure avec **cache** ; seul un vrai calcul incrémente le compteur d'évaluations. |
| 191–198 | `_etat` : construit le vecteur d'état de 9 nombres. |
| 200–207 | `_info` : informations renvoyées à chaque coup (architecture, G, SSL, HPBW, meilleure architecture vue, nombre d'évaluations). |
| 210–234 | `reset` : choisit le problème (θ0, N_tot) et l'architecture de départ, vide le cache, mesure le départ, initialise « la meilleure vue ». |
| 236–243 | `action_valide` / `masque_actions_valides` : disent si un déplacement est possible. |
| 245–270 | `step` : applique le déplacement (ou la pénalité s'il est invalide), calcule la récompense, met à jour la meilleure architecture, avance le compteur de coups. |

#### Les notions
- **Environnement** : le programme qui reçoit une action et renvoie le nouvel état et une récompense.
  *Exemple : on lui dit « déplace un élément de l'anneau 1 vers l'anneau 5 », il calcule le nouveau diagramme et répond « le SSL est passé de −10,9 à −12,1 dB ».*
- **Épisode** : une partie complète. *Ici : un couple (θ0, N_tot), une architecture de départ au hasard, puis 20 coups.*
- **État** : les 9 nombres que l'agent reçoit. *Exemple pour `[6,6,6,5,5]`, θ0 = 112,36°, SSL = −9,58 dB, au début de l'épisode :*
  `[0.6, 0.6, 0.6, 0.5, 0.5, 0.925, 0.56, −0.319, 1.0]`.
- **Action** : un des 20 déplacements « un élément de l'anneau i vers l'anneau j ». L'ordre est fixe :
  action `a` ↔ anneau de départ `i = a // 4` ; l'arrivée est le `(a % 4)`-ième anneau différent de `i` (tableau complet dans la docstring de la classe).
- **Action invalide** : un déplacement physiquement impossible — prendre un élément dans un anneau **vide**, ou en ajouter à un anneau **déjà plein** (10 éléments).
  *Exemple : avec `[0,10,10,0,0]`, « 1→2 » est doublement invalide : l'anneau 1 est vide et l'anneau 2 est plein.*
- **Récompense** : la note immédiate d'un coup, `r = SSL_avant − SSL_après`. *Exemple : SSL de −10,9 → −12,1 dB donne r = +1,2 ; −6,95 → −5,40 dB donne r = −1,55.*
- **Cache** : une mémoire « architecture → (G, SSL, HPBW) » valable pendant l'épisode. Si l'agent revient sur une architecture déjà vue
  (par exemple 1→2 puis 2→1), on ne relance pas le calcul.
- **Nombre d'évaluations** : le nombre de **vrais** appels au code du professeur (le cache ne compte pas). C'est la « monnaie » qui servira
  à comparer équitablement le DQN, la recherche aléatoire et la recherche gloutonne (CLAUDE.md §6).

#### Les choix et pourquoi

**1. Pourquoi déplacer des éléments garde G constant.**
Dans la fonction du professeur, chaque élément ajoute `exp(j·phase)` avec
`phase = k·a·( sin θ·cos(φ − φn) − sin θ0·cos(φ0 − φn) )`. Dans la direction de pointage θ = θ0 (avec φ = φ0 = 0),
les deux termes sont égaux, donc **toutes les phases valent 0** et chaque élément ajoute exactement 1 : `|AF(θ0)| = N_tot`.
C'est le maximum possible (une somme de N_tot nombres de module 1 ne peut pas dépasser N_tot), donc
**G = 20·log10(N_tot)**, quelle que soit la répartition entre les anneaux. Un déplacement i → j retire un élément et en ajoute un :
N_tot ne change pas, donc G ne change pas (propriété P1). La contrainte « gain fixé » est respectée **par construction**,
sans pénalité ni contrainte à apprendre.
*Petite nuance mesurée :* la grille contient 1000 angles, donc θ0 ne tombe pas toujours exactement sur un point de la grille ;
G peut alors varier de quelques 10⁻⁴ dB d'une architecture à l'autre (écart max mesuré : 2,7·10⁻⁴ dB sur 1000 coups). C'est négligeable.

**2. Pourquoi la récompense est la baisse du SSL.**
On veut le SSL **le plus négatif possible**. `r = SSL_avant − SSL_après` est positif quand le SSL baisse : « bien jouer » = « gagner des points ».
Surtout, la somme des récompenses d'un épisode se simplifie (somme télescopique) :
`r_1 + r_2 + … + r_T = SSL_départ − SSL_final` (en ignorant les coups invalides). Maximiser le total des récompenses revient donc à
**finir avec le SSL le plus bas**, quel que soit le point de départ. La récompense est en dB, d'ordre de grandeur 1 : pas besoin de la remettre à l'échelle.

**3. Ce qu'est une action invalide et pourquoi on la pénalise.**
Le réseau a toujours 20 sorties, même quand certains déplacements sont impossibles. Si une action invalide valait 0,
l'agent pourrait « faire du surplace » sans rien risquer. La pénalité **−0,1** lui apprend que c'est un coup perdu.
Elle est volontairement **petite** devant les variations typiques du SSL (≈ 1 dB) : elle ne doit pas écraser le vrai objectif.
L'état ne change pas et aucun SSL n'est calculé (coût nul). La méthode `masque_actions_valides()` existe déjà si l'on veut plus tard
interdire ces actions au lieu de les pénaliser.

**4. Pourquoi `sin(theta0)` est dans l'état, et pas theta0.**
Dans la formule de la phase, θ0 n'apparaît **que** dans `sin θ0` (propriété P2). Or `sin(θ0) = sin(180° − θ0)` :
les problèmes θ0 = 30° et θ0 = 150° donnent **exactement le même diagramme**, donc le même SSL et la même meilleure architecture.
En donnant `sin(θ0)` au réseau, on lui fournit directement la seule information utile, déjà comprise entre 0 et 1,
au lieu de lui faire découvrir cette symétrie.

**5. Les autres choix.**
- **Normalisation de l'état** : N/10, N_tot/50, SSL/30 et la fraction de coups restants sont tous d'ordre 1 (mesuré : SSL/30 entre −0,61 et −0,03).
  Un réseau de neurones apprend mal si une entrée vaut 40 et une autre 0,5.
- **Fraction de coups restants** : sans elle, l'agent ne sait pas s'il lui reste 19 coups ou un seul ; or la valeur d'une situation en dépend.
- **SSL actuel dans l'état** : il dit à l'agent « où il en est ».
- **Départ aléatoire uniforme** : `__init__` range une fois les 11⁵ = 161 051 architectures par somme ; `reset` en tire une au hasard parmi
  celles de somme N_tot. Chaque architecture valide a la même chance d'être un point de départ.
- **Meilleure architecture vue** : le SSL peut remonter pendant l'épisode ; on garde donc la meilleure rencontrée, c'est le résultat de l'épisode.
- **`mesurer()` à part** : la fonction du professeur lit `theta0` comme variable globale. Plutôt que de la modifier (interdit),
  `mesurer()` fixe cette globale juste avant l'appel.
- **`reset(..., archi_depart=...)`** : paramètre optionnel pour imposer l'architecture de départ (utile pour les tests et, plus tard, pour les cas de test).
- **Graine 46** pour un générateur NumPy propre à l'environnement : les épisodes sont reproductibles.
- **Coût mesuré** : une évaluation du SSL prend ≈ **0,8 ms** (0,9 ms avec la logique de l'environnement). Un épisode de 20 coups coûte donc ≈ 15–20 ms.

#### Questions probables du professeur
1. **Pourquoi G ne change pas quand l'agent joue ?** — Dans la direction θ0 toutes les phases s'annulent, donc |AF| max = N_tot, et un déplacement ne change pas N_tot.
2. **Avez-vous modifié ma fonction ?** — Non. Elle est copiée caractère par caractère et un script le vérifie ; on fixe seulement la globale `theta0` avant l'appel.
3. **Pourquoi `SSL_avant − SSL_après` et pas `−SSL_après` ?** — La somme des récompenses vaut alors SSL_départ − SSL_final : chaque coup reçoit le mérite de sa propre amélioration, et le total ne dépend pas du niveau de départ.
4. **Pourquoi −0,1 pour une action invalide ?** — Pour que l'agent n'ait pas intérêt à gaspiller des coups, sans que cette pénalité pèse plus que le vrai objectif (≈ 1 dB par bon coup).
5. **Pourquoi sin(θ0) et pas θ0 ?** — θ0 n'entre dans le diagramme que par sin(θ0) ; θ0 et 180° − θ0 sont le même problème.
6. **Pourquoi 20 actions ?** — 5 anneaux de départ × 4 anneaux d'arrivée possibles : ce sont tous les déplacements d'un élément.
7. **À quoi sert le cache ?** — À ne pas recalculer une architecture déjà vue dans l'épisode, et à compter honnêtement les vraies évaluations pour comparer les méthodes à budget égal.
8. **Combien coûte un calcul de SSL ?** — Environ 0,8 ms ; c'est ce qui domine le temps d'entraînement.
9. **Pourquoi l'état contient la fraction de coups restants ?** — La valeur d'une situation dépend du temps qu'il reste pour l'améliorer.
10. **Comment l'architecture de départ est-elle choisie ?** — Uniformément parmi toutes les architectures de somme N_tot avec 0 à 10 éléments par anneau.

### Fichier `outils/verifier_env.py`

#### À quoi sert ce fichier
Il teste l'environnement avant de s'en servir pour entraîner l'agent : si l'environnement est faux, l'agent apprendra n'importe quoi.
Il affiche PASS/FAIL pour six vérifications (a à f) et se termine avec le code 1 en cas d'échec. Durée : ≈ 2 s.

#### Carte du code
| Lignes | Ce que fait cette partie |
|---|---|
| 1–33 | Imports, affichage UTF-8, fonction `bilan` qui affiche PASS/FAIL. |
| 34–40 | a. Cas du cours `[6,6,6,5,5]`, θ0 = 112,36° : G, SSL, HPBW comparés au cours à 0,01 près. |
| 41–60 | b. 1000 coups au hasard : somme conservée, anneaux dans 0..10, G constant dans chaque épisode. |
| 61–79 | c. Depuis `[0,10,10,0,0]`, toutes les actions invalides : état inchangé et récompense −0,1. |
| 80–96 | d. 20 coups valides : la récompense est comparée à un recalcul du SSL **sans cache**. |
| 97–116 | e. 420 états : 9 valeurs, toutes finies, chacune dans sa plage attendue. |
| 117–145 | f. Agent aléatoire sur 5 épisodes (SSL de départ → meilleur vu) et temps moyen par évaluation. |
| 146–150 | Bilan et code de sortie. |

#### Les notions
- **Test de non-régression** : un script relancé après chaque modification pour vérifier qu'on n'a rien cassé.
- **Agent aléatoire** : un agent qui joue des actions au hasard. *Il sert de point de comparaison minimal : sur 5 épisodes,
  il fait passer le SSL de −10,9 à −18,2 dB dans le meilleur cas, et seulement de −15,3 à −15,5 dB dans le pire.*

#### Les choix et pourquoi
- Le test d recalcule le SSL **sans cache** : on vérifie à la fois la formule de la récompense et la cohérence du cache.
- Le test c part d'une architecture choisie exprès (`[0,10,10,0,0]`), qui a 14 actions invalides, pour toutes les essayer.
- Tolérance sur G de 0,01 dB : l'écart réel mesuré est 2,7·10⁻⁴ dB (effet de la grille de 1000 angles, voir plus haut).

#### Questions probables du professeur
1. **Comment savez-vous que l'environnement est correct ?** — Il retrouve le cas du cours (28,94 / −9,58 / 76,76) et respecte toutes les règles du §4 sur 1000 coups.
2. **Pourquoi tester avec un agent aléatoire ?** — Pour vérifier qu'un épisode complet tourne, mesurer le temps, et avoir une première idée de l'amélioration « gratuite ».
3. **Pourquoi recalculer le SSL dans le test d ?** — Pour ne pas tester le cache avec lui-même : le recalcul indépendant doit donner exactement la même récompense.
4. **Pourquoi G n'est-il pas exactement constant (2,7·10⁻⁴ dB) ?** — θ0 ne tombe pas toujours sur un des 1000 angles de la grille ; le maximum échantillonné est alors un peu sous N_tot, et cet écart dépend légèrement de la largeur du lobe.
5. **Les plages de l'état sont-elles vérifiées sur des cas réels ?** — Oui, sur 420 états d'épisodes aléatoires ; par exemple SSL/30 est resté entre −0,61 et −0,03.

### Fichier `outils/verifier_blocs_communs.py`

#### À quoi sert ce fichier
Le code partagé (physique, fonction du professeur, environnement…) est **recopié** dans chaque script livré, car le professeur veut des scripts
indépendants. Ce script vérifie que toutes les copies d'un même bloc sont **identiques**, et que la fonction du professeur n'a pas été altérée.

#### Carte du code
| Lignes | Ce que fait cette partie |
|---|---|
| 1–27 | Imports, dossiers parcourus (`livrable/`, `outils/`), expressions régulières qui reconnaissent le début et la fin d'un bloc. |
| 29–58 | `extraire_blocs` : lit un fichier et découpe ses blocs (signale un bloc non fermé ou en double). |
| 60–79 | Parcourt tous les `.py` et regroupe les copies de chaque bloc. |
| 81–93 | Compare les copies ; en cas de différence, affiche les lignes qui diffèrent. |
| 95–105 | Vérifie que `calcul_AF_performance_metrics` est identique, espaces compris, à celle de `prof/test_model_FFNN.py`. |
| 107–108 | Bilan et code de sortie. |

#### Les notions
- **Bloc commun** : un morceau de code recopié dans plusieurs scripts, encadré par `# ===== BLOC COMMUN : <nom> … =====` et `# ===== FIN BLOC COMMUN =====`.

#### Les choix et pourquoi
- Copier plutôt qu'importer : chaque script livré doit se lancer seul avec `python <script>.py` (règle du professeur).
- Le contrôle a été testé dans les deux sens : il passe sur des copies identiques, et il échoue (diff affiché) quand on change une seule valeur dans une copie.
- Il a détecté un vrai problème pendant le module : l'éditeur avait supprimé les espaces en fin de ligne dans la fonction du professeur ; elle est maintenant recopiée à l'octet près.

#### Questions probables du professeur
1. **Pourquoi ne pas faire un module importé ?** — Vous avez demandé des scripts indépendants ; la copie + ce contrôle donnent l'indépendance sans risque de versions qui divergent.
2. **Comment être sûr que ma fonction n'a pas changé ?** — Ce script compare son texte exact à celui de `prof/test_model_FFNN.py` à chaque exécution.
3. **Que se passe-t-il si quelqu'un modifie une seule copie ?** — Le script échoue et affiche la ligne qui diffère.
4. **Pourquoi comparer aussi les espaces ?** — « Copié mot pour mot » doit être vérifiable sans discussion : la comparaison est exacte.
5. **Quels fichiers sont contrôlés ?** — Tous les `.py` de `livrable/` et `outils/` (sauf ce script lui-même).

---

## Module 2 : cas de test, optimum exhaustif et références

Deux fichiers : `livrable/cas_test_RL.py` (script livré, le premier à lancer) et `outils/verifier_cas_test.py` (contrôles).

### Fichier `livrable/cas_test_RL.py`

#### À quoi sert ce fichier
Il fabrique les **100 problèmes de test** (θ0, N_tot) sur lesquels l'agent DQN sera jugé, et calcule pour chacun la **vraie meilleure réponse**
en essayant toutes les architectures possibles avec le code du professeur. Il calcule aussi deux méthodes simples de comparaison
(recherche aléatoire, recherche gloutonne) avec le **même budget** que le DQN. Durée mesurée : ≈ 5,8 min (100 cas).

#### Carte du code
| Lignes | Ce que fait cette partie |
|---|---|
| 1–13 | Imports et bandeau « NOUVELLE EXÉCUTION » (même style que les scripts du professeur). |
| 15–24 | Description du script et des 5 matrices qu'il enregistre. |
| 26–39 | **Bloc des paramètres** : M = 100 cas, graine 46, plages de θ0 et N_tot, budget B = R × (T+1) = 8 × 21 = 168, seuil 0,5 dB. |
| 41–42 | Graines fixées pour `random` et NumPy (résultats reproductibles). |
| 45–64 | BLOC COMMUN `parametres_physiques` (identique au module 1). |
| 67–145 | BLOC COMMUN `calcul_AF_performance_metrics` : la fonction du professeur, mot pour mot. |
| 148–163 | BLOC COMMUN `mesurer` : fixe θ0 puis appelle la fonction du professeur → (G, SSL, HPBW). |
| 166–174 | Table des 11⁵ = 161 051 architectures (ordre d'énumération fixe) et `architectures_de_somme(N_tot)`. |
| 177–204 | `EvaluateurBudget` : mesure avec cache, compte les évaluations **distinctes**, refuse d'en faire plus que le budget, retient la meilleure. |
| 207–215 | `recherche_exhaustive` : mesure toutes les architectures de somme N_tot, garde la première de SSL minimal. |
| 218–225 | `recherche_aleatoire` : tire des architectures au hasard jusqu'à 168 mesures distinctes. |
| 228–238 | `voisins` : les architectures atteignables en déplaçant un élément (les mêmes 20 coups que l'agent). |
| 241–267 | `recherche_gloutonne` : va toujours au meilleur voisin ; redémarre ailleurs quand elle est bloquée dans un optimum local. |
| 270–284 | Tirage des M cas (θ0 arrondi à 0,01°, N_tot entier) et création des matrices de résultats. |
| 286–313 | Boucle principale : pour chaque cas, optimum exhaustif + 2 références, stockage, affichage de la progression et du temps. |
| 316–327 | Enregistrement des 5 matrices en `.npy` **et** `.mat` dans le dossier du script. |
| 330–350 | Résumé en français : SSL optimal moyen, écarts des références, % de cas à moins de 0,5 dB, temps. |

#### Les notions
- **Cas de test** : un problème (θ0, N_tot) fixé une fois pour toutes, jamais utilisé pendant l'entraînement. *Exemple : θ0 = 141,09°, N_tot = 26.*
- **Recherche exhaustive** : essayer **toutes** les réponses possibles et garder la meilleure. *Pour N_tot = 26 il y a 8 725 architectures ; on mesure les 8 725 SSL.*
  Le résultat est la **vérité terrain** : personne ne peut faire mieux.
- **Évaluation** : un appel au code du professeur sur une architecture. C'est l'opération coûteuse (≈ 0,1 + 0,026·N_tot ms).
- **Budget d'évaluations** : le nombre maximal d'architectures **différentes** qu'une méthode a le droit de mesurer. Ici B = 168.
- **Recherche aléatoire** : tirer des architectures au hasard (avec la bonne somme) et garder la meilleure. C'est la référence « sans intelligence ».
- **Voisin** : une architecture obtenue en déplaçant un seul élément. *Les voisins de `[6,6,6,5,5]` sont `[5,7,6,5,5]`, `[5,6,7,5,5]`, …, `[6,6,6,6,4]` (20 au maximum).*
- **Recherche locale gloutonne** : à chaque pas, mesurer tous les voisins et aller au meilleur. « Gloutonne » = elle prend toujours le meilleur gain immédiat, sans réfléchir à la suite.
- **Optimum local** : une architecture dont **aucun voisin** n'a un SSL plus bas, mais qui n'est pas la meilleure de toutes.
  *Image : un randonneur dans le brouillard qui descend toujours la pente la plus raide s'arrête au fond de la première cuvette, pas forcément dans la vallée la plus profonde.*
  Quand le glouton y tombe, il **redémarre** d'une nouvelle architecture aléatoire.
- **Difficulté d'un cas** : le **% d'architectures à moins de 0,5 dB de l'optimum**. *Si 5 % des architectures sont « presque optimales », un tirage au hasard en trouve une facilement ; si c'est 0,01 %, il faut être malin.*

#### Les choix et pourquoi

**1. Pourquoi la recherche exhaustive est possible ici, et impossible avec plus d'anneaux.**
Avec 5 anneaux de 0 à 10 éléments, il y a 11⁵ = 161 051 architectures en tout, et **au plus 8 801** pour un N_tot donné (N_tot = 25).
À ≈ 0,8 ms par mesure, un cas prend quelques secondes : on peut tout essayer. Mais le nombre explose avec le nombre d'anneaux.
Avec **10 anneaux**, il y a 11¹⁰ ≈ 2,6·10¹⁰ architectures, dont **1 018 872 811** (≈ 10⁹) pour N_tot = 50 seul :
à ≈ 1,4 ms par mesure, il faudrait ≈ **16,5 jours pour un seul cas**. C'est là qu'une méthode qui apprend à chercher devient utile.
Ici, on profite de la petite taille du problème pour avoir la **vraie réponse** et noter le DQN honnêtement.

**2. Le budget d'évaluations, et pourquoi des budgets égaux rendent la comparaison juste.**
N'importe quelle méthode finit par trouver l'optimum si on lui laisse tout mesurer. La vraie question est :
« **avec le même nombre de mesures**, qui trouve le meilleur SSL ? ». À l'inférence, le DQN fait R = 8 départs ; chaque départ mesure
l'architecture de départ puis au plus 20 nouvelles architectures, soit au plus **8 × 21 = 168** mesures. On donne exactement ce budget
aux deux références. Seules les mesures **distinctes** comptent (une architecture déjà mesurée est en mémoire), comme pour l'environnement du DQN.

**3. Recherche aléatoire.** Elle tire des architectures uniformément parmi celles de somme N_tot, jusqu'à 168 architectures distinctes.
Elle ne sait rien du problème : si le DQN ne fait pas mieux, il n'a rien appris d'utile.

**4. Recherche gloutonne et optimum local.** Elle utilise **les mêmes coups que l'agent** (déplacer un élément) mais sans apprentissage :
elle mesure tous les voisins (jusqu'à 20 mesures par pas), ce qui coûte cher, puis va au meilleur. Quand plus aucun voisin n'améliore,
elle est dans un optimum local et redémarre ailleurs. Le DQN, lui, devrait choisir **un** coup par pas (1 mesure) en **devinant** le bon coup.
C'est la référence la plus proche du DQN : si le DQN la bat, c'est que deviner le bon coup coûte moins cher que tout essayer.

**5. Pourquoi mesurer le % d'architectures presque optimales.** Pour savoir si un cas est **facile** ou **difficile**.
Si 2 % des architectures sont à moins de 0,5 dB de l'optimum, 168 tirages au hasard en trouvent presque toujours une
(probabilité 1 − 0,98¹⁶⁸ ≈ 97 %). Si c'est 0,05 %, la chance tombe à ≈ 8 %. Ce chiffre permet d'interpréter les résultats :
un bon score sur des cas faciles ne prouve pas grand-chose. Mesuré : 0,08 % en moyenne (médiane 0,047 %) : dans la moitié des cas, **seul l'optimum lui-même** est à moins de 0,5 dB en moyenne.

**6. Autres choix.**
- **Égalité → première dans l'ordre d'énumération** (`np.argmin` renvoie le premier minimum) : le résultat est unique et reproductible.
- **θ0 arrondi à 0,01°** : les cas sont faciles à recopier et à relancer à la main (par exemple dans le script du cours).
- **N_tot de 8 à 42** : au moins 495 architectures par cas, donc toujours plus que le budget de 168 (sinon la recherche aléatoire serait exhaustive).
- **Pas de PyTorch dans ce script** : il ne contient aucun réseau de neurones ; les graines `random` et NumPy suffisent.
- **G et HPBW ne sont pas enregistrés** : G = 20·log10(N_tot) est connu d'avance (module 1), et le format 3 × M est imposé par CLAUDE.md §7.

#### Résultats (exécution réelle, M = 100)
| Mesure | Valeur |
|---|---|
| SSL optimal moyen (recherche exhaustive) | **−21,54 dB** (médiane −18,51 dB ; de −51,62 à −10,02 dB) |
| SSL moyen de **toutes** les architectures | −8,59 dB (l'optimum est en moyenne 12,95 dB plus bas) |
| Architectures testées par cas | 4 320 en moyenne (495 à 8 725) |
| % d'architectures à moins de 0,5 dB de l'optimum | **0,08 %** en moyenne (médiane 0,047 %, max 0,61 %) |

| Méthode (budget 168 évaluations) | SSL moyen | Écart moyen à l'optimum | Écart médian | Cas à moins de 0,5 dB | Optimum exact trouvé |
|---|---|---|---|---|---|
| Recherche aléatoire | −16,68 dB | 4,86 dB | 3,01 dB | 12 % | 8 % |
| Recherche gloutonne | −16,97 dB | 4,58 dB | 2,87 dB | 24 % | 18 % |

- Le glouton fait mieux que l'aléatoire dans 53 cas, aussi bien dans 4, moins bien dans 43 : l'avantage est réel mais faible. Il rencontre en moyenne 4,5 optimums locaux par cas.
- **Les cas sont difficiles** : dans la moitié des cas, la seule architecture à moins de 0,5 dB de l'optimum est l'optimum lui-même.
  Sur les 25 cas « faciles » (≥ 0,1 % d'architectures proches), l'aléatoire réussit 28 % et le glouton 52 % ; sur les 75 autres, 7 % et 15 %.
- **Cas extrêmes** : les SSL optimaux les plus bas (−51,6 ; −51,5 ; −43,7 ; −42,9 ; −38,3 dB) correspondent tous à θ0 proche de 0° ou de 180° (sin θ0 petit).
  Ils tirent la moyenne vers le bas : la **médiane** sera aussi donnée au module 4.
- **Observation physique** : dans la coupe φ = 0, le facteur de réseau ne dépend que de u = sin θ − sin θ0. Changer θ0 fait seulement glisser
  la « fenêtre visible » sur la même courbe AF(u). Le plus fort lobe secondaire est souvent dans les deux fenêtres, donc le SSL varie très peu avec θ0
  sur une large plage. *Exemple : `[6,6,6,5,5]` donne −9,58 dB à θ0 = 56°, 90° et 112°, mais −11,11 dB à 20°.* Les cas 2 et 5 (θ0 = 114,27° et 56,35°, N_tot = 31)
  ont ainsi le même optimum `[4,6,8,10,3]` à 10⁻⁴ dB près.
- Durée réelle : **5,8 min** (3,2 s par cas pour l'exhaustif, 0,26 s pour les deux références).

#### Questions probables du professeur
1. **« Pourquoi utiliser le RL si vous pouvez tout tester ? »** — Ici, tout tester est possible *parce que* le problème est petit (≤ 8 801 architectures).
   On s'en sert pour avoir la vraie réponse et juger l'agent. Mais le coût de la recherche exhaustive grandit de façon explosive :
   10 anneaux → ≈ 10⁹ architectures et ≈ 16 jours **par cas**. L'agent, lui, une fois entraîné, répond en 168 mesures au plus, quel que soit le cas.
   Le petit problème est un banc d'essai où l'on peut vérifier que la méthode marche avant de l'utiliser là où on ne peut plus tout tester.
2. **Pourquoi 168 évaluations ?** — C'est le maximum que le DQN utilisera : 8 départs × (1 mesure de départ + 20 coups).
3. **Pourquoi compter seulement les évaluations distinctes ?** — Remesurer une architecture connue ne coûte rien (on garde le résultat) ; c'est la même règle pour toutes les méthodes.
4. **Qu'est-ce qu'un optimum local ?** — Une architecture qu'aucun déplacement d'un seul élément n'améliore, alors qu'une meilleure existe ailleurs.
5. **Pourquoi le glouton redémarre-t-il ?** — Sinon, une fois bloqué dans un optimum local, il gaspillerait le reste de son budget.
6. **Comment savez-vous que l'optimum est vraiment optimal ?** — Toutes les architectures sont mesurées ; leur nombre est vérifié contre la formule théorique, et l'architecture optimale re-mesurée redonne son SSL.
7. **Pourquoi mesurer la difficulté des cas ?** — Pour savoir si un bon résultat vient de la méthode ou de la facilité du cas.
8. **Pourquoi le cas du cours n'est-il pas l'optimum ?** — `[6,6,6,5,5]` donne −9,58 dB ; la recherche exhaustive trouve `[7,6,6,6,3]` à **−17,12 dB** (même G = 28,94 dB, HPBW 78,92°) ; `[6,6,6,5,5]` n'est que 2 503e sur 8 135 pour le même θ0 et le même N_tot.
9. **Les cas de test servent-ils à l'entraînement ?** — Non. L'entraînement tire ses propres problèmes au hasard ; les cas de test ne servent qu'à l'évaluation.

### Fichier `outils/verifier_cas_test.py`

#### À quoi sert ce fichier
Il relit les fichiers produits par `cas_test_RL.py` et vérifie qu'ils sont justes : bon nombre d'architectures, optimum re-mesurable,
références jamais meilleures que l'optimum, cas du cours cohérent, fichiers `.npy` et `.mat` identiques. Durée : ≈ 8 s.

#### Carte du code
| Lignes | Ce que fait cette partie |
|---|---|
| 1–34 | Imports (dont `mesurer` de `env_antennes.py`), affichage UTF-8, fonction `bilan`. |
| 36–40 | `nb_architectures_theorie` : formule d'inclusion-exclusion du nombre d'architectures de somme N_tot. |
| 42–49 | Chargement des 5 matrices `.npy` depuis `livrable/`. |
| 51–65 | a. Formule = énumération = valeurs attendues (8 801 ; 495 ; 495), et nombre enregistré = formule pour les 100 cas. |
| 67–74 | b. Re-mesure de chaque architecture optimale ; vérifie aussi sa somme. |
| 76–91 | c. Aucune référence n'est meilleure que l'optimum ; leurs architectures redonnent leur SSL. |
| 93–105 | d. Recherche exhaustive du cas du cours (θ0 = 112,36°, N_tot = 28) ; rang de `[6,6,6,5,5]`. |
| 107–117 | e. Formes et contenu des fichiers `.npy` et `.mat`. |
| 119–123 | Bilan et code de sortie. |

#### Les notions
- **Formule d'inclusion-exclusion** : compte les façons d'écrire N_tot = N1 + … + N5 avec 0 ≤ Ni ≤ 10.
  On compte d'abord sans la limite 10 (C(N_tot+4, 4)), puis on retire les cas où un anneau dépasse 10, on rajoute ceux où deux dépassent, etc.
  *Exemple : N_tot = 8 → aucun anneau ne peut dépasser 10, donc C(12, 4) = 495.*
- **Vérification croisée** : on recalcule un résultat par un autre chemin (formule au lieu d'énumération, nouvelle mesure au lieu de la valeur enregistrée).

#### Les choix et pourquoi
- Les nombres d'architectures sont vérifiés **deux fois** : par la formule et par l'énumération.
- Le test c vérifie aussi que les architectures des références redonnent leur SSL : une erreur d'indice dans le stockage serait détectée.
- Le test d refait une recherche exhaustive indépendante du script livré, avec le module `env_antennes.py`.

#### Questions probables du professeur
1. **Pourquoi 495 pour N_tot = 8 et pour N_tot = 42 ?** — Symétrie : remplacer chaque Ni par 10 − Ni transforme une architecture de somme 8 en une de somme 42.
2. **Pourquoi 8 801 pour N_tot = 25 ?** — C'est le maximum, au milieu (25 = la moitié de 50), comme le sommet d'une courbe en cloche.
3. **Comment vérifier que l'optimum enregistré est correct ?** — On re-mesure l'architecture enregistrée avec le code du professeur : on retrouve le même SSL à 10⁻⁹ près.
4. **Une référence peut-elle battre l'optimum ?** — Non, c'est impossible ; le test c le vérifie sur les 100 cas, et un échec révélerait un bug.
5. **Pourquoi comparer .npy et .mat ?** — Le professeur demande les deux formats ; on vérifie qu'ils contiennent exactement la même chose.

---

## Module 3 : l'entraînement du DQN

Deux fichiers : `livrable/DQN_training.py` (script livré, le deuxième à lancer) et `outils/verifier_entrainement_DQN.py` (contrôles).

### Fichier `livrable/DQN_training.py`

#### À quoi sert ce fichier
Il **entraîne** l'agent : pendant 3000 épisodes, l'agent joue sur des problèmes (θ0, N_tot) tirés au hasard, mémorise ce qui s'est passé
et corrige son réseau Q pour mieux prédire « combien de dB je vais gagner si je joue ce déplacement ».
Tous les 250 épisodes, il est noté sur 20 problèmes de **validation**, et le meilleur réseau est enregistré dans `dqn_model.pth`. Durée mesurée : 4,8 min lors de la première exécution, 11,8 min lors de la seconde (ordinateur occupé par d'autres programmes) ; les résultats sont identiques.

#### Carte du code
| Lignes | Ce que fait cette partie |
|---|---|
| 1–28 | Imports, bandeau « NOUVELLE EXÉCUTION », liste des fichiers produits. |
| 30–67 | **Bloc des hyperparamètres**, tous commentés (problème, réseau, apprentissage, validation, options du module 5). |
| 69–73 | Graines 46 (random, NumPy, PyTorch) ; un seul thread CPU ; dossier du script. |
| 76–194 | BLOCS COMMUNS `parametres_physiques`, `calcul_AF_performance_metrics` (code du professeur, mot pour mot) et `mesurer`. |
| 197–331 | BLOC COMMUN `environnement` : la classe `EnvReseauAntennes` du module 1. |
| 334–368 | BLOC COMMUN `reseau_Q` : la classe `ReseauQ` (9 → 128 → 128 → 20), le masque des actions valides calculé depuis l'état, et `action_gloutonne` (argmax de Q). |
| 371–389 | BLOC COMMUN `evaluation_agent` : `evaluer_politique` joue une politique depuis R départs et garde la meilleure architecture vue (servira aussi au test). |
| 392–420 | `MemoireRejeu` : la mémoire de rejeu (tableaux circulaires, tirage d'un batch au hasard). |
| 423–427 | `valeur_epsilon` : le calendrier d'exploration. |
| 429–431 | `cible_bellman` : r + γ·(1 − fini)·max Q(s′, a′). |
| 433–446 | `q_suivant_max` : max_a′ Q_cible(s′, a′), ou la variante Double DQN si l'option est activée. |
| 448–458 | `etape_apprentissage` : un pas de gradient (batch, perte de Huber, coupure du gradient, Adam). |
| 460–464 | `action_aleatoire` : l'action d'exploration. |
| 467–485 | Les 20 problèmes de validation fixes (graine 47) avec leurs 8 départs, et `score_validation`. |
| 487–517 | Création de l'environnement, du réseau Q, du réseau cible, d'Adam et de la mémoire ; fonction `valider` (score + sauvegarde du meilleur modèle). |
| 519–556 | **Boucle d'entraînement** : ε-greedy → coup → mémoire → apprentissage → synchronisation de la cible ; suivi tous les 50 épisodes, validation tous les 250. |
| 559–582 | Enregistrement de `dqn_courbes`, `dqn_validation` (.npy et .mat) et de `dqn_config.json`. |
| 585–630 | Figure `dqn_courbes_entrainement.png` (savefig). |
| 633–644 | Résumé en français, puis `plt.show()`. |

#### Les notions
- **Réseau Q** : un réseau de neurones qui reçoit l'état (9 nombres) et renvoie **20 nombres**, un par déplacement possible.
  *Exemple : pour `[6,6,6,5,5]` à θ0 = 112,36°, la sortie n° 3 (« 1→5 ») vaut peut-être 2,1 et la sortie n° 16 (« 5→1 ») −0,4 : l'agent jouera plutôt 1→5.*
- **Valeur Q** : Q(s, a) = la somme (actualisée) des récompenses qu'on peut espérer en jouant a dans l'état s, puis en jouant bien.
  Comme une récompense = une baisse du SSL, *Q(s, a) ≈ « de combien de dB le SSL va encore baisser si je commence par ce déplacement »*.
- **Cible de Bellman** : on ne connaît pas la vraie valeur Q, mais on sait qu'elle doit vérifier
  `Q(s, a) = r + γ · max_a′ Q(s′, a′)` : « ce que je gagne maintenant + ce que je pourrai gagner ensuite ».
  *Exemple : le coup 2→4 fait passer le SSL de −12,0 à −13,5 dB (r = +1,5) et, depuis la nouvelle architecture, le réseau cible estime qu'on peut
  encore gagner 2 dB : cible = 1,5 + 0,9 × 2 = 3,3.* On pousse Q(s, 2→4) vers 3,3. **Au dernier coup (fini = 1), il n'y a pas de futur : cible = r.**
- **γ (gamma) = 0,9** : le poids d'une récompense future. Une récompense obtenue k coups plus tard compte 0,9ᵏ :
  0,9 après 1 coup, 0,59 après 5, 0,35 après 10, **0,12 après 20**. L'horizon effectif est d'environ 1/(1 − γ) = **10 coups** :
  l'agent cherche une amélioration sur une dizaine de coups, pas seulement au coup suivant (γ = 0), sans compter autant un gain lointain et incertain.
- **ε-greedy** : avec la probabilité ε on joue **au hasard** (exploration), sinon on joue l'action de plus grand Q (exploitation).
  ε passe de 1,0 à 0,05 sur les 70 % premiers pas (42 000 pas = épisode 2100), puis reste à 0,05.
  *Au début, l'agent ne sait rien : il essaie des déplacements au hasard. À la fin, il joue presque toujours le déplacement qu'il croit le meilleur.*
- **Mémoire de rejeu** (*replay buffer*) : on garde les 50 000 dernières transitions (s, a, r, s′, fini) ≈ les 2500 derniers épisodes, et chaque pas d'apprentissage
  utilise **64 transitions tirées au hasard** dans cette mémoire. *Sans elle, le réseau n'apprendrait que sur les 20 coups du problème en cours
  (par exemple θ0 = 30°, N_tot = 12) et oublierait les autres ; avec elle, un même batch mélange des dizaines de problèmes différents.*
- **Réseau cible** : une copie du réseau Q, **figée** pendant 500 pas (25 épisodes), qui sert uniquement à calculer max Q(s′, a′) dans la cible.
  Sans elle, la cible bougerait à chaque pas en même temps que le réseau qui la poursuit (« un chien qui court après sa queue »).
- **Perte de Huber** : l'erreur entre Q(s, a) et la cible est pénalisée comme un carré quand elle est petite (< 1) et comme une valeur absolue
  quand elle est grande. *Certains coups changent le SSL de 10 dB ou plus (par exemple vers −51 dB près de θ0 = 0°) : avec un carré, une seule
  erreur de 10 donnerait un gradient 10 fois plus fort que les autres et déstabiliserait le réseau.*
- **Échauffement** (*warm-up*) : aucun apprentissage avant 1000 transitions (50 épisodes), pour que les premiers batchs ne soient pas tirés
  dans une mémoire minuscule (toujours les mêmes transitions).
- **Coupure du gradient** (*gradient clipping*) : si la norme du gradient dépasse 10, on la ramène à 10. Ceinture de sécurité contre une mise à jour géante.
- **Adam, lr = 10⁻³** : l'algorithme de descente de gradient (le même que pour le FFNN du cours) et la taille de ses pas.
- **Validation** : 20 problèmes **fixes** (graine 47), chacun avec 8 départs fixes, joués avec ε = 0. Comme les problèmes et les départs ne changent jamais,
  deux scores de validation sont directement comparables.
- **Test** : les 100 cas de `cas_test_RL.py`. Ils ne servent **qu'au module 4**, une seule fois, pour la note finale.

#### Les choix et pourquoi
- **On s'entraîne sur des problèmes tirés au hasard, pas sur les cas de test.** Le but est un agent qui sait améliorer **n'importe quel** problème.
  S'il s'entraînait sur les 100 cas de test, il pourrait apprendre leurs réponses par cœur, et sa note sur ces cas ne dirait rien de sa capacité à
  traiter un nouveau problème (c'est le sur-apprentissage, comme un étudiant qui apprend par cœur le corrigé de l'examen).
- **Validation ≠ test.** On choisit le meilleur réseau (parmi les 13 validations) sur la validation. Si on le choisissait sur le test,
  on choisirait le réseau qui a eu de la chance sur ces 100 cas, et la note de test serait trop optimiste. La graine 47 ≠ 46 et le contrôle f garantissent
  qu'aucun problème de validation n'est un cas de test.
- **Validation aussi avant l'entraînement (épisode 0)** : c'est le score d'un réseau aux poids aléatoires ; il montre ce que l'entraînement apporte.
- **fini = 1 au 20ᵉ coup** : c'est cohérent parce que l'état contient la fraction de coups restants ; l'agent « sait » que c'est le dernier coup.
- **Le masque d'actions est calculé à partir de l'état** (N = 10 × les 5 premiers nombres) : il n'y a rien de plus à stocker dans la mémoire.
  Il n'est utilisé que si `MASQUE_ACTIONS = True` (module 5) ; ici, les actions invalides sont seulement pénalisées (−0,1), comme demandé.
- **`DOUBLE_DQN` et `MASQUE_ACTIONS` sont codés mais désactivés** : au module 5, on les activera **un par un** pour mesurer leur effet.
- **Un seul thread CPU** : mesuré sur 100 épisodes, 36 s au lieu de 66 s avec le réglage par défaut. Pour un réseau de 20 372 paramètres,
  répartir le calcul sur plusieurs cœurs coûte plus cher que le calcul lui-même.
- **Coût** : un pas d'apprentissage (batch de 64 + Adam) coûte ≈ 3,5 ms, une évaluation du SSL ≈ 0,8 ms. Sur 60 000 pas, l'entraînement a demandé 38 347 vraies évaluations du SSL (le cache et les actions invalides évitent les autres).
- **Pourquoi 3000 épisodes** : c'est le point de départ demandé ; chronométré avant le lancement (≈ 13 min prévues). La durée réelle (4,8 à 11,8 min selon la charge de l'ordinateur) reste sous la limite de 15 min.

#### Comment lire les courbes (`dqn_courbes_entrainement.png`)
- **Récompense totale par épisode** = SSL de départ − SSL **final** (moins 0,1 par action invalide). Négative au début (le hasard dégrade souvent
  une architecture et gaspille des coups en actions invalides) ; elle doit **monter** et devenir positive quand l'agent apprend à faire baisser le SSL.
  Chaque épisode est un problème différent : la courbe brute est très bruitée, on lit la **moyenne glissante**.
- **Meilleur SSL vu par épisode** : doit **descendre**. Il dépend beaucoup du problème tiré (certains θ0 permettent −40 dB, d'autres −12 dB), d'où le bruit.
- **Validation** : la courbe la plus fiable (mêmes problèmes à chaque fois, ε = 0). Plus bas = mieux. Le point orange = modèle retenu.
- **Perte de Huber** : en RL elle ne baisse **pas** forcément jusqu'à zéro, car la cible bouge (nouvelles transitions, réseau cible mis à jour). Elle sert surtout
  à détecter un problème (explosion vers de très grandes valeurs, ou NaN).
- **ε** : droite de 1,0 à 0,05 jusqu'à l'épisode 2100, puis plat. Elle aide à lire les autres courbes : tant que ε est grand, les résultats reflètent surtout le hasard.

#### Résultats (exécution réelle, 3000 épisodes)
| Mesure | Valeur |
|---|---|
| Durée | 4,8 min (1ʳᵉ exécution) et 11,8 min (2ᵉ exécution, ordinateur chargé par d'autres programmes) ; résultats **identiques** à l'octet près |
| Pas / évaluations du SSL pendant l'entraînement | 60 000 pas, 38 347 vraies évaluations |
| Validation avant entraînement (poids aléatoires) | −14,69 dB |
| Validation du modèle retenu (épisode 3000) | **−19,32 dB** |

| Épisodes | Récompense moyenne | Meilleur SSL moyen | Perte moyenne |
|---|---|---|---|
| 1–100 | +0,03 dB | −12,25 dB | 0,860 |
| 1001–1100 | +2,19 dB | −14,03 dB | 0,137 |
| 2001–2100 | +5,08 dB | −15,13 dB | 0,138 |
| 2901–3000 | +6,41 dB | −15,98 dB | 0,121 |

- **Courbe de validation** (épisodes 0, 250, …, 3000) : −14,69 ; −15,57 ; −16,62 ; −18,03 ; −17,82 ; −17,24 ; −17,16 ; −18,11 ; −18,35 ; −18,05 ; −18,16 ; −18,71 ; **−19,32** dB.
  Forte baisse jusqu'à l'épisode 750, un palier bruité pendant la décroissance d'ε, puis une nouvelle baisse quand ε est au minimum.
  Le meilleur score est le **dernier** : la courbe descend encore, donc plus d'épisodes pourraient aider (à mesurer au module 5).
- **Agent entraîné vs agent aléatoire** (mêmes 20 problèmes, mêmes 8 départs, 20 coups) : **−19,32 dB contre −16,18 dB** ; le DQN est meilleur sur 16 problèmes,
  égal sur 1, moins bon sur 3. Il utilise en moyenne **76 évaluations** du SSL contre 118 pour l'agent aléatoire.
- **Point faible observé : 55 % des coups de l'agent entraîné sont des actions invalides.** L'agent améliore le SSL pendant ≈ 9 coups (médiane du coup
  où le meilleur SSL est atteint), puis rejoue un coup invalide : l'état ne change presque pas (seule la fraction de coups restants bouge), donc l'argmax
  reste souvent le même. Les coups restants sont perdus (mais gratuits : aucune évaluation). C'est la motivation directe de l'option `MASQUE_ACTIONS` du module 5.

#### Questions probables du professeur
1. **Que calcule exactement votre réseau ?** — 20 nombres : pour chaque déplacement i→j, une estimation de la baisse future du SSL (en dB, actualisée) si on le joue maintenant.
2. **D'où viennent les « bonnes réponses » pour entraîner le réseau, puisqu'il n'y a pas de dataset ?** — De la cible de Bellman, fabriquée à partir de la récompense observée et de la propre estimation (réseau cible) de l'état suivant.
3. **Pourquoi γ = 0,9 ?** — Horizon d'environ 10 coups sur 20 : on valorise une amélioration en plusieurs coups (accepter de remonter un peu pour mieux redescendre), sans trop croire aux estimations lointaines.
4. **Pourquoi une mémoire de rejeu ?** — Les coups successifs d'un épisode se ressemblent beaucoup ; tirer au hasard dans 50 000 transitions casse cette corrélation et réutilise chaque expérience plusieurs fois (le SSL coûte cher à calculer).
5. **Pourquoi un réseau cible ?** — Pour que la cible ne bouge pas à chaque pas ; sans lui, l'apprentissage oscille ou diverge.
6. **Pourquoi Huber et pas l'erreur quadratique (MSE) comme pour le FFNN ?** — Les récompenses ont parfois de très grandes valeurs ; Huber limite l'influence de ces cas.
7. **Comment avez-vous choisi le modèle final ?** — Sur la validation (20 problèmes, graine 47), jamais sur les cas de test.
8. **L'agent a-t-il vu les cas de test ?** — Non : il s'entraîne sur des problèmes tirés au hasard, et aucun problème de validation n'est un cas de test (contrôle f).
9. **Pourquoi la perte ne descend-elle pas à zéro ?** — La cible change constamment ; une perte stable et petite suffit. Ce qui compte, c'est la courbe de validation.
10. **Votre agent fait-il mieux que le hasard ?** — Oui : sur les 20 problèmes de validation, avec les mêmes départs, −19,32 dB contre −16,18 dB, et meilleur sur 16 problèmes sur 20. La comparaison avec l'optimum exact et les références à budget égal sera faite au module 4, sur les cas de test.

### Fichier `outils/verifier_entrainement_DQN.py`

#### À quoi sert ce fichier
Il vérifie les briques de l'entraînement (réseau, mémoire, ε, cible de Bellman), que le modèle enregistré se recharge correctement depuis
`dqn_config.json`, que la validation est séparée du test, et compare l'agent entraîné à un agent aléatoire. Il **extrait** le code de
`livrable/DQN_training.py` sans relancer l'entraînement : c'est bien le code livré qui est testé. Durée : ≈ 25 s.

#### Carte du code
| Lignes | Ce que fait cette partie |
|---|---|
| 1–40 | Imports, affichage UTF-8, fonction `bilan`. |
| 42–57 | Extraction du code livré : les BLOCS COMMUNS (par leurs marqueurs) et `MemoireRejeu`, `valeur_epsilon`, `cible_bellman`, `q_suivant_max` (avec le module `ast`) ; lecture de `dqn_config.json`. |
| 59–67 | a. Sortie du réseau (64, 20) et nombre de paramètres (20 372). |
| 69–84 | b. Mémoire de capacité 5 remplie avec 8 transitions : les 3 plus anciennes doivent avoir disparu ; formes du batch ; chaque s′ reste lié à son s. |
| 86–95 | c. ε à 0 %, 35 %, 70 % et 100 % des pas. |
| 97–112 | d. Cible de Bellman sur un exemple fait à la main ; `q_suivant_max` = max du réseau **cible**. |
| 114–145 | e. Rechargement du modèle, deux parties identiques sur 3 problèmes, score de validation recalculé = score enregistré. |
| 147–158 | f. Aucun problème de validation n'est un cas de test. |
| 160–174 | g. Agent entraîné vs agent aléatoire sur les 20 problèmes de validation, mêmes départs (information). |
| 176–180 | Bilan et code de sortie. |

#### Les notions
- **Agent aléatoire** : il joue un des 20 déplacements au hasard à chaque coup, depuis les mêmes 8 départs que l'agent entraîné. Même budget, même environnement : la seule différence est le « cerveau ».
- **Reproductibilité** : avec ε = 0, la politique est déterministe ; deux parties sur le même problème doivent donner exactement la même architecture.

#### Les choix et pourquoi
- **Extraire le code au lieu de le recopier** : si le test utilisait sa propre copie de `MemoireRejeu`, il pourrait passer alors que la version livrée est fausse.
- **Le test e recalcule tout le score de validation** et le compare à celui écrit dans `dqn_config.json` : cela prouve que `dqn_model.pth` est bien le modèle retenu, et que `dqn_config.json` suffit pour le reconstruire.
- **Le test f signale aussi les problèmes « presque équivalents »** (même N_tot et même sin θ0 à 10⁻³ près) : d'après le module 2, ils auraient presque le même SSL.

#### Questions probables du professeur
1. **Comment savez-vous que la mémoire supprime bien les plus anciennes transitions ?** — Test b : capacité 5, 8 ajouts, il reste exactement les transitions 3 à 7.
2. **Comment savez-vous que la cible ignore le futur au dernier coup ?** — Test d : avec fini = 1, la cible vaut exactement r (2,0), sans le terme 0,9 × 10.
3. **Le fichier `dqn_model.pth` est-il bien le meilleur modèle de validation ?** — Oui : le test e retrouve le score enregistré à 10⁻⁹ près.
4. **Pourquoi comparer à un agent aléatoire ?** — C'est le minimum à battre : si l'agent entraîné ne fait pas mieux que des coups au hasard, il n'a rien appris.
5. **Peut-on relancer le test et obtenir la même chose ?** — Oui : graines fixes et politique déterministe ; le test e le vérifie.

---

## Module 4 : l'évaluation de l'agent sur les cas de test

Deux fichiers : `livrable/test_model_DQN.py` (script livré, le troisième à lancer) et `outils/verifier_test_DQN.py` (contrôles).
Deux petites modifications ailleurs, sans changement de comportement :
- `livrable/cas_test_RL.py` : le code des références (évaluateur avec budget, recherches exhaustive, aléatoire et gloutonne) est maintenant entouré
  des marqueurs `BLOC COMMUN : references`, parce qu'il est **recopié** dans `test_model_DQN.py`. Seules deux lignes de commentaire ont été ajoutées.
- BLOC COMMUN `reseau_Q` : `action_gloutonne` accepte un paramètre optionnel `env` (option « sans revisite », expliquée au module 5).
  Sans ce paramètre, elle fait exactement la même chose qu'avant.

### Fichier `livrable/test_model_DQN.py`

#### À quoi sert ce fichier
C'est **l'examen final** de l'agent. Il recharge le réseau entraîné (`dqn_model.pth`) et ses réglages (`dqn_config.json`), le fait jouer sur les
**100 cas de test** de `cas_test_RL.py` (jamais vus pendant l'entraînement), puis compare son SSL à l'optimum exact et aux deux références.
Il enregistre les résultats (.npy et .mat) et deux figures. Durée mesurée : 3,0 min.

#### Carte du code
| Lignes | Ce que fait cette partie |
|---|---|
| 1–29 | Imports, bandeau « NOUVELLE EXÉCUTION », liste des fichiers lus et produits. |
| 31–43 | Paramètres modifiables (graine 46, seuil 0,5 dB, cas dont on trace le diagramme), graines, un thread CPU, dossier du script. |
| 45–163 | BLOCS COMMUNS `parametres_physiques`, `calcul_AF_performance_metrics` (code du professeur, mot pour mot) et `mesurer`. |
| 166–300 | BLOC COMMUN `environnement` : la classe `EnvReseauAntennes` du module 1. |
| 303–352 | BLOC COMMUN `reseau_Q` : le réseau Q, le masque des actions et `action_gloutonne`. |
| 355–373 | BLOC COMMUN `evaluation_agent` : `evaluer_politique` (R départs, on garde la meilleure architecture vue). |
| 376–479 | BLOC COMMUN `references` (copié de `cas_test_RL.py`) : évaluateur avec budget, recherches exhaustive, aléatoire et gloutonne. |
| 482–506 | Lecture de `dqn_config.json`, reconstruction du réseau Q et de la politique gloutonne, lecture des cas de test. |
| 509–538 | **Boucle sur les 100 cas** : le DQN joue depuis R = 8 départs, puis l'aléatoire et le glouton jouent avec **le même nombre d'évaluations** que le DQN. |
| 541–544 | Enregistrement de `dqn_resultats_test` (12 × M) et `dqn_architectures_test` (5 × M) en .npy et .mat. |
| 547–573 | Tableau des métriques (CLAUDE.md §6) et quelques chiffres complémentaires. |
| 576–603 | Figure `dqn_test_comparaison.png` : SSL par cas, histogramme des écarts à l'optimum. |
| 606–646 | Figure `dqn_test_diagramme.png` : diagramme de rayonnement du cas du cours (optimum, DQN, architecture du cours), puis `plt.show()`. |

#### Les notions
- **Inférence** : utiliser le réseau entraîné **sans** l'entraîner. ε = 0 (aucun coup au hasard), pas de mémoire de rejeu, pas de gradient (`reseau.eval()`, `torch.no_grad()`).
  *Pour un cas (θ0 = 176,22°, N_tot = 24), l'agent part de 8 architectures aléatoires, joue 20 déplacements depuis chacune, et rend la meilleure architecture vue.*
- **Ensemble de test** : des problèmes que l'agent n'a jamais vus et qui n'ont servi à **aucun choix** (ni de modèle, ni d'hyperparamètre).
  C'est la seule note honnête de sa capacité à résoudre un **nouveau** problème.
- **Budget d'évaluations** : le nombre de fois qu'on appelle le code du professeur pour mesurer un SSL. C'est le vrai coût d'une méthode (le réseau Q, lui, coûte quelques microsecondes).
  Comparer deux méthodes sans le même budget n'a pas de sens : une recherche exhaustive (≈ 4320 évaluations par cas) trouve toujours l'optimum.
- **Écart à l'optimum** = SSL trouvé − SSL optimal (≥ 0, en dB). 0 = optimum exact trouvé.
- **Moyenne et médiane** : quelques cas ont un optimum très profond (jusqu'à −51,6 dB, θ0 proche de 0° ou 180°). Ils tirent la moyenne ; la médiane montre le cas « typique ».

#### Les choix et pourquoi
- **Tout est reconstruit depuis `dqn_config.json`** (taille du réseau, T, R, options de masque et de revisite) : le script de test ne peut pas
  utiliser par erreur d'autres réglages que ceux de l'entraînement.
- **Deux comparaisons à budget égal.** (1) Les références de `cas_test_RL.py` à **B = 168** évaluations (le maximum que peut utiliser le DQN : 8 × 21).
  (2) Les mêmes références relancées **cas par cas avec exactement le nombre d'évaluations utilisé par le DQN** : c'est la comparaison la plus juste,
  car le DQN n'utilise pas toujours tout son budget.
- **Les départs de l'agent sont tirés avec la graine 46** : le résultat est reproductible, et indépendant des départs de validation (graine 47).
- **Le diagramme du cas du cours** (θ0 = 112,36°, N_tot = 28) : on le connaît depuis le TP FFNN, c'est donc le meilleur exemple pour la soutenance.
  On y superpose l'architecture du cours `[6,6,6,5,5]`, l'optimum exact et l'architecture du DQN, toutes mesurées avec le code du professeur.

#### Résultats (exécution réelle, modèle du module 3, inférence du cahier des charges : sans masque, sans « sans revisite »)
| Méthode | SSL moyen | SSL médian | Écart moyen | Écart médian | < 0,5 dB | Optimum exact | Évaluations |
|---|---|---|---|---|---|---|---|
| Optimum exhaustif | −21,54 | −18,51 | 0 | 0 | 100 % | 100 % | ≈ 4320 |
| **Agent DQN** | **−18,35** | **−17,61** | **3,19** | **1,10** | **40 %** | **27 %** | **78** |
| Aléatoire (même nb d'évaluations que le DQN) | −15,06 | −15,15 | 6,49 | 4,22 | 6 % | 3 % | 78 |
| Glouton (même nb d'évaluations que le DQN) | −14,35 | −14,20 | 7,19 | 4,35 | 2 % | 2 % | 78 |
| Aléatoire (B = 168) | −16,68 | −16,39 | 4,86 | 3,01 | 12 % | 8 % | 168 |
| Glouton (B = 168) | −16,97 | −16,40 | 4,58 | 2,87 | 24 % | 18 % | 168 |

- Le DQN bat le glouton (même budget) dans **92 cas sur 100**, égalité dans 2, moins bon dans 6. Il bat même les deux références qui ont **deux fois plus** d'évaluations.
- G est bien conservé (écart max à 20·log10(N_tot) : 0,0004 dB, propriété P1). Temps : 0,68 s par cas pour le DQN.
- Cas du cours : DQN `[7,10,10,1,0]` −17,05 dB, à 0,07 dB de l'optimum `[7,6,6,6,3]` (−17,12 dB) ; l'architecture du cours `[6,6,6,5,5]` donne −9,58 dB.
- **Point faible** : les cas à optimum très profond (θ0 proche de 0° ou 180°). Les 15 cas les plus profonds représentent **la moitié** de l'écart total.
  Exemple : cas 40 (θ0 = 176,22°, N_tot = 24), DQN `[8,9,6,1,0]` −25,28 dB, alors que l'optimum `[9,9,6,0,0]` −51,62 dB est **à un seul déplacement** (4→1) :
  l'agent tourne en rond au lieu d'essayer ce voisin. C'est ce que corrigent les améliorations du module 5.
- Remarque : avec 78 évaluations, le glouton fait **moins bien** que l'aléatoire. Il dépense ≈ 20 évaluations par pas pour mesurer tout le voisinage, donc il fait très peu de pas.

#### Questions probables du professeur
1. **Pourquoi ne pas comparer seulement à l'optimum ?** — L'optimum coûte ≈ 4320 évaluations par cas, le DQN 78. Il faut aussi des méthodes simples au même budget pour savoir si l'apprentissage apporte quelque chose.
2. **Le DQN a-t-il vu ces cas ?** — Non : entraînement sur des problèmes tirés au hasard, choix du modèle sur la validation (graine 47), test une seule fois ici.
3. **Pourquoi relancer les références dans ce script ?** — Pour leur donner exactement le même nombre d'évaluations que le DQN, cas par cas, en plus de la comparaison à B = 168.
4. **Comment vérifiez-vous que les SSL affichés sont justes ?** — `outils/verifier_test_DQN.py` re-mesure chaque architecture du DQN avec le code du professeur (écart 0) et vérifie qu'aucune méthode ne « bat » l'optimum exact.
5. **Pourquoi le gain G ne bouge-t-il pas ?** — Un déplacement garde N_tot constant ; le maximum du facteur de réseau vaut N_tot dans la direction θ0, donc G = 20·log10(N_tot) (écart mesuré 0,0004 dB).
6. **Pourquoi la moyenne est-elle loin de la médiane ?** — Quelques cas (θ0 proche de 0° ou 180°) ont un optimum très profond ; les rater coûte 10 à 26 dB d'un coup.
7. **Que veut dire « 40 % à moins de 0,5 dB » ?** — Dans 40 cas sur 100, le DQN trouve une architecture à moins de 0,5 dB de la meilleure possible ; or en moyenne seules 0,08 % des architectures sont dans cette zone.
8. **Pourquoi le glouton est-il si mauvais avec 78 évaluations ?** — Chaque pas du glouton mesure jusqu'à 20 voisins : avec 78 évaluations, il ne fait que 3 ou 4 pas.

### Fichier `outils/verifier_test_DQN.py`

#### À quoi sert ce fichier
Il contrôle les fichiers produits par `test_model_DQN.py` **sans relancer le test**. Surtout, il **re-mesure** chaque architecture trouvée par le DQN
avec le code du professeur, pour s'assurer que les SSL annoncés sont exacts. Durée : ≈ 25 s.

#### Carte du code
| Lignes | Ce que fait cette partie |
|---|---|
| 1–35 | Imports, bandeau, fonction `bilan` (affiche PASS / FAIL). |
| 37–52 | Chargement des blocs communs extraits de `livrable/test_model_DQN.py` (donc le code livré) et des fichiers de résultats. |
| 54–58 | a. Formes 12 × M et 5 × M, et contenus .npy = .mat. |
| 60–64 | b. Architectures valides (somme N_tot, anneaux 0..10) et mêmes cas que `cas_test`. |
| 66–71 | c. Re-mesure de G, SSL, HPBW avec le code du professeur. |
| 73–75 | d. Aucune méthode n'est sous l'optimum exhaustif (sinon l'optimum ou une mesure serait faux). |
| 77–78 | e. Le DQN n'a pas dépassé le budget B = R × (T + 1). |
| 80–82 | f. G = 20·log10(N_tot) (propriété P1). |

#### Les notions
- **Re-mesure** : on ne fait pas confiance aux nombres enregistrés ; on recalcule avec la fonction de référence et on compare.

#### Les choix et pourquoi
- Le code est **extrait** du script livré (et non recopié) : on teste exactement ce qui sera rendu au professeur.

#### Questions probables du professeur
1. **Que prouve le contrôle d ?** — Si une méthode trouvait un SSL plus bas que l'optimum exhaustif, l'optimum serait faux (ou les mesures incohérentes). Aucun cas n'est dans cette situation.
2. **Résultat ?** — 6/6 PASS ; écart de re-mesure 0.

---

## Module 5 : les améliorations, mesurées une par une

Fichiers modifiés : `livrable/DQN_training.py`, `livrable/test_model_DQN.py`, BLOCS COMMUNS `environnement`, `reseau_Q`, `evaluation_agent`
(toutes les copies, dont `outils/env_antennes.py`), `outils/verifier_entrainement_DQN.py` (contrôle h), `README.md`, `requirements.txt`.

### À quoi sert ce module
Rendre l'agent plus précis. Point de départ (module 4, cas de test) : SSL moyen −18,35 dB pour un optimum de −21,54 dB.
Chaque idée est un **drapeau** (True/False) du bloc d'hyperparamètres de `DQN_training.py`, enregistré dans `dqn_config.json` et relu par `test_model_DQN.py`.
L'entraînement utilise maintenant la **carte graphique** (CUDA) si elle existe.

### Carte des changements
| Où | Ce qui change |
|---|---|
| Bloc d'hyperparamètres | Nouveaux drapeaux d'entraînement `SANS_REVISITE`, `RECOMPENSE_MEILLEUR` ; drapeaux d'inférence `INFERENCE_MASQUE`, `INFERENCE_SANS_REVISITE`, `INFERENCE_CACHE_COMMUN` ; `PERIPHERIQUE` (cuda ou cpu) ; validation sur 100 problèmes tous les 500 épisodes. |
| BLOC `environnement` | `reset(..., cache=None)` : on peut donner la mémoire des architectures déjà mesurées sur ce problème. Sans ce paramètre, rien ne change. |
| BLOC `reseau_Q` | `action_gloutonne(..., env)` : option « sans revisite » ; calcul sur le périphérique du réseau (GPU ou CPU). |
| BLOC `evaluation_agent` | `evaluer_politique(..., cache_commun)` : les R départs partagent leur cache. |
| Boucle d'entraînement | Réseaux et batchs envoyés sur `PERIPHERIQUE` ; récompense « meilleur » si le drapeau est activé. |
| `test_model_DQN.py` | Relit les trois drapeaux d'inférence ; charge le modèle sur CPU (`map_location`). |

### Les notions
- **Masque d'actions** : on interdit à l'argmax de choisir un coup impossible (anneau vide, ou anneau d'arrivée plein).
  *Au module 3, 55 % des coups de l'agent étaient invalides : il rejouait « 4→1 » alors que l'anneau 4 était vide, et perdait ses derniers coups.*
- **Sans revisite** : parmi les coups classés par valeur Q décroissante, on joue le meilleur qui mène à une architecture **jamais mesurée**.
  *L'agent ne fait plus « 1→2 puis 2→1 » en boucle : chaque coup apporte une nouvelle information.*
- **Cache commun** : les 8 départs d'un même problème partagent la liste des architectures déjà mesurées. Mesuré : avec un cache par départ,
  seules ≈ 98 des 168 évaluations étaient des architectures **différentes** (les départs retombent dans les mêmes vallées). Avec le cache commun : ≈ 167.
  C'est aussi la règle de comptage des références (évaluations **distinctes**).
- **Double DQN** : le réseau Q choisit a′, le réseau cible l'évalue ; corrige la surestimation des valeurs Q.
- **Récompense « meilleur »** : r = max(0, meilleur SSL avant − SSL après) : seul un nouveau record est récompensé (le résultat d'un épisode est le meilleur vu).
- **Variance d'entraînement** : deux entraînements identiques sauf la graine donnent des agents différents (jusqu'à 1,4 dB d'écart sur 100 problèmes).
  Pour comparer deux réglages, il faut donc plusieurs graines et beaucoup de problèmes.
- **GPU / CUDA** : la carte graphique NVIDIA calcule les multiplications de matrices du réseau. Ici le réseau est petit, le gain est limité ; le coût dominant reste le code du professeur (NumPy, sur CPU).

### Les choix et pourquoi (avec les mesures)
Toutes les comparaisons de cette partie sont faites **hors des cas de test** : 100 problèmes de validation (graine 47) et 100 problèmes de comparaison (graine 48, optimum exhaustif moyen −22,73 dB).

**1. L'inférence (même réseau, celui du module 3, 100 cas de test, diagnostic) :**
| Inférence | SSL moyen | < 0,5 dB | Évaluations |
|---|---|---|---|
| gloutonne simple (module 3) | −18,17 | 39 % | 66 |
| + masque | −18,97 | 46 % | 77 |
| + masque + sans revisite | −19,98 | 66 % | 167 |

**2. Les drapeaux d'entraînement (3000 épisodes, 2 graines, validation 100 problèmes, meilleur point de la courbe) :**
| Réglage | Graine 46 | Graine 146 |
|---|---|---|
| aucun (module 3) | −19,36 | −19,45 |
| `MASQUE_ACTIONS` | −19,27 | −19,63 |
| masque + `SANS_REVISITE` + `RECOMPENSE_MEILLEUR` | −19,78 | −19,67 |
| `RECOMPENSE_MEILLEUR` seul | −19,15 | −18,99 |
Au premier tour (validation à 20 problèmes), `DOUBLE_DQN` et γ = 0,95 n'ont pas mieux fait sur les 100 problèmes de comparaison (−17,90 et −18,66 dB contre −19,69 pour le module 3),
et 12 000 épisodes n'ont pas dépassé ≈ −19,6 dB en validation. **Conclusion : aucun drapeau d'entraînement ne bat nettement l'écart dû à la graine** ; on les garde à False.

**3. Le cache commun (100 problèmes de comparaison) :** module 3 −19,69 → **−19,84** ; masque −18,82 → −19,68 ; réglage D −19,42 → −19,71.
Gain systématique, et les modèles deviennent beaucoup plus proches entre eux.

**4. La validation à 100 problèmes** : avec 20 problèmes, le score de validation suivait surtout le hasard (corrélation faible avec les 100 problèmes de comparaison).
Un ensemble de 8 réseaux (moyenne des Q) n'a apporté que −19,11 dB : écarté.

**Réglage final** : drapeaux d'entraînement du module 3 (False), inférence masque + sans revisite + cache commun, validation 100 problèmes, GPU.

### Résultats finaux (exécution réelle)
Entraînement : 3000 épisodes sur GPU (RTX 4060 Laptop), validation −17,96 → −19,32 → −20,00 → **−20,48 (épisode 1500, retenu)** → −19,77 → −20,02 → −20,11 dB.
Durée affichée 34,9 min, dont ≈ 17 min de mise en veille de l'ordinateur ; ≈ 18 min de calcul réel.

Test (100 cas, une seule fois) :
| Méthode | SSL moyen | SSL médian | Écart moyen | Écart médian | < 0,5 dB | Optimum exact | Évaluations |
|---|---|---|---|---|---|---|---|
| Optimum exhaustif | −21,54 | −18,51 | 0 | 0 | 100 % | 100 % | ≈ 4320 |
| **DQN final** | **−19,87** | **−18,20** | **1,68** | **0,00** | **68 %** | **57 %** | **167** |
| DQN module 3 | −18,35 | −17,61 | 3,19 | 1,10 | 40 % | 27 % | 78 |
| Aléatoire (même budget) | −16,46 | −16,02 | 5,09 | 2,93 | 5 % | 4 % | 167 |
| Glouton (même budget) | −16,47 | −16,04 | 5,08 | 3,38 | 19 % | 16 % | 167 |

- Meilleur que le glouton dans 80 cas, égal dans 16, moins bon dans 4. 31 cas sous −20 dB (l'optimum lui-même n'y est que dans 37 cas).
- L'agent trouve **l'optimum exact dans 57 cas sur 100** en mesurant ≈ 4 % des architectures.
- Le SSL moyen ne peut pas dépasser −21,54 dB (c'est l'optimum) ; l'écart restant vient surtout des optimums très profonds (θ0 proche de 0° ou 180°, pire cas 22,3 dB).

### Questions probables du professeur
1. **Le masque et le « sans revisite », c'est encore du DQN ?** — Oui : l'ordre des coups vient toujours des valeurs Q. On interdit seulement les coups impossibles ou déjà connus, comme un ingénieur ne relancerait pas une simulation déjà faite.
2. **Est-ce équitable vis-à-vis des références ?** — Oui : même nombre d'évaluations distinctes (167), même règle de comptage (une architecture déjà mesurée ne coûte rien).
3. **Pourquoi les drapeaux d'entraînement ne sont-ils pas activés ?** — Mesurés sur 2 graines et 100 problèmes, leurs effets sont plus petits que la variation due à la graine ; on ne garde que ce qui est prouvé.
4. **Pourquoi 100 problèmes de validation ?** — Avec 20, le modèle choisi était celui qui avait eu de la chance ; ses scores ne se retrouvaient pas sur d'autres problèmes.
5. **Avez-vous réglé quelque chose sur les cas de test ?** — Non : tous les choix ont été faits sur la validation (graine 47) et la comparaison (graine 48). Le test final a été lancé une fois.
6. **Pourquoi le GPU n'accélère-t-il pas énormément ?** — Le réseau (20 372 paramètres) et les batchs (64) sont petits, et chaque coup demande un calcul du SSL (NumPy, CPU). Le GPU accélère surtout les pas de gradient.
7. **Pourquoi pas −20 dB de moyenne ?** — −19,87 dB, à 0,13 dB. La moyenne de l'optimum est −21,54 dB ; 63 cas sur 100 ont un optimum au-dessus de −20 dB, donc « tous les cas sous −20 dB » est physiquement impossible. Les pistes : plus de départs R (plus de budget) ou un entraînement plus long avec plusieurs graines.
8. **Que montre l'histogramme des écarts ?** — Une barre à 0 (optimum exact, 57 %) et une petite queue de cas difficiles ; les références ont leur masse entre 2 et 6 dB.

---

## Module 5 bis : R = 16 départs, meilleure de 4 graines, nettoyage

### Ce qui change
| Fichier | Changement |
|---|---|
| `livrable/DQN_training.py` | `R = 16` (au lieu de 8). Options d'entraînement **retirées** : `DOUBLE_DQN`, `MASQUE_ACTIONS`, `SANS_REVISITE`, `RECOMPENSE_MEILLEUR` (mesurées au module 5 : aucun gain prouvé). `q_suivant_max(reseau_cible, s′)` = simple max du réseau cible ; `action_aleatoire(env)` = une des 20 actions au hasard. |
| `livrable/cas_test_RL.py` | `R = 16`, donc budget des références B = 16 × 21 = **336** mesures (relancé : mêmes 100 cas, même optimum). |
| `outils/verifier_entrainement_DQN.py` | Suit la nouvelle signature de `q_suivant_max`. |
| `RAPPORT.md` | Nouveau : rapport de synthèse de tout le projet. |

Les sections des modules 3 et 5 qui parlent de `DOUBLE_DQN`, `MASQUE_ACTIONS` (entraînement), `SANS_REVISITE` (entraînement) et `RECOMPENSE_MEILLEUR`
décrivent des options qui **n'existent plus** dans le code : elles restent ici comme trace des mesures. À l'inférence, le masque, le « sans revisite »
et le cache commun sont toujours là (drapeaux `INFERENCE_*`).

### Les notions
- **Budget** : R × (T + 1) = 16 × 21 = 336 mesures du SSL au plus par cas, soit ≈ 7,6 % des ≈ 4 320 architectures d'un cas.
  Les références reçoivent **le même** budget : la comparaison reste équitable.
- **Choix de la graine sur la validation** : on entraîne 4 fois (graines 46, 146, 246, 346) et on garde le réseau qui a le meilleur score sur
  les 100 problèmes de validation. Le test n'intervient jamais dans ce choix.

### Les choix et pourquoi
- **Pourquoi 16 départs ?** Avec le cache commun, chaque départ apporte des architectures nouvelles : doubler les départs double l'exploration.
  Proposé à l'équipe, qui l'a accepté.
- **Pourquoi retirer les options ?** Une option sans effet prouvé est du code à expliquer et un risque d'erreur, sans bénéfice.
- **Graine 46 retenue** (validation −21,23 dB, contre −21,03 / −20,87 / −20,75) ; c'est la graine par défaut, donc `DQN_training.py` reproduit ce modèle.

### Résultats (exécution réelle, 100 cas de test)
| Méthode | SSL moyen | Écart moyen | Écart médian | < 0,5 dB | Optimum exact | Mesures |
|---|---|---|---|---|---|---|
| Optimum exhaustif | −21,54 | 0 | 0 | 100 % | 100 % | ≈ 4 320 |
| **DQN final** | **−20,72** | **0,82** | **0,00** | **78 %** | **67 %** | 328 |
| Glouton (même budget) | −17,46 | 4,09 | 1,97 | 30 % | 26 % | 328 |
| Aléatoire (même budget) | −17,37 | 4,18 | 2,44 | 15 % | 12 % | 328 |

Durées : `cas_test_RL.py` 14,7 min ; `DQN_training.py` ≈ 21 min sur GPU ; `test_model_DQN.py` 1,5 min.

### Questions probables du professeur
1. **Le budget a doublé : est-ce encore une comparaison juste ?** — Oui, les références ont exactement le même nombre de mesures (328 par cas, ou 336).
2. **Pourquoi pas encore plus de départs ?** — Plus de départs = plus de mesures ; à la limite on refait la recherche exhaustive. 336 mesures, c'est ≈ 7,6 % de l'espace.
3. **Le choix de la graine, n'est-ce pas de la triche ?** — Non : le choix est fait sur la validation (graine 47), jamais sur les cas de test, qui n'ont été joués qu'une fois.
4. **Pourquoi avoir supprimé Double DQN ?** — Mesuré : −17,90 dB contre −19,69 dB sans, sur 100 problèmes. Aucune raison de le garder.

---

## Module 6 : la livraison au professeur

### À quoi sert ce module
Il prépare le zip que le professeur lance sur sa machine : un seul dossier `livrable/`, comme dans le dépôt, avec les 3 scripts et de quoi
lancer l'évaluation tout de suite (cas de test, modèle entraîné). `python test_model_DQN.py` y redonne nos résultats (−20,72 dB).

### Ce qui change
| Fichier | Changement |
|---|---|
| `outils/preparer_livraison.py` | Nouveau : construit `livraison/DQN-Antennes_livrable.zip`. |
| `livrable/*.py` (les 3 scripts) | 2 lignes ajoutées après les imports : `sys.stdout.reconfigure(encoding='utf-8')`. **Les numéros de ligne des « Cartes du code » ci-dessus sont donc décalés de 2** (+2 après les imports). |
| `RAPPORT.md` | Plus de remarque interne ; section « Comment reproduire » mise à jour. |
| `README.md`, `.gitignore` | Section « Préparer la livraison » ; `livraison/` et `sortie_console_*.txt` non versionnés. |

### Contenu du zip
`livrable/` : `cas_test_RL.py`, `DQN_training.py`, `test_model_DQN.py` ; les 5 matrices de `cas_test_RL.py` (`.npy` et `.mat`) ;
`dqn_model.pth` et `dqn_config.json` (notre modèle retenu, graine 46). Rien d'autre (ni `prof/`, ni `outils/`, ni documents internes).

### Carte du code — `outils/preparer_livraison.py`
| Lignes | Ce que fait cette partie |
|---|---|
| 1–8 | Description : contenu du zip et quand le lancer. |
| 9–23 | Chemins, liste des scripts et des fichiers nécessaires au script 3. |
| 25–28 | Contrôle : s'il manque un fichier, on s'arrête avec un message clair. |
| 30–34 | Construction du dossier `livraison/livrable/` à partir de zéro. |
| 36–40 | Création du zip (le dossier `livrable/` est à la racine de l'archive). |
| 42–45 | Affichage du contenu et de la taille du zip. |

### Les notions
- **Reproductibilité** : relancer le même script avec les mêmes graines doit redonner les mêmes chiffres. Vérifié : `test_model_DQN.py` lancé
  depuis le zip décompressé redonne exactement nos architectures et nos SSL (seul le temps de calcul change) ; un ré-entraînement sur notre
  GPU a redonné exactement le même modèle (validation −21,23 dB, test −20,72 dB).
- **Encodage de la console** : sous Windows, quand la sortie d'un script est redirigée (fichier, certains IDE), Python utilise l'encodage
  cp1252, qui ne connaît pas « → » ni « ✅ » : le script plantait au premier `print`. `sys.stdout.reconfigure(encoding='utf-8')` règle le problème
  sans rien changer aux calculs.

### Les choix et pourquoi
- **Modèle entraîné fourni** : l'entraînement dure ≈ 20 min sur GPU (25,6 min sur CPU). Avec `dqn_model.pth` fourni, le professeur voit notre
  résultat en quelques minutes, et peut quand même tout refaire dans l'ordre.
- **Zip minimal, organisé comme `livrable/`** : le professeur lance les scripts comme d'habitude, sans document à lire avant.
- **Paquet testé** : le zip a été décompressé dans un dossier vide et `test_model_DQN.py` lancé depuis ce dossier (sortie : −20,72 dB). Ce test a
  trouvé un fichier manquant (`cas_test_references.npy`), corrigé avant la livraison.

### Questions probables du professeur
1. **Si je ré-entraîne, j'obtiens le même score ?** — Sur notre GPU, exactement le même (vérifié : −20,72 dB). Sur CPU, les calculs en virgule flottante diffèrent un peu, le réseau aussi : mesuré à −20,39 dB (validation −21,14 dB), toujours sous −20 dB.
2. **Pourquoi fournir le modèle déjà entraîné ?** — Pour voir le résultat en quelques minutes ; les 3 scripts relancés dans l'ordre refont tout depuis zéro.
3. **Le code de calcul du SSL est-il le vôtre ?** — Non : `calcul_AF_performance_metrics` est copié mot pour mot de `test_model_FFNN.py`, dans chaque script.
