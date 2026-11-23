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
