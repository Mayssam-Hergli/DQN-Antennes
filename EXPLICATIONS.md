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
