# CLAUDE.md — DQN (deep reinforcement learning) to minimize the side lobe level of a circular antenna array

This file is the **architecture contract** of the project. Read it fully at the start of every session and follow it.
If a request conflicts with this file, stop and say so instead of guessing.

## 1. Project in three lines
Same antenna array as the professor's course (5 concentric rings, 0..10 elements per ring, 2.45 GHz, r0 = 0.2λ, Δr = 0.5λ).
Given a steering angle `theta0` and a total number of elements `N_tot` (equivalently the main lobe gain, since G = 20·log10(N_tot)),
a **DQN agent** redistributes the elements between the rings, step by step, to **minimize the SSL** (side lobe level, dB, ≤ 0:
"minimize" means "make it as negative as possible"). SSL is always computed with the professor's code.

## 2. Professor's rules (non-negotiable)
1. Separate Python scripts in `livrable/`, run with `python <script>.py`, in order, with no edits. No notebooks, no Colab.
2. Radiation pattern, Gmax, SSL, HPBW are computed with **the professor's code** (`calcul_AF_performance_metrics`
   from `prof/test_model_FFNN.py`), copied **verbatim**. Never change, "fix", optimize or vectorize it.
3. Framework: **PyTorch** only.
4. Every script reads and writes its files **in its own folder** (`script_dir = os.path.dirname(os.path.abspath(__file__))`).
5. Generated matrices are saved in **both `.npy` and `.mat`**.
6. The professor will **debate the code** with us: every file must be explained in `EXPLICATIONS.md` (French).

## 3. Repository layout
```
DQN-Antennes/
├── CLAUDE.md              ← this file
├── EXPLICATIONS.md        ← French, for the human and the oral defense: every module explained (see §8)
├── JOURNAL.md             ← what was done at each module, decisions, results (append only)
├── README.md              ← French, how to install and run
├── requirements.txt
├── .gitignore
├── .claude/settings.json  ← no AI attribution in commits
├── prof/                  ← the professor's original scripts. NEVER MODIFY.
├── livrable/              ← the delivered scripts (+ final trained files at the end)
│   ├── cas_test_RL.py         ← test cases (theta0, N_tot) + reference optimum by exhaustive search
│   ├── DQN_training.py        ← trains the agent
│   └── test_model_DQN.py      ← evaluates the agent vs the references, figures, results
└── outils/                ← dev-only checks, not delivered
```

## 4. The reinforcement learning problem (fixed design)
**Episode.** One episode = one design problem (theta0, N_tot).
- theta0 drawn uniformly in [0°, 180°]; N_tot drawn uniformly in [8, 42].
- The start state is a random valid architecture with sum N_tot (each ring 0..10).
- The episode lasts **T = 20 steps**.

**Action space (20 discrete actions).** "Move one element from ring i to ring j", for i ≠ j (5 × 4 = 20).
- Moving keeps N_tot constant, so **G stays fixed automatically** (property P1 of the report).
- An action is **invalid** if ring i is empty or ring j already has 10 elements. An invalid action leaves the state unchanged and gives reward −0.1.

**State (9 numbers).**
- `N1..N5 / 10`;
- `sin(theta0)` (the pattern depends on theta0 only through sin(theta0), property P2);
- `N_tot / 50`;
- the current SSL / 30;
- the fraction of steps remaining.

**Reward.** `r = SSL_before − SSL_after` (in dB). It is positive when the SSL goes down, i.e. improves.

**Output of an episode.** The best architecture seen during the episode (lowest SSL), with its G, SSL and HPBW from the professor's code.

## 5. The DQN agent (fixed design, crude version first)
**Q-network** (MLP): 9 → 128 → 128 → 20, ReLU, one output per action (the estimated "value" Q(s, a)).

**Training:**
- experience replay buffer: 50 000 transitions; batch 64;
- discount γ = 0.9;
- Huber loss; Adam, lr 1e-3;
- target network synchronized every 500 steps;
- ε-greedy exploration, ε from 1.0 to 0.05 over the first 70 % of training;
- number of episodes in the hyperparameter block (start small, see §9).

**Inference:**
- greedy policy (ε = 0), T steps, starting from R = 8 random starts;
- keep the best architecture seen over all starts.

**Improvements (module 5 only, measured one at a time):** Double DQN, more episodes, other reward shaping. Each is a flag in the hyperparameter block.

All hyperparameters live in **one commented block** at the top of `DQN_training.py` and are saved to `dqn_config.json`.
`test_model_DQN.py` rebuilds everything from `dqn_config.json`.

## 6. References for a fair evaluation
On the same test cases:
- **exhaustive optimum:** all architectures with sum N_tot (each 0..10) evaluated with the professor's code, keeping the lowest SSL. This is the ground truth, computed once by `cas_test_RL.py`;
- **random search** with the **same number of SSL evaluations** as the DQN agent;
- **greedy local search:** at each step try all 20 moves and take the best, with the **same evaluation budget**.

**Metrics:**
- mean final SSL (dB);
- mean gap to the optimum (dB);
- % of cases within 0.5 dB of the optimum;
- number of SSL evaluations;
- time per case.

## 7. Files and conventions
- Every file we create starts with `dqn_` or is one of the scripts above.
- Test cases: `cas_test.npy/.mat`, shape **3 × M** (rows: theta0 in degrees, N_tot, optimal SSL), and `cas_test_architectures_optimales.npy/.mat`, shape **5 × M**.
- Seeds fixed to 46 for `random`, NumPy and PyTorch.
- Shared code (physical parameters, the professor's function, the environment class, the Q-network class) is **copied** in each script that needs it, inside
  `# ===== BLOC COMMUN : <nom> — identique dans <scripts> — ne pas modifier ici seul =====` … `# ===== FIN BLOC COMMUN =====`.
  `outils/verifier_blocs_communs.py` checks the copies are identical.
- Comments and console prints **in French**, professor's style. Plots: `savefig` then `plt.show()`. During development, run headless (`$env:MPLBACKEND="Agg"`).
- Environment: Windows, PowerShell, `.venv\Scripts\python.exe`.

## 8. EXPLICATIONS.md (mandatory, updated at every module)
For each file created or changed, add a French section with:
1. **"À quoi sert ce fichier"**: 3 lines.
2. **"Carte du code"**: a table, lines → what this part does, one simple sentence each.
3. **"Les notions"**: every ML/RL concept used (state, action, reward, Q-value, replay buffer, ε-greedy, target network, γ, Huber loss…),
   each explained in plain words with an antenna example.
4. **"Les choix et pourquoi"**: every design choice and its justification.
5. **"Questions probables du professeur"**: 5 to 10 questions with short answers.

Write it for a third-year engineering student who knows Python but is new to RL.

## 9. How to work (rules for Claude Code)
- Do **only the module you are asked for**. Never start the next one.
- Install any dependency without asking. Debug and fix failures yourself.
- Never modify `prof/`. Never modify this file unless explicitly asked (except the status column of §10).
- **Git:**
  - never add `Co-Authored-By`, "Generated with Claude Code" or any AI attribution;
  - one commit per module, `module N : <résumé>`. **Do not push**;
  - never commit generated files (`*.npy`, `*.mat`, `*.pth`, `*.png`, `*.json` results) unless explicitly asked.
- Keep runtimes reasonable tonight: say how long each script takes and propose a smaller setting if a run exceeds ~15 minutes.
- **At the end of each module:**
  1. run the checks and report the real outputs;
  2. update `EXPLICATIONS.md` and `JOURNAL.md`;
  3. run `outils/verifier_blocs_communs.py`;
  4. mark §10;
  5. commit;
  6. give a short summary in French.

## 10. Modules and status
| Module | Content | Status |
|---|---|---|
| 0 | Repo skeleton, README, requirements, .gitignore, JOURNAL, EXPLICATIONS (intro: RL in plain words) | ☐ |
| 1 | The environment: physics + `EnvReseauAntennes` (reset, step, reward) + checks | ☐ |
| 2 | `cas_test_RL.py`: test cases + exhaustive optimum + random and greedy references | ☐ |
| 3 | `DQN_training.py`: Q-network, replay buffer, ε-greedy, target network, training curves | ☐ |
| 4 | `test_model_DQN.py`: DQN vs optimum vs random vs greedy, figures, results | ☐ |
| 5 | Improvements measured one at a time (Double DQN, episodes…) — optional, time permitting | ☐ |
| 6 | Delivery: LISEZMOI, zip for the professor, final EXPLICATIONS check | ☐ |
