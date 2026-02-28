# Chef's Hat Gym — Reinforcement Learning Assignment (Task 2)

## Student Information

| Field | Value |
|---|---|
| **Student ID** | 16696369 |
| **ID mod 7** | **4** |
| **Assigned Variant** | **Partial Observability Variant** |
| **Module** | Advanced Reinforcement Learning |

---

## Variant Description

**Variant 4 — Partial Observability:**

> Restrict the agent's observations (e.g. limited history or hidden information) and investigate memory-based or recurrent approaches.

In the standard Chef's Hat environment, agents receive:
- Their **own hand** (up to 11 card values)
- The **board / table** state (last 17 cards played)

Under this variant, the **board is completely hidden** from the agent. The agent can only see its own hand (14-dim vector after encoding). This makes the game **non-Markovian**: the optimal action depends on a history of plays that the agent has never directly observed.

The central research question is:

> *Can a memory-based agent (DRQN + LSTM) outperform a memoryless baseline (DQN + MLP) when game state is partially observable?*

---

## Repository Structure

```
ChefsHatGYM/
│
├── env_wrappers/
│   ├── __init__.py
│   └── partial_obs_wrapper.py       ← Strips board info from observations (14-dim output)
│
├── rl_agents/
│   ├── agent_dqn_partial.py         ← Agent A: Dueling DQN (MLP), TensorFlow, partial obs baseline
│   ├── agent_drqn.py                ← Agent B: DRQN (LSTM), PyTorch, memory-based agent
│   ├── train_mlp.py                 ← Training script for Agent A
│   └── train_lstm.py                ← Training script for Agent B
│
├── evaluation/
│   ├── evaluate.py                  ← Evaluate both agents, produce metrics.json
│   └── plot_results.py              ← Generate comparison plots
│
├── run_experiments.py               ← Multi-seed experiment runner (3 seeds × N matches)
│
├── results/                         ← Auto-created; training outputs & plots
│   ├── mlp/                         ← DQN-MLP results (single seed)
│   ├── lstm/                        ← DRQN-LSTM results (single seed)
│   ├── evaluation/                  ← Evaluation metrics and comparison plots
│   └── multi_seed/                  ← Multi-seed variance analysis results
│
├── src/                             ← Chef's Hat Gym core (unchanged)
│   ├── agents/
│   ├── core/
│   └── rooms/
│
├── Simulated_Games/                 ← Pre-run game logs and saved models
│   └── PartialObs_Demo/
│
├── Requirements.txt
└── README.md
```

---

## How to Install

### Prerequisites
- Python 3.9–3.11
- pip

### Installation

```bash
# 1. Clone or download the repository
git clone <repo-url>
cd ChefsHatGYM

# 2. (Recommended) Create a virtual environment
python -m venv chefs_rl_env
chefs_rl_env\Scripts\activate      # Windows
# source chefs_rl_env/bin/activate  # Linux/macOS

# 3. Install the Chef's Hat Gym library
pip install -e .

# 4. Install additional dependencies
pip install -r Requirements.txt
```

**Key dependencies:**

| Package | Version | Used by |
|---|---|---|
| `tensorflow` | ≥ 2.13 | Agent A (DQN-MLP) |
| `torch` | ≥ 2.0 | Agent B (DRQN-LSTM) |
| `numpy` | ≥ 1.24 | Both agents |
| `matplotlib` | ≥ 3.7 | Plotting |

---

## How to Run

All scripts are run from the **repository root** (`ChefsHatGYM/`).

### Train Agent A — DQN MLP (Partial Obs Baseline)

```bash
python rl_agents/train_mlp.py --matches 500 --seed 42 --output results/mlp
```

| Argument | Default | Description |
|---|---|---|
| `--matches` | 500 | Training matches |
| `--seed` | 42 | Random seed |
| `--output` | `results/mlp` | Output directory |

**Output files in `results/mlp/`:**
```
dqn_partial.h5       ← Keras model weights (online network)
dqn_partial.target.h5← Keras model weights (target network)
loss.png             ← Training loss + epsilon decay curve
positions.png        ← Finishing position per match
rewards.png          ← Raw reward per match
rewards_avg.png      ← Smoothed reward (rolling window = 20)
```

---

### Train Agent B — DRQN LSTM (Memory-Based Agent)

```bash
python rl_agents/train_lstm.py --matches 500 --seed 42 --output results/lstm
```

Same arguments as above.

**Output files in `results/lstm/`:**
```
drqn_partial.pt      ← PyTorch checkpoint (model + target + epsilon)
loss.png             ← Training loss + epsilon decay curve
positions.png        ← Finishing position per match
rewards.png          ← Raw reward per match
rewards_avg.png      ← Smoothed reward (rolling window = 20)
```

> **Note:** The DRQN agent saves a `.pt` file (PyTorch native format) rather than `.h5` (Keras). To load it: `torch.load("drqn_partial.pt")`.

---

### Evaluate Both Agents

```bash
python evaluation/evaluate.py \
    --matches 100 \
    --mlp-model  results/mlp/dqn_partial.h5 \
    --lstm-model results/lstm/drqn_partial.pt \
    --output results/evaluation
```

**Output:** `evaluation_summary.txt`, `metrics.json` in `results/evaluation/`

---

### Generate Comparison Plots

```bash
python evaluation/plot_results.py \
    --input  results/evaluation \
    --output results/evaluation
```

**Output:** 4 plots (win rate, avg place, position distribution, reward comparison)

---

### Multi-Seed Experiment (Variance Analysis)

```bash
python run_experiments.py --matches 300 --seeds 42 123 777 --output results/multi_seed
```

| Argument | Default | Description |
|---|---|---|
| `--matches` | 300 | Matches per seed per agent |
| `--seeds` | `42 123 777` | Seeds to test |
| `--output` | `results/multi_seed` | Output directory |
| `--skip-mlp` | — | Skip DQN-MLP training |
| `--skip-lstm` | — | Skip DRQN-LSTM training |

**Output:** Per-seed plots + aggregate comparison charts
```
results/multi_seed/
  mlp_seed42/           ← DQN-MLP results for seed 42
  mlp_seed123/          ← DQN-MLP results for seed 123
  mlp_seed777/          ← DQN-MLP results for seed 777
  lstm_seed42/          ← DRQN-LSTM results for seed 42
  lstm_seed123/         ← DRQN-LSTM results for seed 123
  lstm_seed777/         ← DRQN-LSTM results for seed 777
  multi_seed_win_rates.png    ← Bar chart per seed
  aggregate_comparison.png    ← Mean ± std comparison
  multi_seed_summary.json     ← Raw position data (JSON)
```

---

## Partial Observability Design

### Observation Restriction

| Property | Full Observation | Restricted Observation |
|---|---|---|
| Own hand | ✅ 11 card values | ✅ 11 card values (normalised ÷ 13) |
| Board / last play | ✅ 17 board slots | ❌ **HIDDEN** (zeroed) |
| Opponent hands | ❌ (already hidden) | ❌ (already hidden) |
| Score information | (in payload) | ❌ **HIDDEN** |
| Cards-in-hand hint | — | ✅ 1 normalised value (n / 11) |
| Padding zeros | — | 2 zeros (explicit zeroed slots) |
| **Total size** | **28** | **14** |

The wrapper lives in `env_wrappers/partial_obs_wrapper.py`. Usage:

```python
from env_wrappers.partial_obs_wrapper import PartialObsWrapper

# Inside agent's request_action():
obs = PartialObsWrapper.transform(observations)  # → np.ndarray shape (14,)
```

### Why This Is Non-Markovian

Without the board state, the agent cannot know:
1. What cards were last played
2. Whether it can legally beat the board (must infer from past turns)
3. Whether a "pass" is necessary or strategic

The current 14-dim observation is **not sufficient** to determine the optimal action — the agent must remember the *sequence* of events to infer what is happening. This is the definition of a **POMDP** (Partially Observable Markov Decision Process).

---

## Agents

### Agent A — DQN (MLP) — `rl_agents/agent_dqn_partial.py`

- **Framework:** TensorFlow / Keras
- **Algorithm:** Dueling Double DQN
- **Observation:** 14-dim restricted (hand + card-count hint)
- **Architecture:**
  ```
  Input(14) → Dense(256, ReLU) → Dense(128, ReLU) → Dense(64, ReLU)
                ↓ Value branch       ↓ Advantage branch
             Dense(1)            Dense(200)
                ↖──── Dueling merge ────↗
                         Q(s, a) [200]
  ```
- **Replay:** Experience replay buffer (deque, 20 000 transitions, batch = 256)
- **Target network:** Soft update τ = 0.05 every match
- **Model file:** `.h5` (Keras HDF5)
- **Limitation:** Has **no recurrent memory**. Each turn is processed independently. Cannot reconstruct hidden board state.

---

### Agent B — DRQN (LSTM) — `rl_agents/agent_drqn.py`

- **Framework:** PyTorch (CPU)
- **Algorithm:** Deep Recurrent Q-Network (DRQN)
- **Observation:** Same 14-dim restricted observation
- **Architecture:**
  ```
  Input(14) → LSTM(128 units, hidden state h,c)
                    ↓
               Dense(64, ReLU)
                    ↓
               Q(s, a) [200 linear]
  ```
- **Memory:** LSTM hidden state `(h, c)` maintained **turn-to-turn within each match**, reset to zeros at the start of each new match
- **Episode replay:** Stores complete match episodes in a buffer (up to 500 episodes). Samples 4 episodes per update and trains the LSTM sequentially, so gradient flows through time (BPTT)
- **Loss:** `SmoothL1Loss` (Huber) computed over all `T` steps of each episode in a single vectorised pass — no zero-dim tensor issues
- **Gradient clipping:** `max_norm = 10` for stability
- **Target network:** Soft update τ = 0.01 every match
- **Model file:** `.pt` (PyTorch checkpoint containing `model`, `target`, `epsilon`)

The LSTM's recurrent connection allows it to:
- Remember what it played in previous turns
- Integrate observations over time to infer the hidden board state
- Capture temporal dependencies (e.g., "if I passed last turn and nothing changed on the board…")

---

## Implementation Note — Framework Choice

The DRQN agent was **deliberately implemented in PyTorch** rather than TensorFlow for the following reasons:

1. **Stability:** The TensorFlow episodic DRQN produced a fatal `InvalidArgumentError: Invalid reduction dimension (-1 for input with 0 dimensions)` caused by trying to compute Huber loss on zero-dimensional tensors in step-by-step training loops. PyTorch's `SmoothL1Loss` over a full `(T,)` tensor avoids this entirely.

2. **Easier BPTT control:** PyTorch's dynamic computation graph makes it straightforward to run the LSTM over a full episode sequence and call `.backward()` once, rather than managing per-step `GradientTape` contexts.

3. **Cleaner gradient clipping:** `torch.nn.utils.clip_grad_norm_` applies in one line after `.backward()`, which is simpler and less error-prone than TF's manual clipping.

The DQN-MLP (Agent A) retains TensorFlow because it already runs correctly, and keeping both frameworks illustrates the comparative simplicity of the PyTorch DRQN approach.

---

## Experiments Conducted

### Experiment 1: Single-Seed Training (500 matches)
- Both agents trained for 500 matches vs 3 `RandomAgent` opponents
- Seed: 42
- Metrics: win rate, avg finishing place, smoothed reward curve
- Script: `train_mlp.py` / `train_lstm.py`

### Experiment 2: Evaluation (100 matches, no exploration)
- Trained models evaluated with **ε = 0** (greedy policy)
- Compared against a random agent baseline (expected win rate ≈ 25%)
- **Hypothesis:** DRQN-LSTM shows higher win rate than DQN-MLP
- Script: `evaluation/evaluate.py`

### Experiment 3: Multi-Seed Variance Analysis (3 seeds × 300 matches)
- Seeds: 42, 123, 777
- Measures stability and variance of learning across seeds
- **Expected:** DQN-MLP shows more variance (memoryless, can get stuck)
- Script: `run_experiments.py`

### Experiment 4: Learning Curve Analysis
- Reward smoothed with rolling window of 20 matches
- Shows convergence speed and stability
- **Expected:** DRQN-LSTM converges more smoothly due to temporal credit assignment
- Plots: `rewards_avg.png` in each agent's output directory

---

## How to Interpret Results

### Evaluation Summary (`results/evaluation/evaluation_summary.txt`)
- **Win Rate %:** Fraction of matches the agent finished 1st
  - Random baseline ≈ 25%
  - > 25% = agent learned something useful
- **Avg Place:** Lower is better (1.0 = always wins, 2.5 = random level)
- **Position Distribution:** Ideally agent finishes 1st or 2nd most often

### Learning Curves (`results/*/rewards_avg.png`)
- **X-axis:** Match number (training progression)
- **Y-axis:** Smoothed reward (win = +3, last = −1, middle = 0)
- Upward trend = agent is improving
- DQN-MLP is expected to plateau earlier or be noisier

### Multi-Seed Plots (`results/multi_seed/aggregate_comparison.png`)
- Error bars = standard deviation across 3 seeds
- If DRQN-LSTM has **higher mean and lower std** → more robust and stable learner

---

## Theoretical Justification

### Why MLP Struggles Under Partial Observability
1. The observation is **incomplete** — the board state is missing
2. Each decision is treated as **statistically independent** (Markovian assumption violated)
3. The agent cannot distinguish game states that look identical but differ in history
4. Without memory, the agent cannot learn to "remember what was just played"

### Why LSTM Helps
1. The LSTM maintains a **compressed hidden state** that acts as a memory of past turns
2. Information flows through time via the recurrent connection (BPTT)
3. The agent can implicitly learn to reconstruct the board state from its sequence of hand observations
4. Theoretically motivated by **POMDPs** — recurrent policies are provably optimal for POMDPs while memoryless policies are not
5. Hausknecht & Stone (2015) showed DRQN significantly outperforms DQN in Atari games with partial observability

### Chef's Hat Specific Challenges
- **Large action space (200):** Hard for any RL agent; Q-value masking over valid actions is critical
- **Sparse terminal reward:** Only match outcome signals who won — hard credit assignment problem
- **Stochastic opponents:** 3 random agents inject noise into training signal
- **Role assignment:** Changes the game dynamics match-to-match, adding non-stationarity

---

## Limitations and Challenges

| # | Limitation | Impact |
|---|---|---|
| 1 | **Slow LSTM training** | Episode-level sequential replay is much slower than batched MLP training |
| 2 | **Large action space (200)** | Many actions are invalid at any turn; Q-value masking critical |
| 3 | **Sparse rewards** | Main reward only at match end; credit assignment is hard |
| 4 | **Short training budget** | Full DRQN ideally needs 5 000–50 000 matches (computationally expensive) |
| 5 | **Opponent non-stationarity** | Random opponents are simple but still inject noise |
| 6 | **LSTM gradient instability** | Mitigated by gradient clipping (`max_norm=10`) and soft target updates |

---

## Pre-run Results

Pre-trained model weights and demo run output are available in:

```
Simulated_Games/PartialObs_Demo/
  model/drqn_demo.weights.h5   ← initial DRQN checkpoint (legacy TF format)
  agents/DRQN_Demo/
    PLAYER_DRQN_Demo.log       ← log from demo run
```

> **Note:** The demo `.h5` checkpoint was produced before the PyTorch migration. New checkpoints use `.pt` format.

---

## Video Viva

📹 **Video link is included in the submission.**

The video covers:
1. Explanation of Chef's Hat Gym environment and Variant 4 design
2. Partial observability restriction — what is hidden and why
3. Agent A (DQN-MLP) vs Agent B (DRQN-LSTM) architecture walkthrough
4. Live demonstration of trained agents playing
5. Key experimental results (win rate, learning curves, multi-seed analysis)
6. Limitations, challenges, and potential future improvements

---

## References

- Mnih et al. (2015). *Human-level control through deep reinforcement learning.* Nature, 518, 529–533.
- Hausknecht & Stone (2015). *Deep Recurrent Q-Learning for Partially Observable MDPs.* AAAI Fall Symposium.
- Barros et al. (2023). *Incorporating rivalry in reinforcement learning for a competitive game.* Neural Computing and Applications.
- Sutton & Barto (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
- Paszke et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS.

---
