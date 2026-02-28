"""
DRQN Agent — Deep Recurrent Q-Network with LSTM  (Variant 4)
=============================================================
PyTorch implementation — replaces the buggy TensorFlow version.

Why LSTM works here
-------------------
Under partial observability the game is Non-Markovian: the optimal action
depends on the *history* of plays, not just the current hand.  A plain MLP
forgets everything; an LSTM accumulates information across turns and can
infer the likely board state from the sequence of its own observations.

Architecture (PyTorch)
----------------------
  Input per step : 14-dim partial observation  (hand + card-count hint)
  LSTM(128 units) → hidden state maintained across turns within a match
  Dense(64, ReLU)
  Dense(200, linear)  — Q-value head (one per action)

Training
--------
Episodic replay:
  • Transitions from a *complete match* form one episode.
  • We sample whole episodes (padded to the same length).
  • LSTM hidden state is always reset to zeros at the start of each episode.

This implementation avoids the TensorFlow zero-dim-tensor bug by:
  • Stacking all steps into a (T, 14) tensor before loss computation.
  • Reducing to a scalar loss via torch.nn.SmoothL1Loss.
"""

import os
import sys
import importlib.util
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# ── Path setup: load BaseAgent without name-collision ──────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.join(_HERE, "..")
_SRC  = os.path.join(_ROOT, "src")

_base_spec = importlib.util.spec_from_file_location(
    "_chefshat_base_agent",
    os.path.join(_SRC, "agents", "base_agent.py"),
)
_base_mod = importlib.util.module_from_spec(_base_spec)
_base_spec.loader.exec_module(_base_mod)
BaseAgent = _base_mod.BaseAgent

if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if _SRC not in sys.path:
    sys.path.insert(1, _SRC)

from env_wrappers.partial_obs_wrapper import PartialObsWrapper   # noqa: E402

# ── Constants ──────────────────────────────────────────────────────────────
OBS_SIZE    = PartialObsWrapper.obs_size   # 14
ACTION_SIZE = 200
LSTM_UNITS  = 128
DEVICE      = torch.device("cpu")          # CPU-only for compatibility


# ── Neural Network ──────────────────────────────────────────────────────────
class _LSTMQNet(nn.Module):
    """
    LSTM-based Q-network.

    Forward expects:
        obs_seq : (batch, seq_len, obs_size) float tensor
        h       : (1, batch, lstm_units) float tensor   — hidden state
        c       : (1, batch, lstm_units) float tensor   — cell  state

    Returns:
        q_values : (batch, seq_len, action_size)
        h_new    : (1, batch, lstm_units)
        c_new    : (1, batch, lstm_units)
    """

    def __init__(self, obs_size: int, action_size: int, lstm_units: int):
        super().__init__()
        self.lstm  = nn.LSTM(obs_size, lstm_units, batch_first=True)
        self.fc1   = nn.Linear(lstm_units, 64)
        self.relu  = nn.ReLU()
        self.q_out = nn.Linear(64, action_size)

    def forward(self, obs_seq, h, c):
        lstm_out, (h_new, c_new) = self.lstm(obs_seq, (h, c))
        x = self.relu(self.fc1(lstm_out))       # (batch, seq, 64)
        q = self.q_out(x)                        # (batch, seq, action_size)
        return q, h_new, c_new

    def zero_hidden(self, batch: int = 1):
        """Return zeroed (h, c) tensors."""
        h = torch.zeros(1, batch, self.lstm.hidden_size, device=DEVICE)
        c = torch.zeros(1, batch, self.lstm.hidden_size, device=DEVICE)
        return h, c


class DRQNAgent(BaseAgent):
    """
    Deep Recurrent Q-Network with PyTorch.

    Parameters
    ----------
    name            : player name
    train           : training mode flag
    model_path      : path to save / load weights (.pt file)
    load_model      : attempt to load from model_path if it exists
    episode_buffer  : max number of complete-match episodes in replay buffer
    batch_episodes  : episodes sampled per update
    max_ep_len      : safety cap on episode length (steps)
    gamma           : discount factor
    lr              : Adam learning rate
    epsilon / epsilon_min / epsilon_decay : ε-greedy schedule
    """

    def __init__(
        self,
        name="DRQN_LSTM",
        gamma=0.99,
        lr=1e-4,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.998,
        batch_episodes=4,
        max_ep_len=300,
        episode_buffer=500,
        log_directory="",
        verbose_console=False,
        train=True,
        model_path=None,
        load_model=False,
        run_remote=False,
        host="localhost",
        port=8765,
        room_name="room",
        room_password="password",
    ):
        super().__init__(
            name,
            log_directory,
            verbose_console,
            run_remote,
            host,
            port,
            room_name,
            room_password,
        )

        self.gamma         = gamma
        self.train_mode    = train
        self.epsilon       = epsilon if train else 0.0
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_eps     = batch_episodes
        self.max_ep_len    = max_ep_len
        self.model_path    = model_path

        # Episode-based replay buffer (list of lists of transitions)
        self.ep_buffer    = deque(maxlen=episode_buffer)
        self.cur_episode  = []   # transitions of the ongoing match

        # Per-inference LSTM state (1-step mode)
        self.h = None
        self.c = None

        # Chef's Hat internal state
        self.all_actions          = None
        self.last_state           = None
        self.last_action          = None
        self.last_possible_actions= None

        # Tracking
        self.loss_history    = []
        self.epsilon_history = []
        self.positions       = []
        self.rewards         = []
        self.score_history   = []

        # Build networks
        self.model        = _LSTMQNet(OBS_SIZE, ACTION_SIZE, LSTM_UNITS).to(DEVICE)
        self.target_model = _LSTMQNet(OBS_SIZE, ACTION_SIZE, LSTM_UNITS).to(DEVICE)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn   = nn.SmoothL1Loss()   # Huber equivalent

        # Load weights if requested
        if model_path and load_model and os.path.exists(model_path):
            ckpt = torch.load(model_path, map_location=DEVICE)
            self.model.load_state_dict(ckpt["model"])
            self.target_model.load_state_dict(ckpt["target"])
            self.epsilon = ckpt.get("epsilon", self.epsilon)
            print(f"[DRQN-LSTM] Loaded weights from {model_path}")

        self._reset_lstm_state()

    # ── LSTM state helpers ──────────────────────────────────────────────────
    def _reset_lstm_state(self):
        """Zero the inference LSTM state (called at start of each match)."""
        self.h, self.c = self.model.zero_hidden(batch=1)

    # ── Action selection ────────────────────────────────────────────────────
    def act(self, obs: np.ndarray, mask: np.ndarray, valid_indices: list) -> int:
        """Epsilon-greedy action using the maintained LSTM hidden state."""
        # Prefer non-pass actions
        pass_idx = next(
            (i for i, a in enumerate(self.all_actions) if str(a).lower() == "pass"),
            None,
        )
        non_pass = [i for i in valid_indices if i != pass_idx]
        candidates = non_pass if non_pass else valid_indices
        eff_mask = mask.copy()
        if pass_idx is not None and non_pass:
            eff_mask[pass_idx] = 0

        if self.train_mode and np.random.rand() < self.epsilon:
            return int(np.random.choice(candidates))

        self.model.eval()
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32, device=DEVICE)
            obs_t = obs_t.unsqueeze(0).unsqueeze(0)   # (1, 1, 14)
            q, self.h, self.c = self.model(obs_t, self.h, self.c)
            q = q[0, 0].cpu().numpy()                 # (200,)

        mq = np.where(eff_mask, q, -np.inf)
        if np.all(mq == -np.inf):
            return int(np.random.choice(candidates))
        return int(np.argmax(mq))

    # ── Episodic training ───────────────────────────────────────────────────
    def _train_on_episodes(self):
        """
        Sample batch_episodes from the buffer and train sequentially.
        All computation in PyTorch — no zero-dim tensor bugs.
        """
        if len(self.ep_buffer) < self.batch_eps:
            return

        episodes = random.sample(list(self.ep_buffer), self.batch_eps)
        total_loss_vals = []

        self.model.train()
        self.optimizer.zero_grad()

        batch_loss = torch.tensor(0.0, device=DEVICE, requires_grad=False)

        for ep in episodes:
            ep = ep[: self.max_ep_len]
            T  = len(ep)
            if T < 1:
                continue

            states      = torch.tensor(np.array([t[0] for t in ep]),
                                       dtype=torch.float32, device=DEVICE)  # (T, 14)
            masks       = np.array([t[1] for t in ep])                       # (T, 200)
            actions     = [t[2] for t in ep]
            rewards     = [t[3] for t in ep]
            next_states = torch.tensor(np.array([t[4] for t in ep]),
                                       dtype=torch.float32, device=DEVICE)  # (T, 14)
            next_masks  = np.array([t[5] for t in ep])                       # (T, 200)
            dones       = [t[6] for t in ep]

            # ── Compute target Q-values (no grad) ──
            with torch.no_grad():
                h_t, c_t = self.target_model.zero_hidden(batch=1)
                # (1, T, 14) → run all next-states in one LSTM pass
                ns_seq   = next_states.unsqueeze(0)                           # (1, T, 14)
                tq_all, _, _ = self.target_model(ns_seq, h_t, c_t)
                tq_all   = tq_all[0].cpu().numpy()                           # (T, 200)

            targets = []
            for t in range(T):
                nm        = next_masks[t]
                tq        = tq_all[t]
                best_next = int(np.argmax(np.where(nm, tq, -1e9)))
                if dones[t]:
                    y = float(rewards[t])
                else:
                    y = float(rewards[t]) + self.gamma * float(tq[best_next])
                targets.append(y)

            targets_t = torch.tensor(targets, dtype=torch.float32, device=DEVICE)  # (T,)

            # ── Online Q-values for the taken actions ──
            h_o, c_o = self.model.zero_hidden(batch=1)
            s_seq    = states.unsqueeze(0)                               # (1, T, 14)
            q_all, _, _ = self.model(s_seq, h_o, c_o)
            q_all    = q_all[0]                                          # (T, 200)

            act_idx  = torch.tensor(actions, dtype=torch.long, device=DEVICE)
            q_taken  = q_all[torch.arange(T), act_idx]                  # (T,)

            # ── Huber loss over all steps ──
            ep_loss = self.loss_fn(q_taken, targets_t)
            total_loss_vals.append(ep_loss.item())
            batch_loss = batch_loss + ep_loss

        if total_loss_vals:
            batch_loss = batch_loss / len(total_loss_vals)
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            self.optimizer.step()

            avg_loss = float(np.mean(total_loss_vals))
            self.loss_history.append(avg_loss)
            self.epsilon_history.append(self.epsilon)

            # Decay epsilon
            if self.epsilon > self.epsilon_min and self.train_mode:
                self.epsilon *= self.epsilon_decay

            # Soft-update target network
            tau = 0.01
            for p_online, p_target in zip(self.model.parameters(),
                                          self.target_model.parameters()):
                p_target.data.copy_(tau * p_online.data + (1 - tau) * p_target.data)

    # ── Chef's Hat hooks ─────────────────────────────────────────────────────
    def update_game_start(self, info):
        self.score_history = []
        if "actions" in info:
            self.all_actions = list(info["actions"].values())

    def update_game_over(self, payload):
        if self.train_mode and self.model_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.model_path)), exist_ok=True)
            torch.save(
                {
                    "model":   self.model.state_dict(),
                    "target":  self.target_model.state_dict(),
                    "epsilon": self.epsilon,
                },
                self.model_path,
            )

    def update_new_hand(self, payload):
        """New match → reset LSTM and episode buffer."""
        self._reset_lstm_state()
        self.cur_episode          = []
        self.last_state           = None
        self.last_action          = None
        self.last_possible_actions= None

    def request_cards_to_exchange(self, payload):
        return sorted(payload["hand"])[-payload["n"]:]

    def request_special_action(self, payload):
        return True

    def request_action(self, observations):
        # Apply partial observability
        obs = PartialObsWrapper.transform(observations)

        possible_vals = list(observations["possible_actions"])
        mask          = np.zeros(ACTION_SIZE, dtype=np.float32)
        valid_indices = [self.all_actions.index(v) for v in possible_vals]
        mask[valid_indices] = 1.0

        action_index = self.act(obs, mask, valid_indices)
        action_str   = self.all_actions[action_index]

        # Shaped step reward
        shaped_reward = -0.02
        if str(action_str).lower() == "pass":
            shaped_reward -= 1.0

        # Store transition from previous step
        if (
            self.last_state is not None
            and self.last_action is not None
            and self.train_mode
            and self.last_possible_actions is not None
        ):
            self.cur_episode.append((
                self.last_state,
                self.last_possible_actions,
                self.last_action,
                shaped_reward,
                obs,
                mask,
                False,
            ))

        self.last_state            = obs
        self.last_action           = action_index
        self.last_possible_actions = mask
        return action_index

    def update_match_over(self, payload):
        finishing_order = payload.get("finishing_order", [])
        self.score_history.append(payload.get("scores", {}).copy())

        try:
            place = finishing_order.index(self.name) + 1
        except ValueError:
            place = len(finishing_order)

        reward = 3.0 if place == 1 else (-1.0 if place == 4 else 0.0)
        self.rewards.append(reward)
        self.positions.append(place)

        # Append terminal transition
        if (
            self.last_state is not None
            and self.last_action is not None
            and self.train_mode
            and self.last_possible_actions is not None
        ):
            self.cur_episode.append((
                self.last_state,
                self.last_possible_actions,
                self.last_action,
                reward,
                self.last_state,
                self.last_possible_actions,
                True,
            ))

        if self.cur_episode:
            self.ep_buffer.append(list(self.cur_episode))
        self.cur_episode = []

        self._train_on_episodes()

    # ── Plotting ─────────────────────────────────────────────────────────────
    def plot_loss(self, path):
        import matplotlib.pyplot as plt
        if not self.loss_history:
            return
        fig, ax1 = plt.subplots()
        ax1.set_xlabel("Training Update")
        ax1.set_ylabel("Huber Loss", color="tab:blue")
        ax1.plot(self.loss_history, color="tab:blue", label="Loss")
        ax2 = ax1.twinx()
        ax2.set_ylabel("Epsilon", color="tab:red")
        ax2.plot(self.epsilon_history, color="tab:red", alpha=0.6, label="Epsilon")
        plt.title("DRQN-LSTM (Partial Obs) — Loss & Epsilon  [PyTorch]")
        fig.tight_layout()
        plt.savefig(path)
        plt.close()

    def plot_positions(self, path):
        import matplotlib.pyplot as plt
        if not self.positions:
            return
        plt.figure()
        plt.plot(self.positions, "s-", alpha=0.7, color="darkorange")
        plt.gca().invert_yaxis()
        plt.xlabel("Match")
        plt.ylabel("Finishing position")
        plt.title("DRQN-LSTM (Partial Obs) — Finishing Position  [PyTorch]")
        plt.tight_layout()
        plt.savefig(path)
        plt.close()

    def plot_rewards(self, path, path_avg, window=20):
        import matplotlib.pyplot as plt
        rew = np.array(self.rewards)
        if len(rew) == 0:
            return
        x = np.arange(len(rew))
        plt.figure()
        plt.plot(x, rew, alpha=0.4, label="Raw reward")
        if len(rew) >= window:
            avg = np.convolve(rew, np.ones(window) / window, mode="valid")
            plt.plot(np.arange(window - 1, len(rew)), avg, lw=2, label=f"Avg({window})")
        plt.xlabel("Match")
        plt.ylabel("Reward")
        plt.title("DRQN-LSTM (Partial Obs) — Reward per Match  [PyTorch]")
        plt.legend()
        plt.tight_layout()
        plt.savefig(path_avg)
        plt.close()
