"""
DQN (MLP) Agent — Partial Observability Baseline  (Variant 4)
==============================================================
This agent uses a Dueling DQN with a plain feed-forward (MLP) network.
It operates on the RESTRICTED 14-dimensional observation produced by
``PartialObsWrapper``.

Because the observation hides the board / table-top, the agent has NO WAY
to know what card was last played.  This is the control baseline: it shows
what performance you get with a reactive policy that has no memory.

Architecture
------------
  Input  : 14-dim restricted observation
  Shared : Dense(256) → Dense(128) → Dense(64)
  Value  : Dense(1)
  Adv.   : Dense(action_size)
  Output : Dueling Q-values (action_size = 200)
"""

import os
import sys
import importlib.util
import numpy as np
from collections import deque
import random

import tensorflow as tf
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Dense, Lambda, Add
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import Huber

# ---- Path setup: load BaseAgent from src/agents without ambiguity ----
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.join(_HERE, "..")
_SRC = os.path.join(_ROOT, "src")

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

from env_wrappers.partial_obs_wrapper import PartialObsWrapper  # noqa: E402


def _dueling_lambda(a):
    return a - tf.reduce_mean(a, axis=1, keepdims=True)


class DQNPartialAgent(BaseAgent):
    """
    DQN (MLP) agent trained under partial obs (Variant 4 baseline).

    Parameters
    ----------
    name          : player name
    state_size    : 14  (REDUCED_OBS_SIZE from PartialObsWrapper)
    action_size   : 200 (fixed by ChefsHat environment)
    train         : True → training mode (epsilon-greedy + replay)
    model_path    : where to save / load weights (.h5)
    load_model    : whether to try loading existing weights
    """

    def __init__(
        self,
        name="DQN_Partial",
        state_size=14,
        action_size=200,
        gamma=0.99,
        lr=1e-4,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.998,
        batch_size=256,
        memory_size=20000,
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

        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=memory_size)
        self.gamma = gamma
        self.train_mode = train
        self.epsilon = epsilon if train else 0.0
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.model_path = model_path

        self.all_actions = None
        self.last_state = None
        self.last_action = None
        self.last_possible_actions = None
        self.episode = []

        # Tracking
        self.loss_history = []
        self.epsilon_history = []
        self.positions = []
        self.rewards = []
        self.score_history = []

        # Build or load networks
        if model_path and load_model and os.path.exists(model_path):
            self.model = tf.keras.models.load_model(
                model_path,
                custom_objects={"_dueling_lambda": _dueling_lambda},
            )
            tgt = model_path.replace(".h5", ".target.h5")
            if os.path.exists(tgt):
                self.target_model = tf.keras.models.load_model(
                    tgt,
                    custom_objects={"_dueling_lambda": _dueling_lambda},
                )
            else:
                self.target_model = self._build_model(lr)
                self.target_model.set_weights(self.model.get_weights())
        else:
            self.model = self._build_model(lr)
            self.target_model = self._build_model(lr)
            self.target_model.set_weights(self.model.get_weights())

    # ------------------------------------------------------------------
    # Network
    # ------------------------------------------------------------------
    def _build_model(self, lr=1e-4):
        state_in = Input(shape=(self.state_size,), name="state_in")
        x = Dense(256, activation="relu")(state_in)
        x = Dense(128, activation="relu")(x)
        x = Dense(64, activation="relu")(x)
        value = Dense(1, activation="linear")(x)
        adv = Dense(self.action_size, activation="linear")(x)
        adv_norm = Lambda(_dueling_lambda, output_shape=(self.action_size,))(adv)
        q = Add()([value, adv_norm])
        m = Model(inputs=state_in, outputs=q)
        m.compile(loss=Huber(), optimizer=Adam(learning_rate=lr))
        return m

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------
    def act(self, state, mask, valid_indices):
        # Prefer non-pass actions
        pass_idx = next(
            (i for i, a in enumerate(self.all_actions) if str(a).lower() == "pass"),
            None,
        )
        non_pass = [i for i in valid_indices if i != pass_idx]
        if non_pass:
            candidates = non_pass
            eff_mask = np.copy(mask)
            if pass_idx is not None:
                eff_mask[pass_idx] = 0
        else:
            candidates = valid_indices
            eff_mask = mask

        if self.train_mode and np.random.rand() < self.epsilon:
            return int(np.random.choice(candidates))

        q = self.model.predict(state[np.newaxis, :], verbose=0)[0]
        mq = np.where(eff_mask, q, -np.inf)
        if np.all(mq == -np.inf):
            return int(np.random.choice(candidates))
        return int(np.argmax(mq))

    # ------------------------------------------------------------------
    # Replay / training
    # ------------------------------------------------------------------
    def remember(self, s, pa, a, r, ns, npa, done):
        if self.train_mode:
            self.memory.append((s, pa, a, r, ns, npa, done))

    def replay(self):
        if not self.train_mode or len(self.memory) < self.batch_size:
            return
        batch = random.sample(self.memory, self.batch_size)
        states = np.array([x[0] for x in batch])
        pa = np.array([x[1] for x in batch])
        acts = np.array([x[2] for x in batch])
        rews = np.array([x[3] for x in batch])
        nstates = np.array([x[4] for x in batch])
        npa = np.array([x[5] for x in batch])
        dones = np.array([x[6] for x in batch])

        nq = self.model.predict(nstates, verbose=0)
        nq_m = np.where(npa, nq, -np.inf)
        best_next = np.argmax(nq_m, axis=1)
        tgt_next = self.target_model.predict(nstates, verbose=0)
        target = self.model.predict(states, verbose=0)
        losses = []
        for i in range(self.batch_size):
            old = target[i][acts[i]]
            if dones[i]:
                target[i][acts[i]] = rews[i]
            else:
                target[i][acts[i]] = rews[i] + self.gamma * tgt_next[i][best_next[i]]
            losses.append(abs(old - target[i][acts[i]]))

        hist = self.model.fit(states, target, epochs=1, verbose=0)
        self.loss_history.append(float(np.mean(losses)))
        self.epsilon_history.append(self.epsilon)
        if self.epsilon > self.epsilon_min and self.train_mode:
            self.epsilon *= self.epsilon_decay
        # Soft update
        mw = self.model.get_weights()
        tw = self.target_model.get_weights()
        self.target_model.set_weights(
            [0.05 * m + 0.95 * t for m, t in zip(mw, tw)]
        )

    # ------------------------------------------------------------------
    # Chef's Hat hooks
    # ------------------------------------------------------------------
    def update_game_start(self, info):
        self.score_history = []
        if "actions" in info:
            self.all_actions = list(info["actions"].values())

    def update_game_over(self, payload):
        if self.train_mode and self.model_path:
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            self.model.save(self.model_path)
            self.target_model.save(self.model_path.replace(".h5", ".target.h5"))

    def update_new_hand(self, payload):
        self.episode = []
        self.last_state = None
        self.last_action = None
        self.last_possible_actions = None

    def request_cards_to_exchange(self, payload):
        return sorted(payload["hand"])[-payload["n"]:]

    def request_special_action(self, payload):
        return True

    def request_action(self, observations):
        # ---- Apply partial observability ----
        obs = PartialObsWrapper.transform(observations)

        possible_actions_values = list(observations["possible_actions"])
        mask = np.zeros(self.action_size, dtype=np.float32)
        valid_indices = [self.all_actions.index(v) for v in possible_actions_values]
        mask[valid_indices] = 1.0

        action_index = self.act(obs, mask, valid_indices)
        action_str = self.all_actions[action_index]

        # Shaped reward: penalise passing
        shaped_reward = -0.02
        if str(action_str).lower() == "pass":
            shaped_reward -= 1.0

        if (
            self.last_state is not None
            and self.last_action is not None
            and self.train_mode
            and self.last_possible_actions is not None
        ):
            self.episode.append(
                (
                    self.last_state,
                    self.last_possible_actions,
                    self.last_action,
                    shaped_reward,
                    obs,
                    mask,
                    False,
                )
            )
        self.last_state = obs
        self.last_action = action_index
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

        if (
            self.last_state is not None
            and self.last_action is not None
            and self.train_mode
            and self.last_possible_actions is not None
        ):
            self.episode.append(
                (
                    self.last_state,
                    self.last_possible_actions,
                    self.last_action,
                    reward,
                    self.last_state,
                    self.last_possible_actions,
                    True,
                )
            )
        for exp in self.episode:
            self.remember(*exp)
        self.episode = []
        self.replay()

    # ------------------------------------------------------------------
    # Plotting helpers
    # ------------------------------------------------------------------
    def plot_loss(self, path):
        import matplotlib.pyplot as plt
        if not self.loss_history:
            return
        fig, ax1 = plt.subplots()
        ax1.set_xlabel("Training Step")
        ax1.set_ylabel("Loss", color="tab:blue")
        ax1.plot(self.loss_history, color="tab:blue", label="Loss")
        ax2 = ax1.twinx()
        ax2.set_ylabel("Epsilon", color="tab:red")
        ax2.plot(self.epsilon_history, color="tab:red", label="Epsilon")
        plt.title("DQN-MLP (Partial Obs) — Loss & Epsilon")
        fig.tight_layout()
        plt.savefig(path)
        plt.close()

    def plot_positions(self, path):
        import matplotlib.pyplot as plt
        if not self.positions:
            return
        plt.figure()
        plt.plot(self.positions, "o-", alpha=0.7)
        plt.gca().invert_yaxis()
        plt.xlabel("Match")
        plt.ylabel("Finishing position")
        plt.title("DQN-MLP (Partial Obs) — Finishing Position")
        plt.tight_layout()
        plt.savefig(path)
        plt.close()

    def plot_rewards(self, path, path_avg, window=20):
        import matplotlib.pyplot as plt
        rew = np.array(self.rewards)
        x = np.arange(len(rew))
        plt.figure()
        plt.plot(x, rew, alpha=0.4, label="Raw reward")
        if len(rew) >= window:
            avg = np.convolve(rew, np.ones(window) / window, mode="valid")
            plt.plot(np.arange(window - 1, len(rew)), avg, lw=2, label=f"Avg({window})")
        plt.xlabel("Match")
        plt.ylabel("Reward")
        plt.title("DQN-MLP (Partial Obs) — Reward per Match")
        plt.legend()
        plt.tight_layout()
        plt.savefig(path_avg)
        plt.close()
