"""
train_mlp.py — Train DQN (MLP) Baseline under Partial Observability
====================================================================
Variant 4: Partial Observability Variant  (Student ID 16696369 mod 7 = 4)

Agent A: DQN with plain MLP, observation restricted to hand only (14-dim).
Opponents: 3 × RandomAgent (non-learning).

Usage
-----
    python agents/train_mlp.py [--matches N] [--seed S] [--output DIR]

Outputs (saved under results/mlp/)
-----------------------------------
  dqn_partial.h5          — final model weights
  dqn_partial.target.h5   — target model weights
  loss.png                 — training loss + epsilon curve
  positions.png            — finishing position per match
  rewards.png              — raw reward per match
  rewards_avg.png          — smoothed reward curve
"""

import os
import sys
import asyncio
import argparse
import random
import numpy as np

# --- Path setup -----------------------------------------------------------
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from rooms.room import Room                          # noqa: E402
from agents.random_agent import RandomAgent          # noqa: E402
from rl_agents.agent_dqn_partial import DQNPartialAgent     # noqa: E402


def train(matches: int, seed: int, output_dir: str):
    random.seed(seed)
    np.random.seed(seed)

    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "dqn_partial.h5")

    room = Room(
        run_remote_room=False,
        room_name="DQN_Partial_Train",
        max_matches=matches,
        output_folder=output_dir,
        save_game_dataset=False,
        save_logs_game=False,
        save_logs_room=False,
    )

    # 3 random opponents
    for i in range(3):
        room.connect_player(
            RandomAgent(name=f"Random{i}", log_directory=room.room_dir, verbose_log=False)
        )

    # Our DQN agent
    agent = DQNPartialAgent(
        name="DQN_MLP",
        train=True,
        model_path=model_path,
        log_directory=room.room_dir,
        verbose_console=False,
    )
    room.connect_player(agent)

    print(f"[DQN-MLP] Training for {matches} matches, seed={seed}")
    print(f"[DQN-MLP] Output → {output_dir}")

    asyncio.run(room.run())

    # Save plots
    agent.plot_loss(os.path.join(output_dir, "loss.png"))
    agent.plot_positions(os.path.join(output_dir, "positions.png"))
    agent.plot_rewards(
        os.path.join(output_dir, "rewards.png"),
        os.path.join(output_dir, "rewards_avg.png"),
        window=20,
    )

    n = len(agent.rewards)
    win_rate = sum(1 for p in agent.positions if p == 1) / max(n, 1)
    print(f"[DQN-MLP] Finished {n} matches | Win rate: {win_rate:.2%} | Final epsilon: {agent.epsilon:.4f}")
    print(f"[DQN-MLP] Model saved to {model_path}")
    return agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DQN-MLP (Partial Obs)")
    parser.add_argument("--matches", type=int, default=500,
                        help="Number of matches to train (default: 500)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--output", type=str, default="results/mlp",
                        help="Output directory (default: results/mlp)")
    args = parser.parse_args()
    train(args.matches, args.seed, args.output)
