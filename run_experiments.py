"""
run_experiments.py — Multi-seed experiment runner
==================================================
Variant 4: Partial Observability Variant  (Student ID 16696369 mod 7 = 4)

Runs DQN-MLP and DRQN-LSTM training across multiple random seeds to
assess variance and statistical stability. Produces:

  - Per-seed training plots (rewards, loss, positions)
  - Aggregated win-rate comparison across seeds
  - Variance analysis bar chart

Usage
-----
    python run_experiments.py [--matches N] [--seeds S S S] [--output DIR] [--skip-mlp] [--skip-lstm]

Example
-------
    python run_experiments.py --matches 300 --seeds 42 123 777 --output results/multi_seed
"""

import os
import sys
import argparse
import json
import asyncio
import random
import numpy as np

_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from rooms.room import Room                          # noqa: E402
from agents.random_agent import RandomAgent          # noqa: E402
from rl_agents.agent_dqn_partial import DQNPartialAgent     # noqa: E402
from rl_agents.agent_drqn import DRQNAgent                  # noqa: E402


def run_single_training(AgentClass, agent_kwargs, matches, seed, output_dir, agent_tag):
    """Run one seed of training, return the agent instance."""
    random.seed(seed)
    np.random.seed(seed)

    os.makedirs(output_dir, exist_ok=True)
    # DQN-MLP uses .h5; DRQN-LSTM (PyTorch) uses .pt
    ext = ".pt" if "drqn" in agent_tag else ".h5"
    model_path = os.path.join(output_dir, f"{agent_tag}_seed{seed}{ext}")
    agent_kwargs["model_path"] = model_path

    room = Room(
        run_remote_room=False,
        room_name=f"{agent_tag}_Seed{seed}",
        max_matches=matches,
        output_folder=output_dir,
        save_game_dataset=False,
        save_logs_game=False,
        save_logs_room=False,
    )
    for i in range(3):
        room.connect_player(
            RandomAgent(name=f"Rand{i}", log_directory=room.room_dir, verbose_log=False)
        )
    agent = AgentClass(**agent_kwargs)
    room.connect_player(agent)

    asyncio.run(room.run())

    # Save individual plots
    agent.plot_rewards(
        os.path.join(output_dir, f"rewards_{agent_tag}_seed{seed}.png"),
        os.path.join(output_dir, f"rewards_avg_{agent_tag}_seed{seed}.png"),
    )
    agent.plot_loss(os.path.join(output_dir, f"loss_{agent_tag}_seed{seed}.png"))

    return agent


def aggregate_and_plot(all_results: dict, output_dir: str):
    """
    all_results = {
        'DQN-MLP': {'seed_42': [positions...], 'seed_123': [positions...], ...},
        'DRQN-LSTM': { ... }
    }
    """
    import matplotlib.pyplot as plt

    # Win rate per seed
    fig, ax = plt.subplots(figsize=(10, 5))
    x_offset = 0
    colours = {"DQN-MLP": "#4C72B0", "DRQN-LSTM": "#DD8452", "PPO": "#55A868", "RecurrentPPO": "#C44E52"}
    xtick_positions = []
    xtick_labels = []

    for agent_name, seed_data in all_results.items():
        seed_labels = sorted(seed_data.keys())
        win_rates = [
            np.mean(np.array(seed_data[s]) == 1) * 100 for s in seed_labels
        ]
        mean_wr = np.mean(win_rates)
        std_wr = np.std(win_rates)

        xs = [x_offset + i for i in range(len(seed_labels))]
        ax.bar(xs, win_rates, color=colours.get(agent_name, "#808080"), alpha=0.7,
               label=f"{agent_name} (μ={mean_wr:.1f}%, σ={std_wr:.1f}%)", edgecolor="black")
        # Mean line
        ax.hlines(mean_wr, min(xs) - 0.4, max(xs) + 0.4,
                  colors=colours.get(agent_name, "#808080"), linewidths=2, linestyles="--")
        for x, s in zip(xs, seed_labels):
            xtick_positions.append(x)
            xtick_labels.append(f"{agent_name}\n{s}")
        x_offset += len(seed_labels) + 1

    ax.axhline(25, linestyle=":", color="gray", alpha=0.7, label="Random baseline (25%)")
    ax.set_xticks(xtick_positions)
    ax.set_xticklabels(xtick_labels, fontsize=8, rotation=30, ha="right")
    ax.set_ylabel("Win Rate (%)", fontsize=12)
    ax.set_title("Win Rate per Seed — DQN-MLP vs DRQN-LSTM (Partial Obs)", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    path = os.path.join(output_dir, "multi_seed_win_rates.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[MultiSeed] Saved: {path}")

    # Mean ± std comparison bar
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    agent_names = list(all_results.keys())
    means, stds = [], []
    for agent_name in agent_names:
        seed_data = all_results[agent_name]
        win_rates = [np.mean(np.array(v) == 1) * 100 for v in seed_data.values()]
        means.append(np.mean(win_rates))
        stds.append(np.std(win_rates))

    x = np.arange(len(agent_names))
    col = [colours.get(a, "#808080") for a in agent_names]
    ax2.bar(x, means, yerr=stds, capsize=6, color=col, edgecolor="black", width=0.4)
    ax2.axhline(25, linestyle="--", color="gray", alpha=0.7, label="Random (25%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(agent_names, fontsize=12)
    ax2.set_ylabel("Win Rate (%)", fontsize=12)
    ax2.set_title("Mean Win Rate ± Std Dev (Multiple Seeds)", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=10)
    fig2.tight_layout()
    path2 = os.path.join(output_dir, "aggregate_comparison.png")
    plt.savefig(path2, dpi=150)
    plt.close()
    print(f"[MultiSeed] Saved: {path2}")


def run_experiments(matches, seeds, output_dir, skip_mlp=False, skip_lstm=False):
    os.makedirs(output_dir, exist_ok=True)
    all_results = {}

    if not skip_mlp:
        print(f"\n{'='*55}")
        print("  Training DQN-MLP across seeds:", seeds)
        print(f"{'='*55}")
        mlp_results = {}
        for seed in seeds:
            seed_dir = os.path.join(output_dir, f"mlp_seed{seed}")
            agent = run_single_training(
                DQNPartialAgent,
                {"name": "DQN_MLP", "train": True, "log_directory": seed_dir, "verbose_console": False},
                matches, seed, seed_dir, "dqn_mlp",
            )
            mlp_results[f"seed_{seed}"] = agent.positions
            wr = np.mean(np.array(agent.positions) == 1)
            print(f"  [DQN-MLP] Seed {seed}: win rate = {wr:.1%}")
        all_results["DQN-MLP"] = mlp_results

    if not skip_lstm:
        print(f"\n{'='*55}")
        print("  Training DRQN-LSTM across seeds:", seeds)
        print(f"{'='*55}")
        lstm_results = {}
        for seed in seeds:
            seed_dir = os.path.join(output_dir, f"lstm_seed{seed}")
            agent = run_single_training(
                DRQNAgent,
                {"name": "DRQN_LSTM", "train": True, "log_directory": seed_dir, "verbose_console": False},
                matches, seed, seed_dir, "drqn_lstm",
            )
            lstm_results[f"seed_{seed}"] = agent.positions
            wr = np.mean(np.array(agent.positions) == 1)
            print(f"  [DRQN-LSTM] Seed {seed}: win rate = {wr:.1%}")
        all_results["DRQN-LSTM"] = lstm_results

    # Save JSON summary
    summary_path = os.path.join(output_dir, "multi_seed_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[MultiSeed] Summary saved to {summary_path}")

    # Generate aggregation plots
    aggregate_and_plot(all_results, output_dir)

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-seed experiment runner")
    parser.add_argument("--matches", type=int, default=300,
                        help="Matches per seed per agent (default: 300)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777],
                        help="Random seeds (default: 42 123 777)")
    parser.add_argument("--output", type=str, default="results/multi_seed",
                        help="Output directory (default: results/multi_seed)")
    parser.add_argument("--skip-mlp", action="store_true",
                        help="Skip DQN-MLP training")
    parser.add_argument("--skip-lstm", action="store_true",
                        help="Skip DRQN-LSTM training")
    args = parser.parse_args()

    run_experiments(
        args.matches, args.seeds, args.output,
        skip_mlp=args.skip_mlp, skip_lstm=args.skip_lstm,
    )
