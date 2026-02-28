"""
plot_results.py — Generate comparison plots for DQN-MLP vs DRQN-LSTM
=====================================================================
Variant 4: Partial Observability Variant  (Student ID 16696369 mod 7 = 4)

Reads metrics.json produced by evaluate.py and generates publication-
quality comparison figures:

  1. win_rate_comparison.png   — bar chart of win rates
  2. avg_place_comparison.png  — bar chart of average finishing place
  3. position_distribution.png — stacked bar of 1st/2nd/3rd/4th rates
  4. reward_comparison.png     — bar chart of avg reward

Usage
-----
    python evaluation/plot_results.py [--input DIR] [--output DIR]

If training logs are available, also generates:
  5. learning_curves_mlp.png   — DQN-MLP reward curve over matches
  6. learning_curves_lstm.png  — DRQN-LSTM reward curve over matches
"""

import os
import sys
import json
import argparse
import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)


def plot_win_rate(metric_dict: dict, output_dir: str):
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    agents = list(metric_dict.keys())
    win_rates = [metric_dict[a]["win_rate"] * 100 for a in agents]
    colours = ["#4C72B0", "#DD8452", "#55A868"][:len(agents)]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(agents, win_rates, color=colours, width=0.5, edgecolor="black", linewidth=0.6)
    ax.set_ylabel("Win Rate (%)", fontsize=12)
    ax.set_title("Win Rate Comparison (Partial Observability Variant)", fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(win_rates) * 1.35 + 5)
    for bar, val in zip(bars, win_rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{val:.1f}%",
            ha="center", va="bottom", fontsize=11,
        )
    ax.axhline(25, linestyle="--", color="gray", alpha=0.7, label="Random baseline (25%)")
    ax.legend(fontsize=10)
    fig.tight_layout()
    path = os.path.join(output_dir, "win_rate_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] Saved: {path}")


def plot_avg_place(metric_dict: dict, output_dir: str):
    import matplotlib.pyplot as plt

    agents = list(metric_dict.keys())
    avg_places = [metric_dict[a]["avg_place"] for a in agents]
    colours = ["#4C72B0", "#DD8452", "#55A868"][:len(agents)]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(agents, avg_places, color=colours, width=0.5, edgecolor="black", linewidth=0.6)
    ax.set_ylabel("Average Finishing Place", fontsize=12)
    ax.set_title("Average Finishing Place (lower = better)", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 4.5)
    ax.invert_yaxis()
    ax.set_ylim(4.5, 0)
    for bar, val in zip(bars, avg_places):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.05,
            f"{val:.2f}",
            ha="center", va="top", fontsize=11,
        )
    ax.axhline(2.5, linestyle="--", color="gray", alpha=0.7, label="Random baseline (2.5)")
    ax.legend(fontsize=10)
    fig.tight_layout()
    path = os.path.join(output_dir, "avg_place_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] Saved: {path}")


def plot_position_distribution(metric_dict: dict, output_dir: str):
    import matplotlib.pyplot as plt

    agents = list(metric_dict.keys())
    pos_labels = [1, 2, 3, 4]
    colours = ["#2ca02c", "#aec7e8", "#ffbb78", "#d62728"]
    x = np.arange(len(agents))
    width = 0.5

    fig, ax = plt.subplots(figsize=(8, 5))
    bottoms = np.zeros(len(agents))
    for pidx, (pos, col) in enumerate(zip(pos_labels, colours)):
        vals = np.array([metric_dict[a]["position_dist"].get(pos, 0) * 100 for a in agents])
        bars = ax.bar(x, vals, width, bottom=bottoms, label=f"{pos}{'st' if pos==1 else 'nd' if pos==2 else 'rd' if pos==3 else 'th'}", color=col, edgecolor="white")
        for i, bar in enumerate(bars):
            if vals[i] > 4:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bottoms[i] + vals[i] / 2,
                    f"{vals[i]:.0f}%",
                    ha="center", va="center", fontsize=9, color="black", fontweight="bold"
                )
        bottoms += vals

    ax.set_xticks(x)
    ax.set_xticklabels(agents, fontsize=11)
    ax.set_ylabel("Percentage of Matches (%)", fontsize=12)
    ax.set_title("Finishing Position Distribution", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.legend(title="Place", loc="upper right", fontsize=9)
    fig.tight_layout()
    path = os.path.join(output_dir, "position_distribution.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] Saved: {path}")


def plot_avg_reward(metric_dict: dict, output_dir: str):
    import matplotlib.pyplot as plt

    agents = list(metric_dict.keys())
    avg_rewards = [metric_dict[a]["avg_reward"] for a in agents]
    colours = ["#4C72B0", "#DD8452", "#55A868"][:len(agents)]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(agents, avg_rewards, color=colours, width=0.5, edgecolor="black", linewidth=0.6)
    ax.set_ylabel("Average Reward per Match", fontsize=12)
    ax.set_title("Average Reward Comparison", fontsize=13, fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="-")
    for bar, val in zip(bars, avg_rewards):
        sign = "+" if val >= 0 else ""
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02 * max(abs(r) for r in avg_rewards),
            f"{sign}{val:.3f}",
            ha="center", va="bottom", fontsize=11,
        )
    fig.tight_layout()
    path = os.path.join(output_dir, "reward_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] Saved: {path}")


def plot_learning_curve(reward_list: list, agent_name: str, colour: str, output_dir: str, window: int = 20):
    import matplotlib.pyplot as plt
    rew = np.array(reward_list)
    if len(rew) == 0:
        return
    x = np.arange(len(rew))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(x, rew, alpha=0.3, color=colour, linewidth=0.8, label="Raw")
    if len(rew) >= window:
        avg = np.convolve(rew, np.ones(window) / window, mode="valid")
        ax.plot(np.arange(window - 1, len(rew)), avg, color=colour, linewidth=2, label=f"Rolling avg ({window})")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xlabel("Match", fontsize=12)
    ax.set_ylabel("Reward", fontsize=12)
    ax.set_title(f"{agent_name} — Learning Curve (Partial Obs)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    fig.tight_layout()
    safe_name = agent_name.lower().replace(" ", "_").replace("-", "_")
    path = os.path.join(output_dir, f"learning_curve_{safe_name}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] Saved: {path}")


def run(input_dir: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(input_dir, "metrics.json")
    if not os.path.exists(json_path):
        print(f"[Plot] ERROR: metrics.json not found at {json_path}")
        print("       Run evaluation/evaluate.py first.")
        return

    with open(json_path) as f:
        metric_dict = json.load(f)

    print(f"[Plot] Generating plots from: {json_path}")
    print(f"[Plot] Agents found: {list(metric_dict.keys())}")

    plot_win_rate(metric_dict, output_dir)
    plot_avg_place(metric_dict, output_dir)
    plot_position_distribution(metric_dict, output_dir)
    plot_avg_reward(metric_dict, output_dir)

    # Optional: learning curves from training results
    for agent_label, folder, colour in [
        ("DQN-MLP", "results/mlp", "#4C72B0"),
        ("DRQN-LSTM", "results/lstm", "#DD8452"),
    ]:
        log_path = os.path.join(_ROOT, folder, "rewards_log.json")
        if os.path.exists(log_path):
            with open(log_path) as f:
                rewards = json.load(f)
            plot_learning_curve(rewards, agent_label, colour, output_dir)

    print("\n[Plot] All plots saved to:", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot comparison results")
    parser.add_argument("--input", type=str, default="results/evaluation",
                        help="Directory containing metrics.json (default: results/evaluation)")
    parser.add_argument("--output", type=str, default="results/evaluation",
                        help="Output directory for plots (default: results/evaluation)")
    args = parser.parse_args()
    run(args.input, args.output)
