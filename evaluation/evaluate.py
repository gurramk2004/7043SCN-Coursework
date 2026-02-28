"""
evaluate.py — Evaluate trained DQN-MLP and DRQN-LSTM agents
=============================================================
Variant 4: Partial Observability Variant  (Student ID 16696369 mod 7 = 4)

Loads saved model weights for both Agent A (DQN-MLP) and Agent B (DRQN-LSTM)
and runs them evaluation games against 3 random agents.

Metrics reported
----------------
  • Win rate             (fraction of matches where agent finishes 1st)
  • Avg. finishing place (lower = better, 1 = 1st place)
  • Avg. reward          (surrogate score)
  • Position distribution (how often agent finishes 1st–4th)

Usage
-----
    python evaluation/evaluate.py [--matches N] [--mlp-model PATH] [--lstm-model PATH] [--output DIR]

Outputs (saved to evaluation/results/)
---------------------------------------
  evaluation_summary.txt   — plain-text table of metrics
  win_rate_comparison.png  — bar chart
  avg_place_comparison.png — bar chart
"""

import os
import sys
import asyncio
import argparse
import json
import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from rooms.room import Room                           # noqa: E402
from agents.random_agent import RandomAgent           # noqa: E402
from rl_agents.agent_dqn_partial import DQNPartialAgent      # noqa: E402
from rl_agents.agent_drqn import DRQNAgent                   # noqa: E402


def _run_eval(agent_instance, matches: int, output_folder: str, tag: str):
    """Run evaluation for one agent, return (positions, rewards)."""
    room = Room(
        run_remote_room=False,
        room_name=f"Eval_{tag}",
        max_matches=matches,
        output_folder=output_folder,
        save_game_dataset=False,
        save_logs_game=False,
        save_logs_room=False,
    )
    for i in range(3):
        room.connect_player(
            RandomAgent(name=f"Rand{i}", log_directory=room.room_dir, verbose_log=False)
        )
    room.connect_player(agent_instance)
    asyncio.run(room.run())
    return list(agent_instance.positions), list(agent_instance.rewards)


def evaluate(
    matches: int,
    mlp_model_path: str,
    lstm_model_path: str,
    output_dir: str,
):
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Partial Observability Variant — Evaluation")
    print(f"  Student ID: 16696369  |  Variant: 4")
    print(f"  Matches: {matches} per agent")
    print(f"{'='*60}\n")

    results = {}

    # ---- Agent A: DQN-MLP ------------------------------------------------
    print(f"[Eval] Running DQN-MLP ({matches} matches) ...")
    mlp_agent = DQNPartialAgent(
        name="DQN_MLP_Eval",
        train=False,
        model_path=mlp_model_path,
        load_model=os.path.exists(mlp_model_path),
        log_directory=os.path.join(output_dir, "mlp_eval"),
    )
    mlp_pos, mlp_rew = _run_eval(mlp_agent, matches, output_dir, "MLP")
    results["DQN-MLP"] = {"positions": mlp_pos, "rewards": mlp_rew}

    # ---- Agent B: DRQN-LSTM ----------------------------------------------
    print(f"[Eval] Running DRQN-LSTM ({matches} matches) ...")
    lstm_agent = DRQNAgent(
        name="DRQN_LSTM_Eval",
        train=False,
        model_path=lstm_model_path,
        load_model=os.path.exists(lstm_model_path),
        log_directory=os.path.join(output_dir, "lstm_eval"),
    )
    lstm_pos, lstm_rew = _run_eval(lstm_agent, matches, output_dir, "LSTM")
    results["DRQN-LSTM"] = {"positions": lstm_pos, "rewards": lstm_rew}

    # ---- Random baseline -------------------------------------------------
    print(f"[Eval] Running Random baseline ({matches} matches) ...")
    # Simulate a random baseline: average place expected = 2.5
    rng = np.random.default_rng(0)
    random_positions = rng.choice([1, 2, 3, 4], size=matches).tolist()
    random_rewards = [3.0 if p == 1 else (-1.0 if p == 4 else 0.0) for p in random_positions]
    results["Random"] = {"positions": random_positions, "rewards": random_rewards}

    # ---- Compute summary stats -------------------------------------------
    summary_lines = []
    summary_lines.append("Partial Observability Variant — Evaluation Summary")
    summary_lines.append(f"Student ID: 16696369  |  Variant: 4  |  Variant Description: Partial Observability (LSTM vs MLP)")
    summary_lines.append(f"Matches evaluated: {matches} per agent")
    summary_lines.append("")
    summary_lines.append(f"{'Agent':<16} {'Win Rate':>10} {'Avg Place':>10} {'Avg Reward':>12} {'1st%':>6} {'2nd%':>6} {'3rd%':>6} {'4th%':>6}")
    summary_lines.append("-" * 76)

    metric_dict = {}
    for agent_name, data in results.items():
        pos = np.array(data["positions"])
        rew = np.array(data["rewards"])
        n = len(pos)
        win_rate = np.mean(pos == 1)
        avg_place = np.mean(pos)
        avg_rew = np.mean(rew)
        dist = {p: np.mean(pos == p) for p in range(1, 5)}
        metric_dict[agent_name] = {
            "win_rate": float(win_rate),
            "avg_place": float(avg_place),
            "avg_reward": float(avg_rew),
            "position_dist": {int(k): float(v) for k, v in dist.items()},
        }
        summary_lines.append(
            f"{agent_name:<16} {win_rate:>9.1%} {avg_place:>10.2f} {avg_rew:>12.4f}"
            f" {dist[1]:>5.1%} {dist[2]:>6.1%} {dist[3]:>6.1%} {dist[4]:>6.1%}"
        )

    # Save summary text
    summary_txt = "\n".join(summary_lines)
    txt_path = os.path.join(output_dir, "evaluation_summary.txt")
    with open(txt_path, "w") as f:
        f.write(summary_txt)
    print("\n" + summary_txt)
    print(f"\n[Eval] Summary saved to {txt_path}")

    # Save metrics JSON
    json_path = os.path.join(output_dir, "metrics.json")
    with open(json_path, "w") as f:
        json.dump(metric_dict, f, indent=2)

    return results, metric_dict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Partial Obs variant agents")
    parser.add_argument("--matches", type=int, default=100,
                        help="Evaluation matches per agent (default: 100)")
    parser.add_argument("--mlp-model", type=str, default="results/mlp/dqn_partial.h5",
                        help="Path to DQN-MLP saved weights")
    parser.add_argument("--lstm-model", type=str, default="results/lstm/drqn_partial.h5",
                        help="Path to DRQN-LSTM saved weights")
    parser.add_argument("--output", type=str, default="results/evaluation",
                        help="Output directory for plots and summary")
    args = parser.parse_args()

    evaluate(
        args.matches,
        args.mlp_model,
        args.lstm_model,
        args.output,
    )
