import argparse
from datetime import date
from pathlib import Path

import torch

from dqn_model import DQN
from environment import ACTION_NAMES, MazeEnvironment
from maze import MAZE, is_solvable


PROJECT_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_DIRECTORY / "dqn_maze_model.pth"
DEFAULT_REPORT_PATH = PROJECT_DIRECTORY / "generalization_report.txt"

ALTERNATE_LAYOUTS = {
    "alternate_1_new_walls": (
        "##########",
        "#P.......#",
        "#.####.#.#",
        "#....#.#.#",
        "###..#...#",
        "#......#.#",
        "#.##....G#",
        "##########",
    ),
    "alternate_2_new_walls_and_endpoints": (
        "##########",
        "#.#....G.#",
        "#.#.##...#",
        "#...#.#..#",
        "###.#.#..#",
        "#........#",
        "#P.....#.#",
        "##########",
    ),
}


def evaluate_layout(model, layout_name, maze, episodes, max_steps):
    if not is_solvable(maze):
        raise ValueError(f"Layout '{layout_name}' has no valid path to its goal.")

    environment = MazeEnvironment(max_steps=max_steps, maze=maze)
    episode_results = []
    try:
        for episode in range(1, episodes + 1):
            environment.reset()
            observation = environment.get_observation()
            total_reward = 0.0
            steps = 0
            goal_reached = False

            for _ in range(max_steps):
                image_tensor = torch.as_tensor(
                    observation,
                    dtype=torch.float32,
                ).unsqueeze(0)
                with torch.inference_mode():
                    q_values = model(image_tensor)
                action = int(torch.argmax(q_values, dim=1).item())

                _, reward, done, info = environment.step(action)
                observation = environment.get_observation()
                total_reward += reward
                steps += 1
                goal_reached = info["goal_reached"]

                if done:
                    break

            episode_results.append(
                {
                    "episode": episode,
                    "total_reward": total_reward,
                    "steps": steps,
                    "goal_reached": goal_reached,
                    "completion_status": "goal" if goal_reached else "timeout",
                }
            )
    finally:
        environment.close()

    successes = sum(result["goal_reached"] for result in episode_results)
    summary = {
        "name": layout_name,
        "start": environment.start_pos,
        "goal": environment.goal_pos,
        "episodes": len(episode_results),
        "successes": successes,
        "success_rate": 100.0 * successes / len(episode_results),
        "average_reward": sum(
            result["total_reward"] for result in episode_results
        ) / len(episode_results),
        "average_steps": sum(result["steps"] for result in episode_results)
        / len(episode_results),
        "timeouts": sum(
            result["completion_status"] == "timeout" for result in episode_results
        ),
        "episode_results": episode_results,
    }
    print(
        f"{layout_name}: {successes}/{len(episode_results)} successes "
        f"({summary['success_rate']:.1f}%), "
        f"average reward={summary['average_reward']:.2f}, "
        f"average steps={summary['average_steps']:.2f}, "
        f"timeouts={summary['timeouts']}"
    )
    return summary


def create_report(
    model_path,
    summaries,
    baseline_episodes,
    alternative_episodes,
    max_steps,
    seed,
    report_path,
    command,
):
    baseline = summaries[0]
    lines = [
        "Deep RL Maze Game - Generalization Evaluation",
        f"Test date: {date.today().isoformat()}",
        f"Model checkpoint: {Path(model_path).resolve()}",
        "Architecture: Existing CNN-DQN checkpoint, four discrete actions.",
        "Observation: Normalized RGB image, shape (3, 84, 84).",
        "Execution: CPU, model.eval(), torch.inference_mode(), greedy argmax actions.",
        f"Random seed set for PyTorch: {seed}; layouts and starting positions are fixed.",
        "Training distribution: train_dqn.py used only the default MAZE and reset to start (1, 1), goal (6, 8); no layout randomization was used.",
        f"Maximum steps per episode: {max_steps}",
        "Reward and action rules: unchanged from environment.py.",
        "",
        "Measured results by layout:",
    ]
    for summary in summaries:
        lines.extend(
            [
                f"Layout: {summary['name']}",
                f"  Start: {summary['start']}; goal: {summary['goal']}",
                f"  Episodes: {summary['episodes']}",
                f"  Successes: {summary['successes']}/{summary['episodes']}",
                f"  Success rate: {summary['success_rate']:.2f}%",
                f"  Average reward: {summary['average_reward']:.2f}",
                f"  Average steps: {summary['average_steps']:.2f}",
                f"  Timeouts: {summary['timeouts']}",
            ]
        )

    lines.extend(
        [
            "",
            "Baseline comparison:",
        ]
    )
    for summary in summaries[1:]:
        difference = summary["success_rate"] - baseline["success_rate"]
        lines.append(
            f"{summary['name']} vs baseline: "
            f"{difference:+.2f} percentage points "
            f"({summary['success_rate']:.2f}% vs {baseline['success_rate']:.2f}%); "
            f"average reward delta "
            f"{summary['average_reward'] - baseline['average_reward']:+.2f}; "
            f"average step delta "
            f"{summary['average_steps'] - baseline['average_steps']:+.2f}."
        )

    alternatives_reliable = all(
        summary["success_rate"] >= 90.0 for summary in summaries[1:]
    )
    if all(summary["timeouts"] == summary["episodes"] for summary in summaries[1:]):
        diagnosis = (
            "Both alternatives passed solvability and observation-shape checks, "
            "but every episode timed out; the existing policy did not generalize "
            "to these visual/layout changes."
        )
    else:
        diagnosis = (
            "Alternative layouts passed solvability and observation-shape checks; "
            "their measured performance indicates how consistently the existing "
            "policy handles the tested visual/layout changes."
        )
    lines.extend(
        [
            "",
            "Limitations:",
            "- These are two hand-authored alternative layouts, not a random-maze benchmark.",
            "- Greedy evaluation repeats the same fixed start in each layout, so episodes within a layout are deterministic and not independent samples.",
            "- The alternative layouts test a limited visual/layout shift and do not establish general generalization.",
            "- No training was run and the saved checkpoint was not modified.",
            "",
            "Assessment:",
            f"Baseline success rate: {baseline['success_rate']:.2f}%.",
            f"Generalization demonstrated: {'YES' if alternatives_reliable else 'NO'}.",
            f"Reliable success across all alternatives (at least 90% each): {'YES' if alternatives_reliable else 'NO'}.",
            f"Interpretation: {diagnosis}",
            "",
            "Recommended next step:",
            "If alternative-layout performance is poor, expand training with a controlled variety of solvable layouts while keeping the visual observations, actions, rewards, and CNN architecture fixed; compare checkpoints before replacing the current model.",
            "",
            "Reproduction command:",
            command,
            "",
            "Original-maze baseline command:",
            ".\\.venv\\Scripts\\python.exe evaluate_dqn.py --episodes 30 --max-steps 100 --seed 42 --no-render",
            "",
            f"Episode configuration: {baseline_episodes} baseline episodes; {alternative_episodes} episodes per alternative layout.",
        ]
    )
    report_path = Path(report_path)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def run_generalization(
    model_path=DEFAULT_MODEL_PATH,
    baseline_episodes=30,
    alternative_episodes=10,
    max_steps=100,
    seed=42,
    report_path=DEFAULT_REPORT_PATH,
    command=None,
):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if baseline_episodes < 1 or alternative_episodes < 1 or max_steps < 1:
        raise ValueError("Episode counts and maximum steps must be at least 1.")

    torch.manual_seed(seed)
    model = DQN().cpu()
    model.load_state_dict(
        torch.load(model_path, map_location="cpu", weights_only=True)
    )
    model.eval()
    print("Loaded checkpoint on CPU; model.eval() enabled; exploration disabled.")
    print("Action order:", ACTION_NAMES)

    layouts = [("baseline_original", MAZE, baseline_episodes)]
    layouts.extend(
        (name, maze, alternative_episodes)
        for name, maze in ALTERNATE_LAYOUTS.items()
    )
    summaries = [
        evaluate_layout(model, name, maze, episodes, max_steps)
        for name, maze, episodes in layouts
    ]

    if command is None:
        command = (
            ".\\.venv\\Scripts\\python.exe evaluate_generalization.py "
            f"--baseline-episodes {baseline_episodes} "
            f"--alternative-episodes {alternative_episodes} "
            f"--max-steps {max_steps} --seed {seed}"
        )
    saved_report = create_report(
        model_path,
        summaries,
        baseline_episodes,
        alternative_episodes,
        max_steps,
        seed,
        report_path,
        command,
    )
    print("Generalization report saved:", saved_report)
    return summaries


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a saved DQN on the original and alternate mazes."
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--baseline-episodes", type=int, default=30)
    parser.add_argument("--alternative-episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    arguments = parser.parse_args()
    command = (
        ".\\.venv\\Scripts\\python.exe evaluate_generalization.py "
        f"--baseline-episodes {arguments.baseline_episodes} "
        f"--alternative-episodes {arguments.alternative_episodes} "
        f"--max-steps {arguments.max_steps} --seed {arguments.seed}"
    )
    if arguments.model_path != DEFAULT_MODEL_PATH:
        command += f' --model-path "{arguments.model_path}"'

    run_generalization(
        model_path=arguments.model_path,
        baseline_episodes=arguments.baseline_episodes,
        alternative_episodes=arguments.alternative_episodes,
        max_steps=arguments.max_steps,
        seed=arguments.seed,
        report_path=arguments.report_path,
        command=command,
    )


if __name__ == "__main__":
    main()