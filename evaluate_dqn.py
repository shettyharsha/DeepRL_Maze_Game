import argparse
from pathlib import Path
import random

import pygame
import torch

from dqn_model import DQN
from environment import ACTION_NAMES, MazeEnvironment
from maze import WINDOW_WIDTH


PROJECT_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_DIRECTORY / "dqn_maze_model.pth"
DEFAULT_REPORT_PATH = PROJECT_DIRECTORY / "evaluation_report.txt"
EVALUATION_EPISODES = 5
MAX_STEPS_PER_EPISODE = 100
RENDER_FPS = 15


def draw_demo_status(
    environment,
    font,
    episode,
    total_episodes,
    step,
    max_steps,
    action_name,
    status,
):
    environment.render()
    screen = environment.screen
    pygame.draw.rect(screen, (18, 18, 24), (0, 0, WINDOW_WIDTH, 44))
    label = font.render(
        f"Episode {episode}/{total_episodes} | Step {step}/{max_steps} | "
        f"Action: {action_name} | {status}",
        True,
        (255, 255, 255),
    )
    screen.blit(label, (12, 10))
    pygame.display.flip()


def save_evaluation_report(
    model_path,
    results,
    requested_episodes,
    max_steps_per_episode,
    seed,
    report_path,
    reproduction_command,
):
    if report_path is None:
        return None

    completed_episodes = len(results)
    successes = sum(result["goal_reached"] for result in results)
    success_rate = 100.0 * successes / completed_episodes if completed_episodes else 0.0
    average_reward = (
        sum(result["total_reward"] for result in results) / completed_episodes
        if completed_episodes
        else 0.0
    )
    average_steps = (
        sum(result["steps"] for result in results) / completed_episodes
        if completed_episodes
        else 0.0
    )
    reliable = completed_episodes > 0 and success_rate >= 90.0
    report_lines = [
        "Deep RL Maze Game - DQN Evaluation Report",
        "",
        "Project: Train a Deep RL Agent to Play a Simple 2D Maze Game with Visual Inputs",
        f"Model checkpoint: {Path(model_path).resolve()}",
        "Model: CNN visual feature extractor with four DQN action values (UP, DOWN, LEFT, RIGHT)",
        "Execution device: CPU",
        f"Requested evaluation episodes: {requested_episodes}",
        f"Completed evaluation episodes: {completed_episodes}",
        f"Successful episodes: {successes}/{completed_episodes}",
        f"Success rate: {success_rate:.2f}%",
        f"Average episode reward: {average_reward:.2f}",
        f"Average steps per episode: {average_steps:.2f}",
        f"Episodes ending at goal: {successes}",
        f"Episodes ending at time limit: {completed_episodes - successes}",
        f"Reliable on this fixed maze: {'YES' if reliable else 'NO'}",
        f"Seed set for PyTorch and Python random: {seed}",
        "Environment note: The maze and starting position are fixed; greedy evaluation has no random action selection.",
        "Training record: 300 episodes; 267 successful episodes (89.00%) in training_metrics.csv.",
        "",
        "Reproduction command:",
        reproduction_command,
        "",
        "Known limitations:",
        "- Evaluation uses one fixed maze and one fixed starting position, so it does not test generalization to new mazes.",
        "- Repeated greedy episodes are deterministic and are not independent randomized trials.",
        "- The reliability statement applies only to this maze and this checkpoint.",
        "",
        "Recommended next steps:",
        "- Demonstrate the policy with: .\\.venv\\Scripts\\python.exe evaluate_dqn.py --episodes 1 --seed 42 --no-report --hold-window",
        "- For broader validation, evaluate on several varied maze layouts after adding controlled environment randomization.",
    ]
    report_path = Path(report_path)
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return report_path


def evaluate_dqn(
    model_path=DEFAULT_MODEL_PATH,
    episodes=EVALUATION_EPISODES,
    max_steps_per_episode=MAX_STEPS_PER_EPISODE,
    render=True,
    seed=42,
    report_path=DEFAULT_REPORT_PATH,
    reproduction_command=None,
    hold_window=False,
):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Run train_dqn.py first."
        )
    if episodes < 1 or max_steps_per_episode < 1:
        raise ValueError("Episode count and maximum steps must be at least 1.")

    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")
    print("Device: CPU")
    print("Seed:", seed)

    model = DQN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    environment = MazeEnvironment(max_steps=max_steps_per_episode)
    clock = pygame.time.Clock()
    window_closed = False
    results = []
    if render:
        pygame.init()
    font = pygame.font.Font(None, 24) if render else None

    try:
        if render:
            draw_demo_status(
                environment,
                font,
                0,
                episodes,
                0,
                max_steps_per_episode,
                "--",
                "READY",
            )

        for episode in range(1, episodes + 1):
            environment.reset()
            observation = environment.get_observation()
            episode_reward = 0.0
            steps = 0
            goal_reached = False

            for _ in range(max_steps_per_episode):
                if render:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT or (
                            event.type == pygame.KEYDOWN
                            and event.key == pygame.K_ESCAPE
                        ):
                            window_closed = True
                            break
                    if window_closed:
                        break

                image_tensor = torch.as_tensor(
                    observation,
                    dtype=torch.float32,
                    device=device,
                ).unsqueeze(0)
                with torch.inference_mode():
                    q_values = model(image_tensor)
                action = int(torch.argmax(q_values, dim=1).item())

                _, reward, done, info = environment.step(action)
                observation = environment.get_observation()
                episode_reward += reward
                steps += 1
                goal_reached = info["goal_reached"]

                if render:
                    status = "GOAL REACHED" if goal_reached else (
                        "FAILED: TIME LIMIT" if done else "RUNNING"
                    )
                    draw_demo_status(
                        environment,
                        font,
                        episode,
                        episodes,
                        steps,
                        max_steps_per_episode,
                        ACTION_NAMES[action],
                        status,
                    )
                    clock.tick(RENDER_FPS)

                if done:
                    break

            if window_closed:
                break

            results.append(
                {
                    "episode": episode,
                    "total_reward": episode_reward,
                    "steps": steps,
                    "goal_reached": goal_reached,
                    "completion_status": "goal" if goal_reached else "time_limit",
                }
            )
            print(
                f"Episode {episode}/{episodes}: reward={episode_reward:.2f}, "
                f"steps={steps}, goal reached={'YES' if goal_reached else 'NO'}"
            )

        if results:
            successes = sum(result["goal_reached"] for result in results)
            success_rate = 100.0 * successes / len(results)
            average_reward = sum(result["total_reward"] for result in results) / len(results)
            average_steps = sum(result["steps"] for result in results) / len(results)
            print(
                f"Evaluation success rate: {successes}/{len(results)} "
                f"({success_rate:.1f}%)"
            )
            print(f"Average reward: {average_reward:.2f}")
            print(f"Average steps: {average_steps:.2f}")
        if reproduction_command is None:
            reproduction_command = (
                ".\\.venv\\Scripts\\python.exe evaluate_dqn.py "
                f"--episodes {episodes} --max-steps {max_steps_per_episode} "
                f"--seed {seed} --no-render"
            )
        saved_report = save_evaluation_report(
            model_path,
            results,
            episodes,
            max_steps_per_episode,
            seed,
            report_path,
            reproduction_command,
        )
        if saved_report is not None:
            print("Evaluation report saved:", saved_report)
        if render and hold_window and results and not window_closed:
            print("Evaluation finished. Close the Pygame window to exit.")
            while not window_closed:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN
                        and event.key == pygame.K_ESCAPE
                    ):
                        window_closed = True
                        break
                clock.tick(RENDER_FPS)
        return results
    finally:
        environment.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained maze DQN.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--episodes", type=int, default=EVALUATION_EPISODES)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS_PER_EPISODE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Do not write evaluation_report.txt (useful for a short visual demonstration).",
    )
    parser.add_argument(
        "--hold-window",
        action="store_true",
        help="Keep the final Pygame frame open until the window is closed.",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Run without opening the Pygame window.",
    )
    arguments = parser.parse_args()

    command = (
        f".\\.venv\\Scripts\\python.exe evaluate_dqn.py --episodes {arguments.episodes} "
        f"--max-steps {arguments.max_steps} --seed {arguments.seed}"
    )
    if arguments.no_render:
        command += " --no-render"
    if arguments.model_path != DEFAULT_MODEL_PATH:
        command += f' --model-path "{arguments.model_path}"'

    evaluate_dqn(
        model_path=arguments.model_path,
        episodes=arguments.episodes,
        max_steps_per_episode=arguments.max_steps,
        render=not arguments.no_render,
        seed=arguments.seed,
        report_path=None if arguments.no_report else arguments.report_path,
        reproduction_command=command,
        hold_window=arguments.hold_window,
    )


if __name__ == "__main__":
    main()