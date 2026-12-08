import argparse
from pathlib import Path

from evaluate_dqn import DEFAULT_MODEL_PATH, MAX_STEPS_PER_EPISODE, evaluate_dqn


def main():
    parser = argparse.ArgumentParser(
        description="Run the trained DQN maze demonstration without starting training."
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS_PER_EPISODE)
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()

    if not arguments.model_path.is_file():
        print(
            f"Checkpoint not found: {arguments.model_path}. "
            "Run training first or provide the correct path with --model-path."
        )
        return 1

    try:
        results = evaluate_dqn(
            model_path=arguments.model_path,
            episodes=1,
            max_steps_per_episode=arguments.max_steps,
            render=True,
            seed=arguments.seed,
            report_path=None,
            hold_window=True,
        )
    except Exception as error:
        print(f"Could not run the DQN demonstration: {error}")
        print(
            "Check that the checkpoint is a compatible DQN state dict and that "
            "the project's virtual environment dependencies are available."
        )
        return 1

    if not results:
        print("Demonstration closed before the episode completed.")
        return 0

    result = results[0]
    if result["goal_reached"]:
        print(
            f"Demonstration result: SUCCESS in {result['steps']} steps "
            f"(reward {result['total_reward']:.2f})."
        )
    else:
        print(
            f"Demonstration result: FAILED after {result['steps']} steps "
            f"(reward {result['total_reward']:.2f})."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())