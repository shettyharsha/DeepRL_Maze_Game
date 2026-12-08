import argparse
import csv
from pathlib import Path
import random
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from dqn_model import DQN
from environment import ACTION_NAMES, MazeEnvironment
from replay_buffer import ReplayBuffer


PROJECT_DIRECTORY = Path(__file__).resolve().parent
NUM_EPISODES = 300
MAX_STEPS_PER_EPISODE = 100
REPLAY_CAPACITY = 10_000
BATCH_SIZE = 32
MIN_REPLAY_SIZE = 500
TRAIN_EVERY_STEPS = 4
TARGET_UPDATE_INTERVAL = 1_000
GAMMA = 0.99
LEARNING_RATE = 0.0001
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995
VISUAL_REVISIT_PENALTY = 0.25
PRINT_INTERVAL = 10
ACTION_COUNT = len(ACTION_NAMES)


def select_action(observation, policy_net, epsilon, device):
    """Choose a random action while exploring, otherwise choose the best Q-value."""
    if random.random() < epsilon:
        return random.randrange(ACTION_COUNT)

    image_tensor = torch.as_tensor(
        observation,
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)
    with torch.no_grad():
        q_values = policy_net(image_tensor)
    return int(torch.argmax(q_values, dim=1).item())


def optimize_policy(policy_net, target_net, replay_buffer, optimizer, loss_function,
                    batch_size, device, gamma=GAMMA):
    states, actions, rewards, next_states, dones = replay_buffer.sample(
        batch_size, device
    )

    selected_q_values = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

    # The target network keeps the Bellman target stable between periodic updates.
    with torch.no_grad():
        next_q_values = target_net(next_states).max(dim=1).values
        bellman_targets = rewards + gamma * next_q_values * (1.0 - dones)

    loss = loss_function(selected_q_values, bellman_targets)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss.item()


def save_training_plots(rewards, epsilons, output_directory):
    episode_numbers = range(1, len(rewards) + 1)

    figure, axis = plt.subplots()
    axis.plot(episode_numbers, rewards)
    axis.set_xlabel("Episode")
    axis.set_ylabel("Episode reward")
    axis.set_title("DQN Maze Training Rewards")
    figure.tight_layout()
    figure.savefig(output_directory / "training_rewards.png")
    plt.close(figure)

    figure, axis = plt.subplots()
    axis.plot(episode_numbers, epsilons)
    axis.set_xlabel("Episode")
    axis.set_ylabel("Epsilon")
    axis.set_title("Epsilon During Training")
    figure.tight_layout()
    figure.savefig(output_directory / "epsilon_curve.png")
    plt.close(figure)

    moving_average_rewards = []
    for index in range(len(rewards)):
        window_start = max(0, index - 9)
        window = rewards[window_start : index + 1]
        moving_average_rewards.append(sum(window) / len(window))

    figure, axis = plt.subplots()
    axis.plot(episode_numbers, rewards, alpha=0.5, label="Episode reward")
    axis.plot(
        episode_numbers,
        moving_average_rewards,
        label="10-episode moving average",
    )
    axis.set_xlabel("Episode")
    axis.set_ylabel("Reward")
    axis.set_title("DQN Maze Training Results")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_directory / "training_results.png")
    plt.close(figure)


def train_dqn(
    num_episodes=NUM_EPISODES,
    max_steps_per_episode=MAX_STEPS_PER_EPISODE,
    batch_size=BATCH_SIZE,
    warmup_transitions=MIN_REPLAY_SIZE,
    buffer_capacity=REPLAY_CAPACITY,
    train_every_steps=TRAIN_EVERY_STEPS,
    target_update_interval=TARGET_UPDATE_INTERVAL,
    output_directory=PROJECT_DIRECTORY,
    learning_rate=LEARNING_RATE,
    gamma=GAMMA,
    epsilon_start=EPSILON_START,
    epsilon_min=EPSILON_MIN,
    epsilon_decay=EPSILON_DECAY,
):
    if num_episodes < 1 or max_steps_per_episode < 1:
        raise ValueError("Episode count and maximum steps must be at least 1.")
    if batch_size < 1 or warmup_transitions < batch_size:
        raise ValueError("Warmup transitions must be at least the batch size.")
    if buffer_capacity < warmup_transitions:
        raise ValueError("Buffer capacity must be at least the warmup size.")
    if train_every_steps < 1 or target_update_interval < 1:
        raise ValueError("Update intervals must be at least 1.")
    if learning_rate <= 0.0 or not 0.0 <= gamma <= 1.0:
        raise ValueError("Learning rate must be positive and gamma must be in [0, 1].")
    if not 0.0 <= epsilon_min <= epsilon_start <= 1.0:
        raise ValueError("Epsilons must satisfy 0 <= minimum <= start <= 1.")
    if not 0.0 < epsilon_decay <= 1.0:
        raise ValueError("Epsilon decay must be in (0, 1].")

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", "CUDA" if device.type == "cuda" else "CPU")

    environment = MazeEnvironment(max_steps=max_steps_per_episode)
    try:
        policy_net = DQN().to(device)
        target_net = DQN().to(device)
        target_net.load_state_dict(policy_net.state_dict())
        target_net.eval()

        replay_buffer = ReplayBuffer(buffer_capacity)
        optimizer = optim.Adam(policy_net.parameters(), lr=learning_rate)
        loss_function = nn.SmoothL1Loss()

        epsilon = epsilon_start
        environment_steps = 0
        optimizer_steps = 0
        target_updates = 0
        episode_rewards = []
        episode_lengths = []
        episode_successes = []
        epsilon_history = []
        loss_history = []
        episode_mean_losses = []

        for episode in range(1, num_episodes + 1):
            environment.reset()
            observation = environment.get_observation()
            episode_reward = 0.0
            episode_steps = 0
            goal_reached = False
            episode_losses = []
            visited_observations = {observation.tobytes()}

            for _ in range(max_steps_per_episode):
                action = select_action(observation, policy_net, epsilon, device)
                if action not in ACTION_NAMES:
                    raise RuntimeError("The selected action is outside the action space.")

                _, reward, done, info = environment.step(action)
                goal_reached = info["goal_reached"]
                next_observation = environment.get_observation()

                # Penalize repeated visual states to discourage oscillating loops.
                replay_reward = reward
                observation_key = next_observation.tobytes()
                if not goal_reached and observation_key in visited_observations:
                    replay_reward -= VISUAL_REVISIT_PENALTY
                visited_observations.add(observation_key)

                replay_buffer.push(
                    observation,
                    action,
                    replay_reward,
                    next_observation,
                    done,
                )

                observation = next_observation
                episode_reward += reward
                episode_steps += 1
                environment_steps += 1

                if (
                    len(replay_buffer) >= warmup_transitions
                    and environment_steps % train_every_steps == 0
                ):
                    loss_value = optimize_policy(
                        policy_net,
                        target_net,
                        replay_buffer,
                        optimizer,
                        loss_function,
                        batch_size,
                        device,
                        gamma,
                    )
                    episode_losses.append(loss_value)
                    loss_history.append(loss_value)
                    optimizer_steps += 1

                    if optimizer_steps % target_update_interval == 0:
                        target_net.load_state_dict(policy_net.state_dict())
                        target_updates += 1

                if done:
                    break

            epsilon = max(epsilon_min, epsilon * epsilon_decay)
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_steps)
            episode_successes.append(goal_reached)
            epsilon_history.append(epsilon)
            episode_mean_losses.append(
                sum(episode_losses) / len(episode_losses) if episode_losses else None
            )

            if episode == 1 or episode % PRINT_INTERVAL == 0 or episode == num_episodes:
                mean_loss = (
                    f"{sum(episode_losses) / len(episode_losses):.4f}"
                    if episode_losses
                    else "not started"
                )
                print(
                    f"Episode: {episode}/{num_episodes} | "
                    f"Reward: {episode_reward:.2f} | "
                    f"Steps: {episode_steps} | "
                    f"Goal reached: {'YES' if goal_reached else 'NO'} | "
                    f"Epsilon: {epsilon:.3f} | Loss: {mean_loss}"
                )

        model_path = output_directory / "dqn_maze_model.pth"
        metrics_path = output_directory / "training_metrics.csv"
        with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
            writer = csv.writer(metrics_file)
            writer.writerow(
                ["episode", "total_reward", "steps", "epsilon", "goal_reached", "mean_loss"]
            )
            for episode, values in enumerate(
                zip(
                    episode_rewards,
                    episode_lengths,
                    epsilon_history,
                    episode_successes,
                    episode_mean_losses,
                ),
                start=1,
            ):
                reward, steps, episode_epsilon, goal_reached, mean_loss = values
                writer.writerow(
                    [episode, reward, steps, episode_epsilon, goal_reached,
                     "" if mean_loss is None else mean_loss]
                )

        torch.save(policy_net.state_dict(), model_path)
        save_training_plots(episode_rewards, epsilon_history, output_directory)

        successful_episodes = sum(episode_successes)
        success_rate = 100.0 * successful_episodes / num_episodes
        print("\nTRAINING COMPLETE")
        print("-----------------")
        print("Episodes:", num_episodes)
        print("Average reward:", f"{sum(episode_rewards) / num_episodes:.2f}")
        print("Best reward:", f"{max(episode_rewards):.2f}")
        print("Final reward:", f"{episode_rewards[-1]:.2f}")
        print("Average episode length:", f"{sum(episode_lengths) / num_episodes:.2f}")
        print("Successful episodes:", successful_episodes)
        print("Success rate:", f"{success_rate:.1f}%")
        print("Final epsilon:", f"{epsilon:.3f}")
        print("Replay buffer transitions:", len(replay_buffer))
        print("Optimizer updates:", optimizer_steps)
        print("Target network updates:", target_updates)
        print("Model saved:", model_path)
        print("Metrics saved:", metrics_path)
        return {
            "model_path": model_path,
            "metrics_path": metrics_path,
            "optimizer_steps": optimizer_steps,
            "target_updates": target_updates,
            "replay_buffer_size": len(replay_buffer),
            "episode_rewards": episode_rewards,
            "episode_lengths": episode_lengths,
            "episode_successes": episode_successes,
            "epsilon_history": epsilon_history,
            "loss_history": loss_history,
            "episode_mean_losses": episode_mean_losses,
        }
    finally:
        environment.close()


def run_smoke_test():
    # Use a tiny episode and warmup here only to exercise one real optimizer update.
    with tempfile.TemporaryDirectory(prefix="maze_dqn_smoke_") as temporary_directory:
        results = train_dqn(
            num_episodes=1,
            max_steps_per_episode=4,
            batch_size=4,
            warmup_transitions=4,
            buffer_capacity=16,
            train_every_steps=1,
            target_update_interval=1,
            output_directory=temporary_directory,
        )
        assert results["optimizer_steps"] == 1
        assert results["model_path"].is_file()
        assert results["metrics_path"].is_file()
        assert results["metrics_path"].read_text(encoding="utf-8").count("\n") == 2
        assert (Path(temporary_directory) / "training_rewards.png").is_file()
        assert (Path(temporary_directory) / "epsilon_curve.png").is_file()
        assert (Path(temporary_directory) / "training_results.png").is_file()
        print("Training smoke test: PASS (one replay-buffer update)")


def main():
    parser = argparse.ArgumentParser(description="Train the DQN maze agent.")
    parser.add_argument("--episodes", type=int, default=NUM_EPISODES)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS_PER_EPISODE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--buffer-capacity", type=int, default=REPLAY_CAPACITY)
    parser.add_argument("--warmup-transitions", type=int, default=MIN_REPLAY_SIZE)
    parser.add_argument("--train-every-steps", type=int, default=TRAIN_EVERY_STEPS)
    parser.add_argument("--target-update-interval", type=int, default=TARGET_UPDATE_INTERVAL)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--epsilon-start", type=float, default=EPSILON_START)
    parser.add_argument("--epsilon-min", type=float, default=EPSILON_MIN)
    parser.add_argument("--epsilon-decay", type=float, default=EPSILON_DECAY)
    parser.add_argument("--output-directory", type=Path, default=PROJECT_DIRECTORY)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one tiny episode and one optimizer update using temporary outputs.",
    )
    arguments = parser.parse_args()

    if arguments.smoke_test:
        run_smoke_test()
    else:
        train_dqn(
            num_episodes=arguments.episodes,
            max_steps_per_episode=arguments.max_steps,
            batch_size=arguments.batch_size,
            buffer_capacity=arguments.buffer_capacity,
            warmup_transitions=arguments.warmup_transitions,
            train_every_steps=arguments.train_every_steps,
            target_update_interval=arguments.target_update_interval,
            output_directory=arguments.output_directory,
            learning_rate=arguments.learning_rate,
            gamma=arguments.gamma,
            epsilon_start=arguments.epsilon_start,
            epsilon_min=arguments.epsilon_min,
            epsilon_decay=arguments.epsilon_decay,
        )


if __name__ == "__main__":
    main()