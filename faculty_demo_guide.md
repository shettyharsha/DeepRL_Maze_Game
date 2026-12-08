# Faculty Demonstration Guide

## Short introduction

This project trains a Deep Q-Network agent to move through a small 2D maze. The agent sees a rendered image of the maze and chooses one of four moves. It does not receive the player's or goal's coordinates as model input.

## Problem and objective

The problem is to reach the goal without repeatedly hitting walls or running out of steps. The objective is to learn a policy that maps each visual observation to a useful movement.

## System workflow

1. Pygame draws the maze, player, and goal.
2. The environment converts the view to a normalized RGB image with shape `(3, 84, 84)`.
3. The CNN extracts visual features from the image.
4. The DQN estimates a Q-value for UP, DOWN, LEFT, and RIGHT.
5. During training, the agent explores and learns from rewards and stored transitions. During evaluation and this demo, exploration is disabled and the highest-valued action is selected.
6. The environment applies the move, calculates the reward, and displays the new state.

## Beginner-friendly concepts

- **CNN:** A convolutional neural network looks for useful patterns in the image, such as where paths, walls, player, and goal appear. It converts pixels into a feature vector for the decision network.
- **DQN:** A Deep Q-Network estimates the future return of each possible action. The largest Q-value is selected in greedy evaluation. Q-values are estimates, not probabilities.
- **Reward:** The agent gets `+10.0` for reaching the goal, `-0.1` for a legal movement step, and `-0.5` for hitting a wall. Reaching the time limit adds `-1.0` to the last step reward.
- **Replay buffer:** It stores earlier image/action/reward/next-image examples. Training samples from this memory so updates can learn from more than only the newest move.
- **Epsilon-greedy exploration:** In training, epsilon is the probability of choosing a random action. Epsilon starts at `1.0` and decreases during training. Evaluation and the demo use greedy actions (`epsilon = 0` behavior), so actions come from the trained network.

During training only, the script also subtracts `0.25` from replay rewards for repeated visual states. That extra penalty is not used in evaluation.

## Run it in VS Code

1. Open the `DeepRL_Maze_Game` folder in VS Code.
2. Open the integrated PowerShell terminal in that folder.
3. Use the existing environment and run:

   ```powershell
   .\.venv\Scripts\python.exe run_demo.py
   ```

4. Watch the player follow the trained policy. The window shows the episode, current step, selected action, and whether the goal or time limit was reached.
5. Close the window with Escape or the window close button.

The demo only loads a checkpoint and runs inference. It does not start training or overwrite reports, graphs, CSV data, or the checkpoint. If the checkpoint is missing or incompatible, it reports an error rather than substituting random actions.

## Evaluation commands

Measure the original-maze policy without rendering and without replacing the saved report:

```powershell
.\.venv\Scripts\python.exe evaluate_dqn.py --episodes 30 --max-steps 100 --seed 42 --no-render --no-report
```

Recheck generalization while writing to a new report path:

```powershell
.\.venv\Scripts\python.exe evaluate_generalization.py --baseline-episodes 30 --alternative-episodes 10 --max-steps 100 --seed 42 --report-path .\generalization_rerun.txt
```

## Results and graphs to show

- `training_rewards.png` and `training_results.png`: rewards improved on the training maze over the 300 recorded episodes.
- `epsilon_curve.png`: exploration probability decreased during training, ending near `0.222`.
- `training_metrics.csv`: per-episode training record; 267 of 300 training episodes reached the goal (89%).
- `evaluation_report.txt`: the saved 30-episode original-maze evaluation.
- `generalization_report.txt`: results for the baseline and two alternative layouts.

Measured greedy results: the original maze succeeded in 30/30 episodes (100%), averaging reward `8.90` and 12 steps, with no timeouts. Both tested alternative layouts had 0/10 successes and 10 timeouts each. The agent performs well on its fixed training maze, but these results do not demonstrate generalization.

## Likely faculty questions

**Does the agent see the maze coordinates?**  
No. The environment uses coordinates internally to update and draw the maze, but the DQN input is the rendered image.

**What does a Q-value mean?**  
It is the network's estimate of future reward for taking one action from the current image. It is not a confidence percentage.

**Why use a replay buffer?**  
It reuses past transitions during training, which helps avoid learning only from the latest move.

**Did the agent learn successfully?**  
It reaches the goal reliably on the original fixed maze in the measured greedy evaluation. It failed on both tested alternatives, so broad generalization has not been demonstrated.

**Are the 30 evaluations independent?**  
No. They use the same maze, same start, and deterministic greedy policy, so they repeat the same trajectory. They confirm repeatability on this setup, not performance across randomized conditions.

**What would you improve next?**  
Train with a controlled selection of solvable maze layouts, then compare a new checkpoint with the existing one on held-out layouts. Preserve the current checkpoint until that comparison is measured.

## Current limitations

- Training used only the original maze and its fixed start and goal.
- Both hand-authored alternative layouts timed out under greedy evaluation.
- The two alternatives are not enough to claim broad generalization.
- The project uses a small prototype environment; its results should not be generalized to larger or real-world navigation tasks.