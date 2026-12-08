# Faculty Demonstration Script

## 1. Introduction

“My project is called *Train a Deep RL Agent to Play a Simple 2D Maze Game with Visual Inputs*. It uses a CNN and a Deep Q-Network to choose movements from an image of a Pygame maze.”

## 2. Problem

“The agent starts at a fixed cell and must reach the goal while avoiding walls. Its model receives a rendered image, not the player or goal coordinates.”

## 3. Architecture

```text
Pygame maze -> RGB image (3 x 84 x 84) -> CNN features (512 values)
            -> DQN head (256 hidden units, 4 Q-values)
            -> UP / DOWN / LEFT / RIGHT -> environment reward and next image
```

“The CNN extracts features from pixels. The DQN decision head scores four actions. Training updates both parts because the optimizer receives all parameters in the combined policy model.”

## 4. Key Ideas

- **Q-value:** an estimate of future reward for an action, not a probability.
- **Reward:** `+10.0` for the goal, `-0.1` for a legal step, `-0.5` for a wall hit, and an extra `-1.0` on the final step at the time limit.
- **Replay buffer:** stores earlier observations, actions, rewards, and next observations so training can learn from sampled past transitions.
- **Epsilon-greedy:** training sometimes chooses a random action; epsilon decreases over episodes. The demo is greedy and does not choose random actions.
- **Target network:** gives steadier next-state Q-values; training copies the policy weights to it every 1,000 optimizer updates.

## 5. Live Demonstration

In the VS Code PowerShell terminal, from the project directory, run:

```powershell
.\.venv\Scripts\python.exe run_demo.py
```

Say while it runs:

“The program loads the saved checkpoint on CPU. The window shows the maze and the selected action and step. The agent chooses the largest of its four Q-values. This is evaluation only; it does not start training.”

Expected with the current checkpoint: the agent reaches the goal in 12 steps with reward `8.90`, and the terminal prints `Demonstration result: SUCCESS`. Close the Pygame window with Escape or its close button.

## 6. Show Training and Evaluation Evidence

- Open `training_rewards.png` and `training_results.png`: rewards improve over the 300 training episodes.
- Open `epsilon_curve.png`: epsilon falls from `1.0` to about `0.222` during the saved run.
- Open `training_metrics.csv`: 267 of 300 training episodes reached the goal (`89%`).
- Open `evaluation_report.txt`: the original maze achieved 30/30 greedy successes, average reward `8.90`, average 12 steps, and no timeouts.
- Open `generalization_report.txt`: each alternate layout achieved 0/10 successes and had 10 timeouts.

To run baseline evaluation without replacing the saved report:

```powershell
.\.venv\Scripts\python.exe evaluate_dqn.py --episodes 30 --max-steps 100 --seed 42 --no-render --no-report
```

To repeat generalization evaluation while preserving the saved report:

```powershell
.\.venv\Scripts\python.exe evaluate_generalization.py --baseline-episodes 30 --alternative-episodes 10 --max-steps 100 --seed 42 --report-path .\generalization_rerun.txt
```

## 7. Discuss Results Honestly

“The policy reached the goal in all 30 measured baseline episodes, but those episodes use the same maze, start, and greedy policy, so they repeat a deterministic trajectory. It failed on both tested alternative layouts. Therefore, the result supports performance on the original maze, not general maze-solving ability.”

If asked why the alternatives failed: “The layouts were checked for a valid path and used the same image dimensions and reward/action rules. The checkpoint was trained only on the original maze, so the failures indicate poor performance under layout changes.”

## 8. Likely Questions

**What does the CNN do?**  
It turns the rendered maze pixels into visual features for the action-value network.

**What does the DQN output?**  
Four Q-values, one for each direction. The largest is selected during the demo.

**Does the DQN receive coordinates?**  
No. The environment uses coordinates internally, but the network receives the `(3, 84, 84)` image.

**Did the agent generalize?**  
Not in the tested alternatives: both had 0/10 successes.

**What would you improve?**  
Train using multiple solvable mazes, then evaluate on held-out layouts and compare the candidate checkpoint before replacing the saved one.

## 9. Conclusion

“This project demonstrates a visual CNN-DQN pipeline and a working trained policy for the original maze. The saved evaluation is strong for that fixed maze, while the alternative-layout results show that generalization remains future work.”