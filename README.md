# Train a Deep RL Agent to Play a Simple 2D Maze Game with Visual Inputs

## Overview

This beginner project trains a Deep Q-Network (DQN) agent to navigate a small 2D maze. The agent receives an image of the maze and chooses a movement. The saved model performs well on the original fixed maze, but it did not solve the two tested alternative layouts.

## Problem and Objectives

The agent starts at a player marker, avoids walls, and tries to reach a goal before the step limit.

- Render the maze as a visual observation.
- Extract image features with a convolutional neural network (CNN).
- Select UP, DOWN, LEFT, or RIGHT with a DQN.
- Learn from rewards and past transitions in a replay buffer.
- Measure the saved policy on the training maze and on alternate layouts.

## Technologies

- Python
- PyTorch
- Pygame CE
- NumPy
- Matplotlib

The existing Windows environment is `.venv`; no GPU is required. The project requirements are listed in `requirements.txt`.

## System Architecture

```text
Pygame draws the maze
        |
        v
Normalized RGB image: (3, 84, 84)
        |
        v
CNN extracts 512 visual features
        |
        v
DQN head: 256 hidden units -> 4 Q-values
        |
        v
Choose UP / DOWN / LEFT / RIGHT
        |
        v
Environment applies movement and returns reward + next image
        |
        +---- during training: save transition in replay buffer
```

### CNN Visual Feature Extraction

The environment draws walls, paths, player, and goal, then resizes and normalizes that RGB image to `(3, 84, 84)`. Three CNN convolution layers process the pixels and produce a 512-value feature vector. Player and goal coordinates are used internally by the environment, but they are not passed to the model as observations.

### DQN Action Selection

The DQN decision head maps the CNN features through a 256-unit layer and outputs four Q-values in this order: UP, DOWN, LEFT, RIGHT. A Q-value estimates future reward for an action; it is not a probability. Evaluation and the demo choose the action with the highest Q-value and do not use random exploration.

## Environment, Rewards, and Learning

The original grid has 8 rows and 10 columns. The trained start is `(1, 1)` and the goal is `(6, 8)`.

- Goal reached: `+10.0`
- Legal movement step: `-0.1`
- Wall collision: `-0.5`
- Time limit: adds `-1.0` to the final step reward
- Training-only repeated visual state: an additional `-0.25` in the replay-buffer reward

The replay buffer stores image, action, reward, next image, and terminal status. Training samples batches from this memory. Epsilon-greedy exploration lets the training agent try random actions early, then gradually favors its current learned choices. The saved run ended with epsilon about `0.222`. The training optimizer updates both the CNN and DQN head.

## Windows Setup and Execution

Open this folder in VS Code and use its existing `.venv`. No package installation is needed when the existing environment is available.

For a clean setup when `.venv` does not already exist, open PowerShell in the project folder and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The requirements file selects the CPU PyTorch package index. If PowerShell blocks activation, run commands with `.venv\Scripts\python.exe` directly instead. Do not recreate the existing environment when it is already working.

Optional activation in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or run commands directly, without activating:

```powershell
.\.venv\Scripts\python.exe run_demo.py
```

The demo loads `dqn_maze_model.pth`, runs one greedy episode, shows the maze/action/step/status, and does not start training. Close the window with Escape or its close button. Missing or incompatible checkpoints produce an error instead of random actions.

## Tests and Evaluation

Run component and smoke tests with the project interpreter:

```powershell
.\.venv\Scripts\python.exe test_cnn.py
.\.venv\Scripts\python.exe test_dqn.py
.\.venv\Scripts\python.exe test_environment.py
.\.venv\Scripts\python.exe train_dqn.py --smoke-test
.\.venv\Scripts\python.exe test_pygame.py
```

`test_visual_observation.py` also checks image colors, shape, and movement, but writes `sample_observation_start.png` and `sample_observation_after_move.png` in its working directory. Run it from a temporary copy if you do not want to replace the existing sample images.

Run a 30-episode baseline evaluation without replacing the saved report:

```powershell
.\.venv\Scripts\python.exe evaluate_dqn.py --episodes 30 --max-steps 100 --seed 42 --no-render --no-report
```

Run generalization evaluation with a new report path, preserving `generalization_report.txt`:

```powershell
.\.venv\Scripts\python.exe evaluate_generalization.py --baseline-episodes 30 --alternative-episodes 10 --max-steps 100 --seed 42 --report-path .\generalization_rerun.txt
```

## Training and Measured Results

The existing checkpoint was trained for 300 episodes on the original maze. Training uses Adam (`0.0001` learning rate), gamma `0.99`, replay capacity 10,000, batch size 32, a 500-transition warmup, an update every four environment steps, and a target-network copy every 1,000 optimizer updates. Epsilon starts at `1.0`, decays by `0.995` per episode, and ended near `0.222`. Training does not set explicit Python/PyTorch seeds, so a new training run is not guaranteed to reproduce the same weights.

Measured results from `training_metrics.csv`, `evaluation_report.txt`, and `generalization_report.txt`:

- Training: 267/300 goal successes (`89%`); average episode reward about `1.41`.
- Original maze, greedy evaluation: 30/30 successes (`100%`), average reward `8.90`, average 12 steps, no timeouts.
- Alternative maze with new walls: 0/10 successes; average reward `-49.80`; all 10 timed out.
- Alternative maze with new walls and endpoints: 0/10 successes; average reward `-11.00`; all 10 timed out.

The baseline episodes use the same fixed layout and start with greedy actions, so they repeat a deterministic trajectory. The agent reliably solves the original maze but did not demonstrate generalization to the tested alternatives.

## Project Files

```text
DeepRL_Maze_Game/
|-- .venv/                         Existing Windows Python environment
|-- maze.py                        Maze drawing and movement helpers
|-- environment.py                 State transitions, rewards, image observations
|-- cnn_model.py                   CNN visual feature extractor
|-- dqn_model.py                   CNN + DQN action-value model
|-- replay_buffer.py               Transition storage and batch sampling
|-- train_dqn.py                   Training, metrics, graphs, smoke test
|-- evaluate_dqn.py                Original-maze evaluation and Pygame rendering
|-- evaluate_generalization.py     Baseline and alternate-layout evaluation
|-- run_demo.py                    One-episode visual demo launcher
|-- dqn_maze_model.pth             Saved trained checkpoint
|-- training_metrics.csv           Per-episode training data
|-- training_rewards.png           Episode reward graph
|-- training_results.png           Reward and moving-average graph
|-- epsilon_curve.png               Epsilon decay graph
|-- evaluation_report.txt          Saved baseline evaluation
|-- generalization_report.txt      Saved alternate-layout results
|-- test_*.py                      Component and visual tests
|-- FINAL_PROJECT_REPORT.md        Detailed validation and experiment report
|-- FINAL_RUN_CHECKLIST.md         Safe presentation commands and checklist
|-- FACULTY_DEMO_SCRIPT.md         Spoken presentation guide
```

Other presentation files include `project_presentation_notes.md`, `faculty_demo_guide.md`, and `faculty_viva_questions.md` (the viva filename is case-insensitive on Windows).

## Limitations and Future Improvements

- Training used only one fixed maze and one start/goal pair.
- The two tested alternative layouts both failed, so broad maze generalization is unproven.
- Greedy repeats on a fixed layout are deterministic, not independent randomized trials.
- Future work could train on multiple solvable layouts and evaluate on separate held-out mazes. Compare a new checkpoint with the saved one before replacing it.
- Add explicit training seeds and record them to improve reproducibility.