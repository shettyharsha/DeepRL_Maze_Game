# Final Project Validation Report

**Project:** Train a Deep RL Agent to Play a Simple 2D Maze Game with Visual Inputs  
**Validation date:** 2026-10-13  
**Runtime:** Project `.venv`, Python 3.14.0, CPU-only PyTorch

## Objective

Train a DQN agent to navigate a 2D maze using rendered image observations, then evaluate the saved policy without random exploration.

## Architecture and file responsibilities

- `maze.py`: Original grid and Pygame drawing helpers for walls, paths, player, and goal.
- `environment.py`: Reset, four movement actions, wall/goal/time-limit outcomes, reward calculation, normalized image observation, and rendering. It now also accepts validated same-size alternate layouts; the original maze remains the default.
- `cnn_model.py`: Three convolution layers process RGB observations of shape `(3, 84, 84)` and produce a 512-value visual feature vector.
- `dqn_model.py`: Converts CNN features through a 256-unit hidden layer into four Q-values, ordered UP, DOWN, LEFT, RIGHT.
- `replay_buffer.py`: Stores transitions and samples minibatches for DQN updates.
- `train_dqn.py`: Epsilon-greedy DQN training, Adam optimizer, Bellman targets, periodic target-network updates, CSV metrics, and graphs.
- `evaluate_dqn.py`: Loads the saved state dict safely on CPU, sets evaluation mode, uses greedy actions, and optionally renders the maze.
- `evaluate_generalization.py`: Compares the baseline maze with two solvable alternate layouts using the same checkpoint and image/action/reward interfaces.
- `run_demo.py`: One-episode visual launcher; it reuses the evaluator and never starts training.

The policy receives the rendered image. Coordinates are used internally by the environment to draw the scene and apply movements, but they are not supplied as policy inputs.

## Actions and rewards

The action indices are `0=UP`, `1=DOWN`, `2=LEFT`, and `3=RIGHT`.

- Reach the goal: `+10.0`
- Legal movement step: `-0.1`
- Wall collision: `-0.5`
- Time limit: adds `-1.0` to the final step reward
- Training-only repeated-visual-state penalty: `-0.25` in the replay-buffer reward; this extra penalty is not used during evaluation

## Training procedure and measured training record

The saved checkpoint was trained for 300 episodes on the original fixed maze, from `(1, 1)` to `(6, 8)`. Training uses Adam with learning rate `0.0001`, discount factor `0.99`, replay capacity 10,000, batch size 32, a 500-transition warmup, and optimization every four environment steps. The target network is copied every 1,000 optimizer updates. Epsilon decays from `1.0` by `0.995` per episode; it reached about `0.222` after 300 episodes, so training did not reach the configured minimum `0.05`.

The saved `training_metrics.csv` contains 300 episodes and records 267 goal successes (89%). Its mean episode reward is about `1.41`. No training was run during this final validation.

## Tests executed

All tests below used the project's `.venv` and CPU execution.

| Check | Result | Evidence |
|---|---|---|
| `test_cnn.py` | PASS | Real image input `(1, 3, 84, 84)` produced 512 CNN features; gradient check passed. |
| `test_dqn.py` | PASS | Real image produced four action Q-values; gradient check passed. |
| `test_environment.py` | PASS | Reset, movement, wall penalty, goal, time limit, rendering, and cleanup assertions passed. |
| `test_visual_observation.py` | PASS | Image colors, shape, normalization, movement update, rendering, and cleanup passed in an isolated temporary copy. |
| `test_pygame.py` | PASS | Window opened and printed its normal close message after a close event. |
| Replay buffer storage/sampling | PASS | Two transitions sampled with expected image and action tensor shapes. |
| `train_dqn.py --smoke-test` | PASS | One real optimizer update; test outputs were written to a temporary directory. |
| Greedy baseline evaluator | PASS | Checkpoint loaded on CPU; all 30 episodes completed. |
| Generalization evaluator | PASS | Baseline and both alternative layouts completed with recorded results. |
| Demo launcher | PASS | Checkpoint loaded, agent reached goal in 12 steps, and window closed normally. |
| Demo Escape handling | PASS | Injected Pygame Escape event exited evaluation before taking an action. |
| Invalid checkpoint handling | PASS | Missing path and incompatible image file were rejected with clear messages; real checkpoint was not changed. |

The visual-observation test writes sample PNG files beside itself, so it was run from an isolated temporary copy to preserve existing sample images. The standalone `test_pygame.py` is an interactive window test, not an automated assertion suite.

## Evaluation results

Greedy baseline evaluation used 30 episodes, a 100-step maximum, and the fixed original maze:

- Success: `30/30` (`100%`)
- Average reward: `8.90`
- Average steps: `12.00`
- Timeouts: `0`

Generalization evaluation kept the checkpoint, action mapping, reward rules, and image shape unchanged:

| Layout | Episodes | Successes | Average reward | Average steps | Timeouts |
|---|---:|---:|---:|---:|---:|
| Original baseline | 30 | 30 (100%) | 8.90 | 12.00 | 0 |
| Alternate walls, original endpoints | 10 | 0 (0%) | -49.80 | 100.00 | 10 |
| Alternate walls and endpoints | 10 | 0 (0%) | -11.00 | 100.00 | 10 |

Both alternative layouts passed path-solvability validation and produced the same normalized image dimensions. Their failures indicate poor policy performance under the tested layout shift, not invalid layouts or a model input-shape mismatch. The repeated greedy runs use fixed starts and are deterministic; they are not independent randomized trials. Generalization has not been demonstrated.

## Limitations and improvements

- Training used one fixed maze and one start/goal pair. The high baseline score applies to that maze and checkpoint only.
- The two alternative layouts are a small hand-authored test, not a broad benchmark.
- A future experiment could train on several solvable layouts and compare the new checkpoint against the preserved checkpoint. Do not replace the existing model without measuring that comparison.
- No GPU or additional packages are required for these commands.

## Commands

Run the visual demonstration:

```powershell
.\.venv\Scripts\python.exe run_demo.py
```

Run 30 greedy baseline episodes without overwriting `evaluation_report.txt`:

```powershell
.\.venv\Scripts\python.exe evaluate_dqn.py --episodes 30 --max-steps 100 --seed 42 --no-render --no-report
```

Run generalization evaluation and write to a separate report file:

```powershell
.\.venv\Scripts\python.exe evaluate_generalization.py --baseline-episodes 30 --alternative-episodes 10 --max-steps 100 --seed 42 --report-path .\generalization_rerun.txt
```

Run the component and smoke tests:

```powershell
.\.venv\Scripts\python.exe test_cnn.py
.\.venv\Scripts\python.exe test_dqn.py
.\.venv\Scripts\python.exe test_environment.py
.\.venv\Scripts\python.exe test_visual_observation.py
.\.venv\Scripts\python.exe test_pygame.py
.\.venv\Scripts\python.exe train_dqn.py --smoke-test
```

`test_visual_observation.py` refreshes `sample_observation_start.png` and `sample_observation_after_move.png` in its current directory. `test_pygame.py` opens a window; close it to let the script finish.

## Faculty demonstration checklist

- Open the project folder in VS Code and select its `.venv` interpreter.
- Confirm `dqn_maze_model.pth` is present.
- Run `run_demo.py`; verify the maze, player, goal, step count, selected action, and outcome are visible.
- Explain that the CNN reads pixels and the DQN selects among four action Q-values.
- Show `training_rewards.png`, `epsilon_curve.png`, `training_metrics.csv`, `evaluation_report.txt`, and `generalization_report.txt`.
- State the measured baseline result and also disclose the zero-success results on both alternatives.
- Close the demo with Escape or the window close button.