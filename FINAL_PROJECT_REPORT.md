# Final Project Report

**Project title:** Train a Deep RL Agent to Play a Simple 2D Maze Game with Visual Inputs  
**Audit date:** 2026-10-14  
**Runtime used:** Existing `.venv`, Python 3.14.0, CPU-only PyTorch

## Abstract

This project trains a visual Deep Q-Network (DQN) to navigate a small Pygame maze. The environment renders the player, goal, paths, and walls as an RGB image. A convolutional neural network (CNN) extracts visual features, and a DQN head scores the four movement actions. The saved policy solves the original fixed maze in the measured baseline, but it did not solve either tested alternative layout.

## Problem Statement

The agent must move from a start cell to a goal through a grid with walls. It receives the rendered image as its model input and must choose a legal direction without being given player or goal coordinates as policy features.

## Objectives

- Build a resettable maze environment with movement, collision, rewards, and episode limits.
- Convert the maze view into a normalized image for a CNN.
- Use a DQN to select UP, DOWN, LEFT, or RIGHT.
- Train with experience replay and a target network.
- Evaluate the saved checkpoint greedily on the original maze and on alternate layouts.

## System Architecture

```text
Pygame maze drawing
        |
        v
Normalized RGB observation (3 x 84 x 84)
        |
        v
CNN feature extractor (512 features)
        |
        v
DQN decision head (256 hidden units -> 4 Q-values)
        |
        v
Greedy selection: UP / DOWN / LEFT / RIGHT
        |
        v
Environment transition -> reward, terminal status, next image
        |
        +---- training only: store transition in replay buffer
```

The CNN feature extractor and DQN decision head are separate parts of `DQN`. The training optimizer receives `policy_net.parameters()`, so both parts are updated by the training loss. The demo loads the state dictionary from `dqn_maze_model.pth`, maps it to CPU, uses `weights_only=True`, calls `model.eval()`, and selects the largest Q-value. It does not substitute random actions if loading fails.

## Technologies

- Python
- PyTorch for the CNN, DQN, optimizer, and checkpoint
- Pygame CE for maze rendering and interaction
- NumPy for observation arrays
- Matplotlib for training graphs
- The existing Windows `.venv`; no new dependencies were installed

## CNN and DQN

The environment converts the 800-by-600 rendered scene to a normalized RGB tensor of shape `(3, 84, 84)`. The CNN uses three convolution layers followed by a feature layer that produces 512 values. The DQN decision head maps those features through a 256-unit layer to four Q-values. Each value estimates future reward for one action; it is not a probability.

## Environment and Reward Design

The original maze is an 8-row by 10-column grid. The trained start is `(1, 1)` and the goal is `(6, 8)`. The environment also accepts validated same-size alternate layouts for the generalization check. Actions are `0=UP`, `1=DOWN`, `2=LEFT`, and `3=RIGHT`.

- Reaching the goal: `+10.0`
- Legal movement: `-0.1`
- Wall collision: `-0.5`
- Reaching the time limit: adds `-1.0` to the final step reward
- Training only: repeated visual state penalty of `-0.25` in the stored replay reward

The extra repeated-state penalty is not applied by the environment during evaluation. The reward rules and action meanings were not changed for the generalization runs.

## Training Methodology

The saved checkpoint was trained for 300 episodes using the original maze and fixed start/goal. The implementation uses epsilon-greedy action selection, a replay buffer, an Adam optimizer, a Bellman target from a target network, and Smooth L1 loss.

Configured values: learning rate `0.0001`, gamma `0.99`, replay capacity 10,000, batch size 32, warmup 500 transitions, optimization every four environment steps, target update every 1,000 optimizer updates, epsilon start `1.0`, minimum `0.05`, and decay `0.995` per episode. The recorded final epsilon is approximately `0.222`.

The training script does not set explicit Python or PyTorch random seeds. Therefore the original training run is not guaranteed to be exactly reproducible. The baseline evaluator seeds Python random and PyTorch; the generalization evaluator seeds PyTorch. Both use greedy action selection with fixed layouts and starts, so repeated runs on the same layout take the same trajectory.

## Experimental Results

Results below come from the saved reports/CSV and fresh checks on 2026-10-14. No full or long training run was performed during this audit; only the one-update smoke test ran, and its outputs were written to a temporary directory.

### Training Record

- Episodes: 300
- Goal successes: 267/300 (`89%`)
- Mean episode reward from CSV: approximately `1.41`
- First 50 episodes: 22 successes
- Last 50 episodes: 50 successes
- Final recorded epsilon: approximately `0.222`

### Original Maze

The saved 30-episode report measured 30/30 successes (`100%`), average reward `8.90`, average length 12 steps, and zero timeouts. A fresh 5-episode audit also measured 5/5 successes with the same average reward and length.

### Alternative Layouts

The existing generalization evaluation and a fresh rerun tested two path-validated layouts with the same checkpoint and observation shape:

| Layout | Episodes | Successes | Average reward | Average steps | Timeouts |
|---|---:|---:|---:|---:|---:|
| Original baseline | 30 | 30 (100%) | 8.90 | 12 | 0 |
| New walls, original endpoints | 10 | 0 (0%) | -49.80 | 100 | 10 |
| New walls and endpoints | 10 | 0 (0%) | -11.00 | 100 | 10 |

The agent reliably solves the original fixed maze in this evaluation, but it failed on both tested alternatives. Generalization to other layouts has not been demonstrated. Repeated greedy episodes on a fixed layout are deterministic, not independent randomized trials.

## Validation Performed

Using `.venv` and CPU execution:

- `test_cnn.py`: PASS; image shape, normalization, feature output, and gradients.
- `test_dqn.py`: PASS; four action outputs and gradients.
- `test_environment.py`: PASS; reset, four actions, collisions, goal, timeout, rendering, and cleanup.
- Replay buffer storage/sampling check: PASS; transitions and batch tensor shapes verified.
- `train_dqn.py --smoke-test`: PASS; one optimizer update; outputs were temporary.
- `test_visual_observation.py`: PASS; run in an isolated copy because it writes sample PNGs.
- `test_pygame.py`: PASS; its window closed through the normal close event.
- Short baseline evaluation: PASS; 5/5 successes, reward 8.90, 12 steps average.
- Generalization evaluation: completed; results match the failures above. Its generated report was written to a temporary path to preserve the saved report.
- `run_demo.py`: PASS; model loaded, agent reached goal in 12 steps, final result printed, and window closed normally.
- Checkpoint integrity: PASS; SHA-256 remained `886F1914278C6E6DCF71964088185E9013FD8E5A4042082652C6BF081EAE930B`.

`test_visual_observation.py` overwrites the two sample observation PNGs when run in the project directory, so it was run from a temporary copy. The standalone `test_pygame.py` is interactive and requires a close event.

## Limitations and Future Improvements

- Training used a single maze, start, and goal; the strong baseline applies to that setup only.
- Both tested alternatives timed out in every episode. The current policy is not a general maze solver.
- Alternative testing covers only two hand-authored layouts.
- Add controlled maze variety during training and test on held-out layouts in a future experiment.
- Add explicit training seeds and record them in metrics for better reproducibility.
- Compare any candidate model with the existing checkpoint before replacing it.

## Conclusion

The project implements a working visual CNN-DQN pipeline, replay-based training, evaluation, and a Pygame demonstration. The saved model achieved a measured 100% success rate on repeated greedy runs of the original fixed maze, but 0% on the two tested alternatives. The appropriate conclusion is that it learned a policy effective for its training maze, while broader generalization remains future work.