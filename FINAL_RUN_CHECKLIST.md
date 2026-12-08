# Final Run Checklist

## Before the presentation

- [ ] Open the existing `DeepRL_Maze_Game` folder in VS Code.
- [ ] Open the integrated PowerShell terminal with the project folder as the current directory.
- [ ] Confirm the interpreter is `.\.venv\Scripts\python.exe` (the command below uses `.venv`).
- [ ] Close other Pygame windows so the correct maze window is easy to identify.

Optional activation from the project directory:

```powershell
.\.venv\Scripts\Activate.ps1
```

You can instead run the direct `.\.venv\Scripts\python.exe` commands below without activating the environment.

## Run the demonstration

```powershell
.\.venv\Scripts\python.exe run_demo.py
```

Expected behavior:

- The saved checkpoint is loaded on CPU. No random policy is substituted if loading fails.
- A Pygame window displays the original maze with walls, paths, player, and goal.
- The overlay shows the episode, step, selected action, and running/success/time-limit status.
- On this saved checkpoint, the expected measured demonstration result is goal success in 12 steps with reward `8.90`.
- Close using Escape or the window close button. The terminal prints the final result.

## Run baseline evaluation

This command performs 30 greedy episodes without opening Pygame and does not replace the saved evaluation report:

```powershell
.\.venv\Scripts\python.exe evaluate_dqn.py --episodes 30 --max-steps 100 --seed 42 --no-render --no-report
```

Expected for the current checkpoint and fixed maze: 30/30 successes, average reward `8.90`, average 12 steps, zero timeouts. This is repeatability on one fixed setup, not independent randomized testing.

## Run generalization evaluation

Use a new report path so the existing report is preserved:

```powershell
.\.venv\Scripts\python.exe evaluate_generalization.py --baseline-episodes 30 --alternative-episodes 10 --max-steps 100 --seed 42 --report-path .\generalization_rerun.txt
```

Expected for the current checkpoint: baseline 30/30; each of the two alternative layouts 0/10, with 10 timeouts each. The command creates `generalization_rerun.txt` and leaves `generalization_report.txt` unchanged.

## Graphs and reports to show

- `training_rewards.png`: reward by episode.
- `training_results.png`: reward with a moving average.
- `epsilon_curve.png`: exploration rate during training.
- `training_metrics.csv`: the per-episode training record.
- `evaluation_report.txt`: measured original-maze baseline.
- `generalization_report.txt`: baseline versus alternative layouts.
- `project_summary.txt` and `final_validation_report.md`: concise project/result summaries.
- `sample_observation_start.png` and `sample_observation_after_move.png`: example visual inputs before and after movement.

## Manual visual checks

- [ ] Verify walls, paths, player, and goal are visible.
- [ ] Watch the action and step count change as the agent moves.
- [ ] Confirm the display says `GOAL REACHED` if the goal is reached, or failure at the time limit otherwise.
- [ ] Press Escape and confirm the window closes; if that is inconvenient, use the window close button.
- [ ] Confirm the terminal prints `Demonstration result: SUCCESS` or `FAILED` honestly.

The demo was executed with the saved checkpoint and reached the goal in 12 steps. The Pygame window-close path was also exercised. The Escape handler passed an injected Pygame-event test; on the presentation computer, manually press Escape once to confirm keyboard focus and OS event behavior.

## Troubleshooting

- **Checkpoint not found:** Run the command from the project directory and verify `dqn_maze_model.pth` is present. Do not start training just to demonstrate.
- **Checkpoint incompatible:** Keep the checkpoint unchanged. Confirm the correct project `.venv` and the model file path; the demo reports an error rather than using random actions.
- **Missing imports:** Confirm VS Code and the terminal use `.venv\Scripts\python.exe`. Dependencies are listed in `requirements.txt`; this workflow does not require a GPU.
- **Pygame window does not appear:** Run the command in the interactive VS Code terminal on the desktop, not a headless terminal. Check that Windows has not hidden the window behind VS Code.
- **The maze seems stuck:** Check the displayed action and step count. The agent can fail on other layouts; the measured 100% result applies only to the original maze.
- **Need to close the display:** Press Escape or click the window close button.

## Safe test commands

These short checks do not launch the full training run:

```powershell
.\.venv\Scripts\python.exe test_cnn.py
.\.venv\Scripts\python.exe test_dqn.py
.\.venv\Scripts\python.exe test_environment.py
.\.venv\Scripts\python.exe train_dqn.py --smoke-test
.\.venv\Scripts\python.exe test_visual_observation.py
.\.venv\Scripts\python.exe test_pygame.py
```

`test_visual_observation.py` writes the two sample PNGs in its current directory. Run it from a temporary copy if the existing sample images must remain untouched. `test_pygame.py` opens a blank test window; close it to finish.