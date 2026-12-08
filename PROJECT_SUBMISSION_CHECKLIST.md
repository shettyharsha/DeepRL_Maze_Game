# Project Submission Checklist

## Required Project Files

### Source and model

- [ ] `maze.py`
- [ ] `environment.py`
- [ ] `cnn_model.py`
- [ ] `dqn_model.py`
- [ ] `replay_buffer.py`
- [ ] `train_dqn.py`
- [ ] `evaluate_dqn.py`
- [ ] `evaluate_generalization.py`
- [ ] `run_demo.py`
- [ ] `requirements.txt`
- [ ] `dqn_maze_model.pth`

### Documentation and test files

- [ ] `README.md`
- [ ] `FINAL_PROJECT_REPORT.md`
- [ ] `FINAL_RUN_CHECKLIST.md`
- [ ] `PROJECT_SUBMISSION_CHECKLIST.md`
- [ ] `FACULTY_DEMO_SCRIPT.md`
- [ ] `faculty_viva_questions.md` (Windows treats this existing name as case-insensitive; no duplicate uppercase file is needed.)
- [ ] `test_cnn.py`
- [ ] `test_dqn.py`
- [ ] `test_environment.py`
- [ ] `test_visual_observation.py`
- [ ] `test_pygame.py`

### Results and demonstration evidence

- [ ] `training_metrics.csv`
- [ ] `training_rewards.png`
- [ ] `training_results.png`
- [ ] `epsilon_curve.png`
- [ ] `evaluation_report.txt`
- [ ] `generalization_report.txt`
- [ ] `sample_observation_start.png`
- [ ] `sample_observation_after_move.png`

## Environment Requirements

- Windows with Python available through the existing `.venv`.
- Use `.\.venv\Scripts\python.exe`; no GPU is required.
- Packages listed in `requirements.txt`: PyTorch, Pygame CE, NumPy, and Matplotlib.
- Do not install packages if the existing environment already works.

Optional PowerShell activation, from the project directory:

```powershell
.\.venv\Scripts\Activate.ps1
```

Direct commands below work without activation.

## Test Commands

Run the assertion-based component checks, short one-update smoke test, and standalone Pygame window test:

```powershell
.\.venv\Scripts\python.exe test_cnn.py
.\.venv\Scripts\python.exe test_dqn.py
.\.venv\Scripts\python.exe test_environment.py
.\.venv\Scripts\python.exe train_dqn.py --smoke-test
.\.venv\Scripts\python.exe test_pygame.py
```

`test_visual_observation.py` passed when run from an isolated temporary copy. Running it directly in the project folder overwrites the two sample observation PNGs, so preserve those files or use a temporary copy.

`test_pygame.py` opens a separate blank window. Close it normally so its event loop can finish.

## Demonstration and Evaluation Commands

### First: launch the faculty demonstration

```powershell
.\.venv\Scripts\python.exe run_demo.py
```

Expected with the existing checkpoint: CPU model load, visible maze with action/step/status, goal reached in 12 steps, reward `8.90`, then close the window with Escape or the window close button. The demo does not train or overwrite output files.

### Baseline evaluation

This runs 30 greedy episodes without rendering or overwriting the saved report:

```powershell
.\.venv\Scripts\python.exe evaluate_dqn.py --episodes 30 --max-steps 100 --seed 42 --no-render --no-report
```

Expected on the current fixed maze: 30/30 successes, average reward `8.90`, average 12 steps, zero timeouts.

### Generalization evaluation

Use a separate report path to preserve the saved report:

```powershell
.\.venv\Scripts\python.exe evaluate_generalization.py --baseline-episodes 30 --alternative-episodes 10 --max-steps 100 --seed 42 --report-path .\generalization_submission_check.txt
```

Expected from the saved results: baseline 30/30; both alternative layouts 0/10, with all alternative episodes timing out. Generalization to unseen layouts has not been demonstrated.

## Final Manual Checks

- [ ] Open the project folder in VS Code and use its `.venv` interpreter.
- [ ] Confirm `dqn_maze_model.pth` is present before the demonstration.
- [ ] Run `run_demo.py`; verify walls, paths, player, and goal are visible.
- [ ] Confirm the overlay updates episode, step, action, and status.
- [ ] Confirm the goal result is shown honestly; no random-policy fallback is used.
- [ ] Close the window with Escape or its close button.
- [ ] Show `training_rewards.png`, `training_results.png`, and `epsilon_curve.png`.
- [ ] Show `evaluation_report.txt` and `generalization_report.txt`; explain both baseline success and alternative-layout failures.
- [ ] State that repeated greedy runs on a fixed maze are deterministic and do not prove broad generalization.
- [ ] Do not run the full training command during the presentation.

## Backup Recommendations

- Before submission, make a separate copy of `dqn_maze_model.pth`, `training_metrics.csv`, the three graphs, both evaluation reports, and the sample observation PNGs.
- Keep the backup outside the working project folder or in the school-approved storage location.
- Do not overwrite the saved checkpoint with another training run unless you intentionally make a backup and compare the new model first.
- The demo and the documented no-report baseline command do not modify the saved checkpoint or reports.