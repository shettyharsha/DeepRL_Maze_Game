# Project Presentation Notes

## 1. Project title

**Train a Deep RL Agent to Play a Simple 2D Maze Game with Visual Inputs**

## 2. Problem statement

- A player must move through a maze and reach a goal.
- The agent receives a rendered image, not player or goal coordinates.
- Walls block movement, so the agent must choose a useful direction from what it sees.

## 3. Objectives

- Build a Pygame maze environment with clear observations and rewards.
- Use a CNN to process the maze image.
- Use a DQN to select one of four movement actions.
- Train with experience replay and evaluate the saved policy without exploration.

## 4. Technologies

- Python and PyTorch
- Pygame for maze rendering and interaction
- NumPy for image arrays
- Matplotlib for training graphs
- Windows `.venv` Python environment; evaluation runs on CPU

## 5. System architecture

```text
Pygame maze scene
      |
      v
Normalized RGB image (3 x 84 x 84)
      |
      v
CNN feature extractor (512 visual features)
      |
      v
DQN decision head (256 hidden units, 4 Q-values)
      |
      v
Choose UP / DOWN / LEFT / RIGHT
      |
      v
Environment applies move and returns reward and next image
      |
      +---- during training: store transition in replay buffer
```

The CNN and DQN head are separate parts of the model. In the training code, Adam receives `policy_net.parameters()`, so both the CNN feature extractor and decision head are updated from the loss. During evaluation, the loaded model is set to evaluation mode and chooses actions greedily.

## 6. Image-to-action workflow

- The environment draws the walls, paths, player, and goal.
- The rendered RGB image is resized and normalized to `(3, 84, 84)`.
- The CNN converts the image into a 512-value feature vector.
- The DQN head outputs four Q-values, ordered UP, DOWN, LEFT, RIGHT.
- Greedy evaluation selects the action with the largest Q-value.
- The environment checks for a wall, updates the player, and gives a reward.

## 7. Rewards and penalties

- Goal reached: `+10.0`
- Legal movement: `-0.1`
- Wall collision: `-0.5`
- Time limit: adds `-1.0` to the final step's reward
- Training only: a repeated visual state also receives `-0.25` in the replay-buffer reward; this extra penalty is not used during evaluation.

## 8. Learning ideas

- **DQN:** estimates future reward for each available move. A Q-value is a score, not a probability.
- **Experience replay:** stores image, action, reward, next image, and terminal status; training samples past experiences to update the model.
- **Epsilon-greedy:** during training, epsilon controls how often the agent tries a random move. It started at `1.0` and decayed by `0.995` per episode. The saved run ended at about `0.222`. The demo uses no random exploration.
- **Target network:** supplies steadier Bellman targets and is updated every 1,000 optimizer steps.

## 9. Training and evaluation method

- The saved checkpoint was trained for 300 episodes on the original maze only.
- Training uses a 100-step maximum, Adam learning rate `0.0001`, gamma `0.99`, replay capacity 10,000, batch size 32, 500-transition warmup, and optimization every four environment steps.
- Baseline evaluation used 30 greedy episodes with a 100-step maximum.
- Generalization evaluation used the same checkpoint on two solvable hand-authored alternative layouts, 10 episodes per layout.

## 10. Measured results

- Training log: `267/300` episodes reached the goal (`89%`); mean recorded reward was about `1.41`.
- Original maze: `30/30` evaluation successes (`100%`), average reward `8.90`, average length `12` steps, no timeouts.
- Alternative walls, same endpoints: `0/10` successes; average reward `-49.80`; all 10 timed out.
- Alternative walls and endpoints: `0/10` successes; average reward `-11.00`; all 10 timed out.
- Conclusion: the policy works reliably on the original fixed maze. Generalization to the tested alternatives was not demonstrated.

## 11. Limitations

- Training used one fixed maze and one start/goal pair: `(1, 1)` to `(6, 8)`.
- The alternative tests are small and deterministic, not a broad randomized benchmark.
- Repeated greedy episodes on the same layout follow the same trajectory; they are not independent trials.
- The agent failed on both tested alternate layouts.

## 12. Future enhancements

- Train on multiple solvable layouts and varied start/goal positions.
- Test on held-out mazes that were not used during training.
- Compare a candidate checkpoint with the current saved checkpoint before replacing it.
- Keep evaluation rewards, action meanings, image dimensions, and training/evaluation splits clearly documented.

## 13. Conclusion

The project demonstrates a visual-input CNN-DQN that reaches the goal on its original maze in all 30 measured greedy evaluation episodes. The tests and checkpoint load succeed on CPU. The alternative-maze results show that the current policy has not learned a general maze-solving skill, so that limitation should be stated in the presentation.