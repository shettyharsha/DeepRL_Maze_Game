# Faculty Viva Questions and Answers

## 1. What is reinforcement learning?

It is a learning method where an agent takes actions in an environment and learns from rewards or penalties.

## 2. What is the state in this project?

The state given to the DQN is the normalized rendered RGB maze image with shape `(3, 84, 84)`. Coordinates are used inside the environment but are not the model input.

## 3. What is an action?

An action is one move: UP, DOWN, LEFT, or RIGHT.

## 4. What is a reward?

A reward is feedback from the environment. Reaching the goal gives `+10.0`; a legal step costs `-0.1`; hitting a wall costs `-0.5`; a time limit adds `-1.0` to the final step reward.

## 5. What is an episode?

One attempt from the starting position until the goal is reached or the step limit ends the attempt.

## 6. Why use a CNN?

The observation is an image. The CNN extracts visual features from that image so the decision network can use them.

## 7. What is a DQN?

A Deep Q-Network estimates the future reward for each action using a neural network. The project has a CNN feature extractor followed by a DQN decision head.

## 8. What does a Q-value mean?

It is the model's estimate of future reward for choosing an action from the current image. It is not a probability or confidence percentage.

## 9. Why are there four possible actions?

The maze is a grid and the player can move in four cardinal directions: up, down, left, and right.

## 10. What is experience replay?

The replay buffer saves past image/action/reward/next-image transitions. Training samples batches from it to update the model using earlier experiences.

## 11. What is epsilon-greedy exploration?

During training, epsilon is the chance of trying a random action instead of choosing the current highest-Q action. Epsilon decays during training. The demo uses greedy action selection with no random exploration.

## 12. What is the target network for?

It provides the next-state Q-values used in the Bellman target. The training script updates it every 1,000 optimizer steps to make learning targets steadier.

## 13. Is the CNN trained, or only the DQN head?

Both are trained. The optimizer is given all parameters in `policy_net`, including the CNN and the DQN head.

## 14. How does the agent know it reached the goal?

The environment compares the player's updated position with the goal position, gives `+10.0`, and marks the episode done. That coordinate check is environment logic, not an extra coordinate input to the network.

## 15. How do you evaluate the agent?

The saved checkpoint is loaded on CPU, put in evaluation mode, and selects the largest of its four Q-values. The baseline test ran 30 episodes with a 100-step maximum.

## 16. What were the baseline results?

It succeeded in 30/30 episodes on the original maze, with average reward `8.90`, average length 12 steps, and no timeouts.

## 17. Did the agent generalize to other mazes?

Not in the current tests. It succeeded in 0/10 episodes on each of two solvable alternative layouts, and all those episodes timed out.

## 18. Were the repeated evaluation episodes independent?

No. Each layout uses a fixed start and a deterministic greedy policy, so repeated episodes follow the same trajectory.

## 19. What is the replay buffer capacity and training batch size?

The configured capacity is 10,000 transitions, with a batch size of 32. Training waits for 500 transitions before optimizing.

## 20. What would you improve next?

Train on varied solvable mazes and test on separate held-out layouts. Keep the current checkpoint until a new model is measured and compared.

## 21. Is the training run exactly reproducible?

Not guaranteed. The training script does not set explicit Python and PyTorch seeds. The evaluation scripts set seeds, and greedy evaluation on a fixed maze repeats the same trajectory.

## 22. What target value does the DQN use?

For a non-terminal next state, it uses the reward plus gamma times the largest target-network Q-value for the next image. A terminal transition does not include a future Q-value.

## 23. How do you know the model uses visual information?

The action-selection code passes a `(3, 84, 84)` rendered image tensor to the model. Coordinates are used inside the environment to draw and update the maze, not as model inputs.