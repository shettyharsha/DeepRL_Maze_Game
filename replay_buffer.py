import random

import numpy as np
import torch


class ReplayBuffer:
    """Store transitions and sample batches for DQN updates."""

    def __init__(self, capacity=10_000):
        if capacity < 1:
            raise ValueError("capacity must be at least 1.")

        self.capacity = capacity
        self.buffer = []
        self.next_index = 0

    def __len__(self):
        return len(self.buffer)

    @staticmethod
    def _store_image(observation):
        image = np.asarray(observation, dtype=np.float32)
        if image.shape != (3, 84, 84):
            raise ValueError("observation must have shape (3, 84, 84).")
        if not np.isfinite(image).all() or image.min() < 0.0 or image.max() > 1.0:
            raise ValueError("observation values must be normalized to [0.0, 1.0].")

        return np.rint(image * 255.0).astype(np.uint8)

    def push(self, state, action, reward, next_state, done):
        transition = (
            self._store_image(state),
            int(action),
            float(reward),
            self._store_image(next_state),
            bool(done),
        )

        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.next_index] = transition

        self.next_index = (self.next_index + 1) % self.capacity

    def sample(self, batch_size, device="cpu"):
        if batch_size < 1 or batch_size > len(self.buffer):
            raise ValueError("batch_size must be between 1 and the buffer length.")

        transitions = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*transitions)

        # Image observations are stored as bytes and normalized when sampled.
        state_batch = torch.as_tensor(
            np.stack(states), dtype=torch.float32, device=device
        ) / 255.0
        action_batch = torch.as_tensor(actions, dtype=torch.long, device=device)
        reward_batch = torch.as_tensor(rewards, dtype=torch.float32, device=device)
        next_state_batch = torch.as_tensor(
            np.stack(next_states), dtype=torch.float32, device=device
        ) / 255.0
        done_batch = torch.as_tensor(dones, dtype=torch.float32, device=device)

        return state_batch, action_batch, reward_batch, next_state_batch, done_batch