import torch
import torch.nn as nn
import torch.nn.functional as F

from cnn_model import MazeCNN


class DQN(nn.Module):
    """Produce Q-values ordered as UP, DOWN, LEFT, RIGHT (actions 0-3)."""

    def __init__(self):
        super().__init__()

        self.cnn = MazeCNN()
        self.hidden_layer = nn.Linear(512, 256)
        self.q_value_layer = nn.Linear(256, 4)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        features = self.cnn(observation)
        hidden_features = F.relu(self.hidden_layer(features))
        return self.q_value_layer(hidden_features)