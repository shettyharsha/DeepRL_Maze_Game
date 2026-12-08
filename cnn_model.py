import torch
import torch.nn as nn
import torch.nn.functional as F


class MazeCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

        with torch.no_grad():
            dummy_input = torch.zeros(1, 3, 84, 84)
            convolution_output = self._convolution_features(dummy_input)
            flattened_size = convolution_output.flatten(start_dim=1).shape[1]

        self.feature_layer = nn.Linear(flattened_size, 512)

    def _convolution_features(self, image):
        image = F.relu(self.conv1(image))
        image = F.relu(self.conv2(image))
        return F.relu(self.conv3(image))

    def forward(self, image):
        image = self._convolution_features(image)
        image = torch.flatten(image, start_dim=1)
        return self.feature_layer(image)