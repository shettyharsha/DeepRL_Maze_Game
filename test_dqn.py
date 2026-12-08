import torch

from dqn_model import DQN
from environment import ACTION_NAMES, MazeEnvironment


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", "CUDA" if device.type == "cuda" else "CPU")

    environment = MazeEnvironment()
    try:
        environment.reset()
        real_observation = environment.get_observation()
        observation = torch.as_tensor(
            real_observation,
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0)

        model = DQN().to(device)
        q_values = model(observation)

        print("Real observation shape:", real_observation.shape)
        print("Input shape:", observation.shape)
        print("CNN feature size:", model.cnn.feature_layer.out_features)
        print("Output shape:", q_values.shape)
        assert tuple(observation.shape) == (1, 3, 84, 84)
        assert observation.dtype == torch.float32
        assert observation.min().item() >= 0.0
        assert observation.max().item() <= 1.0
        assert tuple(q_values.shape) == (1, 4)

        for action_index, action_name in ACTION_NAMES.items():
            print(f"Q-value for {action_name}: {q_values[0, action_index].item()}")

        selected_action = torch.argmax(q_values, dim=1)
        action_index = selected_action.item()
        print("Selected action:", action_index)
        print("Selected action name:", ACTION_NAMES[action_index])

        model.zero_grad(set_to_none=True)
        q_values.mean().backward()
        assert model.cnn.conv1.weight.grad is not None
        assert model.q_value_layer.weight.grad is not None
        print("Gradient test: PASS")
    finally:
        environment.close()


if __name__ == "__main__":
    main()