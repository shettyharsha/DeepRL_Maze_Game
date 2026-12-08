import torch

from cnn_model import MazeCNN
from environment import MazeEnvironment


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", "CUDA" if device.type == "cuda" else "CPU")

    model = MazeCNN().to(device)
    dummy_observation = torch.zeros(
        (1, 3, 84, 84),
        dtype=torch.float32,
        device=device,
    )
    dummy_features = model(dummy_observation)

    print("Dummy input shape:", dummy_observation.shape)
    print("Dummy output shape:", dummy_features.shape)
    print("Model architecture:")
    print(model)
    assert tuple(dummy_features.shape) == (1, 512)

    environment = MazeEnvironment()
    try:
        environment.reset()
        real_observation = environment.get_observation()
        real_input = torch.as_tensor(
            real_observation,
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0)

        print("Real observation shape:", real_observation.shape)
        print("CNN input shape:", real_input.shape)
        print("CNN input dtype:", real_input.dtype)
        print(
            "CNN input value range:",
            real_input.min().item(),
            "to",
            real_input.max().item(),
        )

        assert real_input.dtype == torch.float32
        assert real_input.min().item() >= 0.0
        assert real_input.max().item() <= 1.0

        real_features = model(real_input)
        print("CNN output shape:", real_features.shape)
        assert tuple(real_features.shape) == (1, 512)

        model.zero_grad(set_to_none=True)
        real_features.mean().backward()
        assert any(parameter.grad is not None for parameter in model.parameters())
        print("Gradient test: PASS")
    finally:
        environment.close()


if __name__ == "__main__":
    main()