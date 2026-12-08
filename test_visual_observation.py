from pathlib import Path

import numpy as np
import pygame
import torch
from PIL import Image

from environment import ACTION_RIGHT, OBSERVATION_SIZE, MazeEnvironment
from maze import (
    CELL_SIZE,
    GOAL_COLOR,
    MARGIN_X,
    MARGIN_Y,
    PATH_COLOR,
    PLAYER_COLOR,
    WALL_COLOR,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
)


def get_cell_pixel(observation, position):
    row, col = position
    image_row = int(
        (MARGIN_Y + (row + 0.5) * CELL_SIZE)
        * OBSERVATION_SIZE
        / WINDOW_HEIGHT
    )
    image_col = int(
        (MARGIN_X + (col + 0.5) * CELL_SIZE)
        * OBSERVATION_SIZE
        / WINDOW_WIDTH
    )
    return observation[:, image_row, image_col]


def assert_cell_color(observation, position, color):
    expected = np.asarray(color, dtype=np.float32) / 255.0
    np.testing.assert_allclose(get_cell_pixel(observation, position), expected)


def save_observation(observation, filename):
    pixels = np.transpose(observation, (1, 2, 0))
    pixels = np.round(pixels * 255).astype(np.uint8)
    image_path = Path(__file__).resolve().parent / filename
    Image.fromarray(pixels).save(image_path)
    print("Saved image:", image_path.name)


def main():
    environment = MazeEnvironment()

    try:
        initial_state = environment.reset()
        initial_observation = environment.get_observation()

        print("Initial state:", initial_state)
        print("Observation shape:", initial_observation.shape)
        print("Observation data type:", initial_observation.dtype)
        print("Minimum value:", initial_observation.min())
        print("Maximum value:", initial_observation.max())

        assert initial_observation.shape == (3, 84, 84)
        assert initial_observation.dtype == np.float32
        assert 0.0 <= initial_observation.min()
        assert initial_observation.max() <= 1.0

        start_position = environment.player_pos
        goal_position = environment.goal_pos
        assert_cell_color(initial_observation, (0, 0), WALL_COLOR)
        assert_cell_color(initial_observation, (1, 2), PATH_COLOR)
        assert_cell_color(initial_observation, start_position, PLAYER_COLOR)
        assert_cell_color(initial_observation, goal_position, GOAL_COLOR)
        print("Walls, paths, player, and goal are visible: PASS")

        save_observation(initial_observation, "sample_observation_start.png")

        next_state, reward, done, _ = environment.step(ACTION_RIGHT)
        moved_observation = environment.get_observation()
        assert next_state == (1, 2)
        assert reward == -0.1 and not done
        assert not np.array_equal(initial_observation, moved_observation)
        assert_cell_color(moved_observation, start_position, PATH_COLOR)
        assert_cell_color(moved_observation, next_state, PLAYER_COLOR)
        assert_cell_color(moved_observation, goal_position, GOAL_COLOR)
        print("Observation changes after RIGHT: PASS")
        save_observation(moved_observation, "sample_observation_after_move.png")

        tensor = torch.tensor(moved_observation)
        assert tuple(tensor.shape) == (3, 84, 84)
        print("PyTorch tensor shape:", tuple(tensor.shape))

        screen = environment.render()
        assert screen.get_size() == (WINDOW_WIDTH, WINDOW_HEIGHT)
        assert pygame.display.get_surface() is not None
        print("Pygame render: PASS")
    finally:
        environment.close()

    assert not pygame.get_init()
    print("Environment close: PASS")


if __name__ == "__main__":
    main()