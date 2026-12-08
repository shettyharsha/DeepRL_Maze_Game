import numpy as np
import pygame

from maze import (
    MAZE,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
    draw_maze,
    find_positions,
    is_solvable,
    move_player,
)


ACTION_UP = 0
ACTION_DOWN = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3

ACTION_DELTAS = {
    ACTION_UP: (-1, 0),
    ACTION_DOWN: (1, 0),
    ACTION_LEFT: (0, -1),
    ACTION_RIGHT: (0, 1),
}

ACTION_NAMES = {
    ACTION_UP: "UP",
    ACTION_DOWN: "DOWN",
    ACTION_LEFT: "LEFT",
    ACTION_RIGHT: "RIGHT",
}

STEP_REWARD = -0.1
WALL_REWARD = -0.5
GOAL_REWARD = 10.0
TIME_LIMIT_PENALTY = -1.0
MAX_STEPS = 100
OBSERVATION_SIZE = 84


class MazeEnvironment:
    def __init__(self, max_steps=MAX_STEPS, maze=MAZE):
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")

        self.maze = tuple(maze)
        if len(self.maze) != len(MAZE) or any(
            len(row) != len(MAZE[0]) for row in self.maze
        ):
            raise ValueError("maze must have the same dimensions as the default maze.")
        if any(cell not in "#.PG" for row in self.maze for cell in row):
            raise ValueError("maze may contain only '#', '.', 'P', and 'G'.")
        if sum(row.count("P") for row in self.maze) != 1:
            raise ValueError("maze must contain exactly one player 'P'.")
        if sum(row.count("G") for row in self.maze) != 1:
            raise ValueError("maze must contain exactly one goal 'G'.")

        self.start_pos, self.goal_pos = find_positions(self.maze)
        if not is_solvable(self.maze):
            raise ValueError("maze must have a valid path from player to goal.")

        self.max_steps = max_steps
        self.screen = None
        self.reset()

    def reset(self):
        self.player_pos = self.start_pos
        self.state = self.player_pos
        self.steps = 0
        self.done = False
        self.time_limit_reached = False
        return self.state

    def step(self, action):
        if action not in ACTION_DELTAS:
            raise ValueError("action must be 0 (UP), 1 (DOWN), 2 (LEFT), or 3 (RIGHT).")

        if self.done:
            return self.state, 0.0, True, self._make_info(False)

        self.steps += 1
        row_change, col_change = ACTION_DELTAS[action]
        next_pos = move_player(
            self.maze,
            self.player_pos,
            row_change,
            col_change,
        )
        hit_wall = next_pos == self.player_pos

        if hit_wall:
            reward = WALL_REWARD
        else:
            self.player_pos = next_pos
            reward = STEP_REWARD
            if self.player_pos == self.goal_pos:
                reward = GOAL_REWARD
                self.done = True

        if not self.done and self.steps >= self.max_steps:
            reward += TIME_LIMIT_PENALTY
            self.done = True
            self.time_limit_reached = True

        self.state = self.player_pos
        return self.state, reward, self.done, self._make_info(hit_wall)

    def _make_info(self, hit_wall):
        return {
            "steps": self.steps,
            "hit_wall": hit_wall,
            "goal_reached": self.player_pos == self.goal_pos,
            "time_limit_reached": self.time_limit_reached,
        }

    def get_observation(self):
        image = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
        draw_maze(image, self.maze, self.player_pos, self.goal_pos)
        resized_image = pygame.transform.scale(
            image,
            (OBSERVATION_SIZE, OBSERVATION_SIZE),
        )
        pixels = pygame.surfarray.array3d(resized_image)
        channels_first = np.transpose(pixels, (2, 1, 0)).astype(np.float32)
        return np.ascontiguousarray(channels_first / 255.0)

    def render(self):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
            pygame.display.set_caption("Deep RL Maze Environment")

        draw_maze(self.screen, self.maze, self.player_pos, self.goal_pos)
        pygame.display.flip()
        return self.screen

    def close(self):
        pygame.quit()
        self.screen = None