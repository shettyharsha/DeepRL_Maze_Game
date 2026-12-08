import pygame

from environment import (
    ACTION_DOWN,
    ACTION_LEFT,
    ACTION_NAMES,
    ACTION_RIGHT,
    ACTION_UP,
    GOAL_REWARD,
    STEP_REWARD,
    WALL_REWARD,
    MazeEnvironment,
)
from maze import CELL_SIZE, GOAL_COLOR, MARGIN_X, MARGIN_Y, PLAYER_COLOR


def print_step(environment, action):
    state, reward, done, info = environment.step(action)
    print(
        f"Action: {ACTION_NAMES[action]}, state: {state}, "
        f"reward: {reward}, done: {done}"
    )
    return state, reward, done, info


def main():
    environment = MazeEnvironment()
    short_environment = MazeEnvironment(max_steps=2)

    try:
        state = environment.reset()
        print("Initial state:", state)
        assert state == environment.start_pos

        state, reward, done, info = print_step(environment, ACTION_UP)
        assert state == environment.start_pos
        assert reward == WALL_REWARD and not done and info["hit_wall"]
        print("Wall collision: PASS")

        environment.reset()
        for action in (ACTION_DOWN, ACTION_UP, ACTION_RIGHT, ACTION_LEFT):
            state, reward, done, info = print_step(environment, action)
            assert reward == STEP_REWARD and not done and not info["hit_wall"]
        assert state == environment.start_pos
        print("All four actions: PASS")

        environment.reset()
        for _ in range(3):
            environment.step(ACTION_RIGHT)
        state, reward, done, info = print_step(environment, ACTION_RIGHT)
        assert state == (1, 4)
        assert reward == WALL_REWARD and not done and info["hit_wall"]
        print("Wall penalty: PASS")

        environment.reset()
        route_to_goal = (
            [ACTION_DOWN] * 4
            + [ACTION_RIGHT] * 2
            + [ACTION_UP] * 2
            + [ACTION_RIGHT] * 3
            + [ACTION_DOWN]
            + [ACTION_RIGHT] * 2
            + [ACTION_DOWN] * 2
        )
        for action in route_to_goal:
            state, reward, done, info = environment.step(action)

        assert state == environment.goal_pos
        assert reward == GOAL_REWARD and done and info["goal_reached"]
        print("Goal reward and termination: PASS")

        screen = environment.render()
        goal_x = MARGIN_X + environment.goal_pos[1] * CELL_SIZE
        goal_y = MARGIN_Y + environment.goal_pos[0] * CELL_SIZE
        assert screen.get_at((goal_x + 30, goal_y + 30))[:3] == PLAYER_COLOR
        assert screen.get_at((goal_x + 2, goal_y + 2))[:3] == GOAL_COLOR
        print("Render: PASS")

        state, reward, done, _ = environment.step(ACTION_UP)
        assert state == environment.goal_pos and reward == 0.0 and done

        short_environment.reset()
        short_environment.step(ACTION_DOWN)
        state, reward, done, info = short_environment.step(ACTION_UP)
        assert state == short_environment.start_pos
        assert round(reward, 2) == -1.1
        assert done and info["time_limit_reached"]
        print("Maximum episode length: PASS")
        assert screen.get_size() == (800, 600)
        assert pygame.display.get_surface() is not None
    finally:
        environment.close()
        short_environment.close()

    assert not pygame.get_init()
    print("Close: PASS")
    print("Environment tests passed.")


if __name__ == "__main__":
    main()