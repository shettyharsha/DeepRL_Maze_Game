import pygame
from collections import deque

# Maze layout using a simple grid.
# '#' = wall
# '.' = empty path
# 'P' = player / start
# 'G' = goal
MAZE = [
    "##########",
    "#P...#...#",
    "#.#..#.#.#",
    "#.#....#.#",
    "#...##...#",
    "#.....#..#",
    "#..#....G#",
    "##########",
]

WINDOW_WIDTH = 800
WINDOW_HEIGHT = 600
CELL_SIZE = 60
MARGIN_X = 100
MARGIN_Y = 60

WALL_COLOR = (50, 50, 50)
PATH_COLOR = (220, 220, 220)
PLAYER_COLOR = (0, 255, 120)
GOAL_COLOR = (255, 200, 50)
BACKGROUND_COLOR = (18, 18, 24)


def find_positions(maze):
    player = None
    goal = None

    for row_index, row in enumerate(maze):
        for col_index, cell in enumerate(row):
            if cell == 'P':
                player = (row_index, col_index)
            elif cell == 'G':
                goal = (row_index, col_index)

    return player, goal


def is_solvable(maze):
    """Check whether a path exists from player to goal."""
    start, goal = find_positions(maze)
    if start is None or goal is None:
        return False

    rows = len(maze)
    cols = len(maze[0])
    queue = deque([start])
    visited = {start}

    while queue:
        r, c = queue.popleft()
        if (r, c) == goal:
            return True

        for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            nr = r + dr
            nc = c + dc

            if 0 <= nr < rows and 0 <= nc < cols:
                if (nr, nc) not in visited and maze[nr][nc] != '#':
                    visited.add((nr, nc))
                    queue.append((nr, nc))

    return False


def move_player(maze, player_pos, row_change, col_change):
    row, col = player_pos
    next_row = row + row_change
    next_col = col + col_change

    if not (0 <= next_row < len(maze) and 0 <= next_col < len(maze[0])):
        return player_pos
    if maze[next_row][next_col] == '#':
        return player_pos

    return (next_row, next_col)


def draw_maze(screen, maze, player_pos, goal_pos):
    screen.fill(BACKGROUND_COLOR)

    for row_index, row in enumerate(maze):
        for col_index, cell in enumerate(row):
            x = MARGIN_X + col_index * CELL_SIZE
            y = MARGIN_Y + row_index * CELL_SIZE

            if cell == '#':
                color = WALL_COLOR
            else:
                color = PATH_COLOR

            pygame.draw.rect(screen, color, (x, y, CELL_SIZE, CELL_SIZE))

    goal_x = MARGIN_X + goal_pos[1] * CELL_SIZE
    goal_y = MARGIN_Y + goal_pos[0] * CELL_SIZE

    pygame.draw.rect(screen, GOAL_COLOR, (goal_x, goal_y, CELL_SIZE, CELL_SIZE))

    player_x = MARGIN_X + player_pos[1] * CELL_SIZE + 8
    player_y = MARGIN_Y + player_pos[0] * CELL_SIZE + 8
    pygame.draw.rect(
        screen,
        PLAYER_COLOR,
        (player_x, player_y, CELL_SIZE - 16, CELL_SIZE - 16),
    )


def main():
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Deep RL Maze Game")

    player_pos, goal_pos = find_positions(MAZE)

    if player_pos is None or goal_pos is None:
        raise ValueError("Maze must contain both a player 'P' and a goal 'G'.")

    if not is_solvable(MAZE):
        raise ValueError("Maze is not solvable. Please fix the maze layout.")

    key_moves = {
        pygame.K_UP: (-1, 0),
        pygame.K_DOWN: (1, 0),
        pygame.K_LEFT: (0, -1),
        pygame.K_RIGHT: (0, 1),
    }
    goal_reached = False
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and not goal_reached:
                if event.key in key_moves:
                    row_change, col_change = key_moves[event.key]
                    player_pos = move_player(
                        MAZE, player_pos, row_change, col_change
                    )
                    if player_pos == goal_pos:
                        goal_reached = True
                        print("GOAL REACHED!")

        draw_maze(screen, MAZE, player_pos, goal_pos)
        pygame.display.update()

    pygame.quit()
    print("Maze window closed successfully.")


if __name__ == "__main__":
    main()
