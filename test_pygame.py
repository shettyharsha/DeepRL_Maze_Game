import pygame

pygame.init()

screen = pygame.display.set_mode((800, 600))
pygame.display.set_caption("Deep RL Maze Game")

running = True
background_color = (30, 30, 30)

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    screen.fill(background_color)
    pygame.display.update()

pygame.quit()
print("Pygame window closed successfully.")
