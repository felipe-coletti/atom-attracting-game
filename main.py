"""Atom Attracting Game: um Falling Sand onde a terra não é plana."""
import numpy as np
import pygame

from particles import EMPTY, SAND, STONE, TYPES, WATER
from simulation import World

GRID_W, GRID_H = 200, 150
CELL = 4
HUD_H = 28
FPS = 60

TOOLS = [
    ("1", SAND, "Areia"),
    ("2", WATER, "Água"),
    ("3", STONE, "Pedra"),
    ("4", "heat", "Esquentar"),
    ("5", "cool", "Esfriar"),
]

HELP = "Esq: usar  Dir: apagar  Roda: pincel  T: temperatura  Espaço: pausar  C: limpar"


def build_palette() -> np.ndarray:
    palette = np.zeros((256, 3), dtype=np.uint8)
    palette[EMPTY] = (15, 15, 25)
    for kind, pt in TYPES.items():
        palette[kind] = pt.color
    return palette


def temperature_colors(world: World) -> np.ndarray:
    """Azul (frio) -> preto (20 °C) -> vermelho/amarelo (quente)."""
    t = world.temp.astype(np.float32)
    rgb = np.zeros(t.shape + (3,), dtype=np.float32)
    hot = np.clip((t - 20) / 300, 0, 1)
    cold = np.clip((20 - t) / 100, 0, 1)
    rgb[..., 0] = 60 + 195 * hot
    rgb[..., 1] = 60 + 195 * np.clip(hot * 2 - 1, 0, 1) + 60 * cold
    rgb[..., 2] = 60 + 195 * cold
    rgb[world.cells == EMPTY] = (15, 15, 25)
    return rgb.astype(np.uint8)


def main():
    pygame.init()
    screen = pygame.display.set_mode((GRID_W * CELL, GRID_H * CELL + HUD_H))
    pygame.display.set_caption("Atom Attracting Game")
    font = pygame.font.Font(None, 20)
    clock = pygame.time.Clock()

    world = World(GRID_W, GRID_H)
    palette = build_palette()
    grid_surface = pygame.Surface((GRID_W, GRID_H))
    tool = 0
    radius = 3
    paused = False
    temp_view = False

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_t:
                    temp_view = not temp_view
                elif event.key == pygame.K_c:
                    world = World(GRID_W, GRID_H)
                elif pygame.K_1 <= event.key <= pygame.K_5:
                    tool = event.key - pygame.K_1
            elif event.type == pygame.MOUSEWHEEL:
                radius = max(0, min(radius + event.y, 20))

        buttons = pygame.mouse.get_pressed()
        mx, my = pygame.mouse.get_pos()
        gx, gy = mx // CELL, my // CELL
        if 0 <= gx < GRID_W and 0 <= gy < GRID_H:
            if buttons[0]:
                action = TOOLS[tool][1]
                if action == "heat":
                    world.heat(gx, gy, 10, radius)
                elif action == "cool":
                    world.heat(gx, gy, -10, radius)
                else:
                    world.paint(gx, gy, action, radius, density=0.5)
            elif buttons[2]:
                world.erase(gx, gy, radius)

        if not paused:
            world.step()

        # ---- desenho ----
        rgb = temperature_colors(world) if temp_view else palette[world.cells]
        pygame.surfarray.blit_array(grid_surface, rgb)
        screen.fill((30, 30, 40))
        screen.blit(pygame.transform.scale(grid_surface, (GRID_W * CELL, GRID_H * CELL)), (0, 0))

        if world.center is not None:
            c = (int(world.center[0] * CELL), int(world.center[1] * CELL))
            pygame.draw.circle(screen, (255, 80, 80), c, 3, 1)
        pygame.draw.circle(screen, (200, 200, 200), (mx, my), max(1, radius * CELL), 1)

        tools_txt = "  ".join(
            f"[{k}] {name}" if i != tool else f">{k} {name}<" for i, (k, _, name) in enumerate(TOOLS)
        )
        status = f"{tools_txt}   partículas: {world.count()}   {clock.get_fps():.0f} fps"
        if paused:
            status += "   PAUSADO"
        screen.blit(font.render(status, True, (230, 230, 230)), (6, GRID_H * CELL + 2))
        screen.blit(font.render(HELP, True, (150, 150, 160)), (6, GRID_H * CELL + 15))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
