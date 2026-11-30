"""Atom Attracting Game: um Falling Sand onde a terra não é plana."""
import numpy as np
import pygame

from particles import (
    COLOR, EMPTY, GLASS, IRON, MATERIALS, ROOM_TEMP, SAND, SOLID, STATE_NAMES, STONE, WATER,
)
from simulation import World

GRID_W, GRID_H = 200, 150
CELL = 4
HUD_H = 46
FPS = 60
HEAT_RATE = 40          # kelvin por frame com a ferramenta de esquentar/esfriar
SPACE_STEP = 10         # kelvin por toque em [ ou ]
SPACE_COLOR = (15, 15, 25)

# (tecla, rótulo, material ou ação, temperatura inicial em K)
TOOLS = [
    (pygame.K_1, "1 Areia", SAND, ROOM_TEMP),
    (pygame.K_2, "2 Água", WATER, ROOM_TEMP),
    (pygame.K_3, "3 Gelo", WATER, 243),
    (pygame.K_4, "4 Pedra", STONE, ROOM_TEMP),
    (pygame.K_5, "5 Lava", STONE, 1600),
    (pygame.K_6, "6 Ferro", IRON, ROOM_TEMP),
    (pygame.K_7, "7 Vidro", GLASS, ROOM_TEMP),
    (pygame.K_8, "8 Esquentar", "heat", None),
    (pygame.K_9, "9 Esfriar", "cool", None),
]

HELP = ("Esq: usar  Dir: apagar  Roda: pincel  Shift: 5x calor  "
        "[ ]: temp. do espaço  T: temperatura  Espaço: pausar  C: limpar")


def material_colors(world: World) -> np.ndarray:
    """Cor de cada material/estado; sólidos quentes ganham um leve tom avermelhado.

    O brilho é limitado para que um sólido quente nunca pareça lava.
    """
    rgb = COLOR[world.cells, world.state].astype(np.float32)
    glow = np.clip((world.temp - 1000) / 2000.0, 0, 0.35)[..., None]
    glow = np.where((world.state == SOLID)[..., None], glow, 0)
    rgb = rgb * (1 - glow) + np.array([200, 60, 40], dtype=np.float32) * glow
    rgb[world.cells == EMPTY] = SPACE_COLOR
    return rgb.astype(np.uint8)


def temperature_colors(world: World) -> np.ndarray:
    """Azul (frio) -> cinza (~290 K) -> vermelho -> amarelo -> branco (muito quente)."""
    t = world.temp.astype(np.float32)
    hot = np.clip((t - 293) / 1500, 0, 1)
    very_hot = np.clip((t - 1800) / 1500, 0, 1)
    cold = np.clip((293 - t) / 200, 0, 1)
    rgb = np.empty(t.shape + (3,), dtype=np.float32)
    rgb[..., 0] = 70 + 185 * hot
    rgb[..., 1] = 70 + 185 * np.clip(hot * 2 - 1, 0, 1) + 60 * cold
    rgb[..., 2] = 70 + 185 * cold + 185 * very_hot - 70 * hot
    rgb[world.cells == EMPTY] = SPACE_COLOR
    return np.clip(rgb, 0, 255).astype(np.uint8)


def describe_cell(world: World, gx: int, gy: int) -> str:
    material = int(world.cells[gx, gy])
    if material == EMPTY:
        return "vácuo"
    m = MATERIALS[material]
    state = int(world.state[gx, gy])
    t = float(world.temp[gx, gy])
    celsius = round(t - 273.15) + 0  # + 0 evita "-0"
    return (f"{m.phase(state).name} ({STATE_NAMES[state]}, {t:.0f} K = {celsius} °C, "
            f"fusão {world.melt[gx, gy]:.0f} K, profundidade {world.depth[gx, gy]})")


def draw(screen, font, grid_surface, world: World, tool: int, radius: int,
         mouse: tuple[int, int], temp_view: bool, paused: bool, fps: float):
    """Desenha a grade, o pincel e a barra inferior."""
    mx, my = mouse
    gx, gy = mx // CELL, my // CELL
    rgb = temperature_colors(world) if temp_view else material_colors(world)
    pygame.surfarray.blit_array(grid_surface, rgb)
    screen.fill((30, 30, 40))
    screen.blit(pygame.transform.scale(grid_surface, (GRID_W * CELL, GRID_H * CELL)), (0, 0))
    pygame.draw.circle(screen, (200, 200, 200), (mx, my), max(1, radius * CELL), 1)

    tools_txt = "  ".join(f">{label}<" if i == tool else label
                          for i, (_, label, *_r) in enumerate(TOOLS))
    info = f"espaço: {world.space_temp:.0f} K   {world.count()} partículas  {fps:.0f} fps"
    if 0 <= gx < GRID_W and 0 <= gy < GRID_H:
        info = f"{describe_cell(world, gx, gy)}   {info}"
    if paused:
        info += "   PAUSADO"
    y0 = GRID_H * CELL
    screen.blit(font.render(tools_txt, True, (230, 230, 230)), (6, y0 + 3))
    screen.blit(font.render(info, True, (190, 190, 200)), (6, y0 + 17))
    screen.blit(font.render(HELP, True, (130, 130, 145)), (6, y0 + 31))


def main():
    pygame.init()
    screen = pygame.display.set_mode((GRID_W * CELL, GRID_H * CELL + HUD_H))
    pygame.display.set_caption("Atom Attracting Game")
    font = pygame.font.Font(None, 20)
    clock = pygame.time.Clock()

    world = World(GRID_W, GRID_H)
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
                    world = World(GRID_W, GRID_H, space_temp=world.space_temp)
                elif event.key == pygame.K_LEFTBRACKET:
                    world.space_temp = max(0.0, world.space_temp - SPACE_STEP)
                elif event.key == pygame.K_RIGHTBRACKET:
                    world.space_temp = min(1000.0, world.space_temp + SPACE_STEP)
                for i, (key, *_rest) in enumerate(TOOLS):
                    if event.key == key:
                        tool = i
            elif event.type == pygame.MOUSEWHEEL:
                radius = max(0, min(radius + event.y, 20))

        buttons = pygame.mouse.get_pressed()
        mx, my = pygame.mouse.get_pos()
        gx, gy = mx // CELL, my // CELL
        inside = 0 <= gx < GRID_W and 0 <= gy < GRID_H
        if inside:
            _, _, action, temp = TOOLS[tool]
            if buttons[0]:
                rate = HEAT_RATE * (5 if pygame.key.get_mods() & pygame.KMOD_SHIFT else 1)
                if action == "heat":
                    world.heat(gx, gy, rate, radius)
                elif action == "cool":
                    world.heat(gx, gy, -rate, radius)
                else:
                    world.paint(gx, gy, action, radius, density=0.5, temp=temp)
            elif buttons[2]:
                world.erase(gx, gy, radius)

        if not paused:
            world.step()

        draw(screen, font, grid_surface, world, tool, radius, (mx, my),
             temp_view, paused, clock.get_fps())
        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
