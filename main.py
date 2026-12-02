"""Atom Attracting Game: um Falling Sand onde a terra não é plana."""
import numpy as np
import pygame

from particles import (
    BASALT, COLOR, DIRT, EMPTY, GLASS, IRON, MATERIALS, OBSIDIAN, ROOM_TEMP, SAND, SOLID,
    STATE_NAMES, WATER, state_for,
)
from simulation import World

GRID_W, GRID_H = 200, 150
CELL = 4
HUD_H = 46
FPS = 60
HEAT_RATE = 40          # kelvin por frame com a ferramenta de esquentar/esfriar
SPACE_STEP = 10         # kelvin por toque em [ ou ]
PAINT_STEP = 50         # kelvin por toque nas setas (Shift: 10x)
MAX_PAINT_TEMP = 5000
SPACE_COLOR = (15, 15, 25)

# Números escolhem elementos; Q e E, as ferramentas de temperatura.
# (tecla, rótulo, material ou ação)
ELEMENTS = [
    (pygame.K_1, "1 Areia", SAND),
    (pygame.K_2, "2 Terra", DIRT),
    (pygame.K_3, "3 Água", WATER),
    (pygame.K_4, "4 Basalto", BASALT),
    (pygame.K_5, "5 Obsidiana", OBSIDIAN),
    (pygame.K_6, "6 Vidro", GLASS),
    (pygame.K_7, "7 Ferro", IRON),
]
TEMPERATURE_TOOLS = [
    (pygame.K_q, "Q Esfriar", "cool"),
    (pygame.K_e, "E Esquentar", "heat"),
]
TOOLS = ELEMENTS + TEMPERATURE_TOOLS

HELP = ("Esq: usar  Dir: apagar  Roda: tamanho  Cima/Baixo: temp. (Shift 10x)  R: 293 K  "
        "[ ]: espaço  T: visão  Espaço: pausa  C: limpa")


# Paleta indexada por material * 3 + estado; o vácuo (material 0) tem a cor do espaço.
PALETTE = COLOR.reshape(-1, 3).copy()
PALETTE[EMPTY * 3:EMPTY * 3 + 3] = SPACE_COLOR
GLOW_COLOR = np.array([200, 60, 40], dtype=np.float32)


def material_colors(world: World) -> np.ndarray:
    """Cor de cada material/estado; sólidos quentes ganham um leve tom avermelhado.

    O brilho é limitado para que um sólido quente nunca pareça lava.
    """
    rgb = PALETTE[world.cells.astype(np.intp) * 3 + world.state]
    hot = (world.temp > 1000) & (world.state == SOLID)
    if hot.any():  # só faz a conta do brilho onde há sólido quente
        glow = np.minimum((world.temp[hot] - 1000) / 2000.0, 0.35)[:, None].astype(np.float32)
        rgb[hot] = rgb[hot] * (1 - glow) + GLOW_COLOR * glow
    return rgb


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


def tools_line(tool: int, paint_temp: float) -> str:
    """Primeira linha da barra: elementos, ferramentas de temperatura e o pincel."""
    def label(i, text):
        return f">{text}<" if i == tool else text

    elements = "  ".join(label(i, t[1]) for i, t in enumerate(ELEMENTS))
    temps = "  ".join(label(len(ELEMENTS) + i, t[1]) for i, t in enumerate(TEMPERATURE_TOOLS))
    action = TOOLS[tool][2]
    if isinstance(action, str):
        brush = f"Shift: 5x ({HEAT_RATE} K/frame)"
    else:
        state = STATE_NAMES[state_for(action, paint_temp)]
        brush = f"pincel: {paint_temp:.0f} K ({state})"
    return f"{elements}  |  {temps}  |  {brush}"


def draw(screen, font, grid_surface, world: World, tool: int, radius: int,
         mouse: tuple[int, int], temp_view: bool, paused: bool, fps: float,
         paint_temp: float = ROOM_TEMP):
    """Desenha a grade, o pincel e a barra inferior."""
    mx, my = mouse
    gx, gy = mx // CELL, my // CELL
    rgb = temperature_colors(world) if temp_view else material_colors(world)
    pygame.surfarray.blit_array(grid_surface, rgb)
    # Escala direto para a tela (sem criar uma superfície nova a cada frame)
    # e só limpa a área da barra; a grade cobre o resto.
    pygame.transform.scale(grid_surface, (GRID_W * CELL, GRID_H * CELL),
                           screen.subsurface((0, 0, GRID_W * CELL, GRID_H * CELL)))
    screen.fill((30, 30, 40), (0, GRID_H * CELL, GRID_W * CELL, HUD_H))
    pygame.draw.circle(screen, (200, 200, 200), (mx, my), max(1, radius * CELL), 1)

    tools_txt = tools_line(tool, paint_temp)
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
    paint_temp = float(ROOM_TEMP)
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
                elif event.key in (pygame.K_UP, pygame.K_DOWN):
                    step = PAINT_STEP * (10 if event.mod & pygame.KMOD_SHIFT else 1)
                    step = step if event.key == pygame.K_UP else -step
                    paint_temp = min(max(paint_temp + step, 0.0), MAX_PAINT_TEMP)
                elif event.key == pygame.K_r:
                    paint_temp = float(ROOM_TEMP)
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
            action = TOOLS[tool][2]
            if buttons[0]:
                rate = HEAT_RATE * (5 if pygame.key.get_mods() & pygame.KMOD_SHIFT else 1)
                if action == "heat":
                    world.heat(gx, gy, rate, radius)
                elif action == "cool":
                    world.heat(gx, gy, -rate, radius)
                else:
                    world.paint(gx, gy, action, radius, density=0.5, temp=paint_temp)
            elif buttons[2]:
                world.erase(gx, gy, radius)

        if not paused:
            world.step()

        draw(screen, font, grid_surface, world, tool, radius, (mx, my),
             temp_view, paused, clock.get_fps(), paint_temp)
        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
