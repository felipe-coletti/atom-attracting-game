"""Atom Attracting Game: um Falling Sand onde a terra não é plana."""
import os

import numpy as np
import pygame

from particles import (
    BASALT, BRINE, CO2, COAL, COLOR, DIAMOND, DIRT, EMPTY, GAS, GLASS, GRAPHITE, IRON,
    MATERIALS, NITROGEN, OBSIDIAN, OIL, OXYGEN, PLANT, ROOM_TEMP, SALT, SAND, SEED, SOLID, STATE_NAMES, WATER,
    state_for,
)
import planets
from simulation import World

GRID_W, GRID_H = 360, 270
CELL = 3
PALETTE_COLS = 10       # elementos por fileira na paleta da barra
PALETTE_ROW_H = 18
TEXT_ROW_H = 14
HUD_H = 2 * PALETTE_ROW_H + 3 * TEXT_ROW_H + 10
CANVAS_SIZE = (GRID_W * CELL, GRID_H * CELL + HUD_H)  # o jogo é desenhado neste tamanho
SCREEN_FRACTION = 0.9   # a janela inicial ocupa no máximo esta fração da tela
FPS = 60
ICON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "icon.png")
HEAT_RATE = 40          # kelvin por frame com a ferramenta de esquentar/esfriar
SPACE_STEP = 10         # kelvin por toque em [ ou ]
PAINT_STEP = 50         # kelvin por toque nas setas (Shift: 10x)
MAX_PAINT_TEMP = 5000
SPACE_COLOR = (4, 4, 8)  # o vazio onde o jogador cria os corpos celestes

# Elementos: os 10 primeiros têm tecla (1 a 9 e 0); todos podem ser escolhidos
# clicando na paleta ou com Tab / Shift+Tab. Q e E são as ferramentas de
# temperatura. (tecla, rótulo, material ou ação)
_NUMBER_KEYS = [pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5,
                pygame.K_6, pygame.K_7, pygame.K_8, pygame.K_9, pygame.K_0]
# "Ar" não é um material: é um pincel que pinta a mistura real de nitrogênio
# (78%) e oxigênio (21%).
AIR_MIX = -1
_ELEMENT_ORDER = [SAND, DIRT, WATER, BRINE, SALT, BASALT, OBSIDIAN, GLASS, IRON, AIR_MIX,
                  NITROGEN, OXYGEN, CO2, SEED, PLANT, OIL, COAL, GRAPHITE, DIAMOND]


def element_name(material: int) -> str:
    return "Ar" if material == AIR_MIX else MATERIALS[material].name


ELEMENTS = []
for _i, _m in enumerate(_ELEMENT_ORDER):
    _key = _NUMBER_KEYS[_i] if _i < len(_NUMBER_KEYS) else None
    _label = f"{(_i + 1) % 10} {element_name(_m)}" if _key else element_name(_m)
    ELEMENTS.append((_key, _label, _m))
TEMPERATURE_TOOLS = [
    (pygame.K_q, "Q Esfriar", "cool"),
    (pygame.K_e, "E Esquentar", "heat"),
]
TOOLS = ELEMENTS + TEMPERATURE_TOOLS

HELP = ("Esq: usar  Dir: apagar  Roda: tamanho  Tab: elemento  Cima/Baixo: temp. (Shift 10x)  "
        "R: 293 K  [ ]: espaço  T: visão  Espaço: pausa  C: limpa  P: planeta de exemplo")


# Paleta indexada por material * 3 + estado; o vácuo (material 0) tem a cor do espaço.
PALETTE = COLOR.reshape(-1, 3).copy()
PALETTE[EMPTY * 3:EMPTY * 3 + 3] = SPACE_COLOR
GLOW_COLOR = np.array([200, 60, 40], dtype=np.float32)
FLAME_COLOR = np.array([255, 165, 50], dtype=np.float32)


def material_colors(world: World) -> np.ndarray:
    """Cor de cada material/estado; sólidos quentes ganham um leve tom avermelhado.

    O brilho é limitado para que um sólido quente nunca pareça lava.
    """
    rgb = PALETTE[world.cells.astype(np.intp) * 3 + world.state]
    hot = (world.temp > 1000) & (world.state == SOLID)
    if hot.any():  # só faz a conta do brilho onde há sólido quente
        glow = np.minimum((world.temp[hot] - 1000) / 2000.0, 0.35)[:, None].astype(np.float32)
        rgb[hot] = rgb[hot] * (1 - glow) + GLOW_COLOR * glow
    # Gás muito quente brilha como chama: é assim que o fogo aparece.
    flame = (world.temp > 700) & (world.state == GAS) & (world.cells != EMPTY)
    if flame.any():
        f = np.minimum((world.temp[flame] - 700) / 800.0, 0.9)[:, None].astype(np.float32)
        rgb[flame] = rgb[flame] * (1 - f) + FLAME_COLOR * f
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


def palette_rects() -> list[pygame.Rect]:
    """Retângulo clicável de cada elemento na paleta da barra inferior."""
    width = GRID_W * CELL // PALETTE_COLS
    y0 = GRID_H * CELL + 4
    return [pygame.Rect((i % PALETTE_COLS) * width, y0 + (i // PALETTE_COLS) * PALETTE_ROW_H,
                        width, PALETTE_ROW_H) for i in range(len(ELEMENTS))]


def _painted(material: int) -> int:
    """Material que representa o elemento na paleta (o ar aparece como nitrogênio)."""
    return NITROGEN if material == AIR_MIX else material


def paint(world: World, gx: int, gy: int, material: int, radius: int, temp: float):
    """Pinta o elemento; o "Ar" pinta a mistura de nitrogênio e oxigênio."""
    if material == AIR_MIX:
        world.paint(gx, gy, NITROGEN, radius, density=0.5 * 0.79, temp=temp)
        world.paint(gx, gy, OXYGEN, radius, density=0.5 * 0.21 / (1 - 0.5 * 0.79), temp=temp)
    else:
        world.paint(gx, gy, material, radius, density=0.5, temp=temp)


def tools_line(tool: int, paint_temp: float) -> str:
    """Linha das ferramentas de temperatura e do pincel."""
    temps = "  ".join(f">{t[1]}<" if len(ELEMENTS) + i == tool else t[1]
                      for i, t in enumerate(TEMPERATURE_TOOLS))
    action = TOOLS[tool][2]
    if isinstance(action, str):
        brush = f"Shift: 5x ({HEAT_RATE} K/frame)"
    else:
        state = STATE_NAMES[state_for(_painted(action), paint_temp)]
        brush = f"pincel: {element_name(action)} a {paint_temp:.0f} K ({state})"
    return f"{temps}   |   {brush}"


_PALETTE_FONT = None
_PALETTE_CACHE = {}  # (ferramenta, temperatura do pincel) -> superfície já desenhada


def draw_palette(screen, tool: int, paint_temp: float):
    """Desenha a paleta; ela só é refeita quando a ferramenta ou o pincel mudam."""
    key = (tool, paint_temp)
    if key not in _PALETTE_CACHE:
        _PALETTE_CACHE.clear()
        rects = palette_rects()
        top = rects[0].y
        surface = pygame.Surface((GRID_W * CELL, rects[-1].bottom - top))
        surface.fill((30, 30, 40))
        _render_palette(surface, tool, paint_temp, top)
        _PALETTE_CACHE[key] = (surface, top)
    surface, top = _PALETTE_CACHE[key]
    screen.blit(surface, (0, top))


def _render_palette(screen, tool: int, paint_temp: float, top: int):
    """Amostra de cor e nome de cada elemento; a cor é a do estado em que ele nasce."""
    global _PALETTE_FONT
    if _PALETTE_FONT is None:
        _PALETTE_FONT = pygame.font.Font(None, 18)
    font = _PALETTE_FONT
    for i, (rect, (_, label, material)) in enumerate(zip(palette_rects(), ELEMENTS)):
        rect = rect.move(0, -top)
        shown = _painted(material)
        color = COLOR[shown, state_for(shown, paint_temp)]
        swatch = pygame.Rect(rect.x + 3, rect.y + 3, 10, 10)
        pygame.draw.rect(screen, [int(c) for c in color], swatch)
        if i == tool:
            pygame.draw.rect(screen, (230, 230, 230), rect.inflate(-2, 0), 1)
        text_color = (240, 240, 240) if i == tool else (175, 175, 185)
        screen.blit(font.render(label, True, text_color), (rect.x + 16, rect.y + 2))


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

    draw_palette(screen, tool, paint_temp)
    info = f"espaço: {world.space_temp:.0f} K   {world.count()} partículas  {fps:.0f} fps"
    if 0 <= gx < GRID_W and 0 <= gy < GRID_H:
        info = f"{describe_cell(world, gx, gy)}   {info}"
    if paused:
        info += "   PAUSADO"
    y0 = GRID_H * CELL + 2 * PALETTE_ROW_H + 8
    screen.blit(font.render(tools_line(tool, paint_temp), True, (230, 230, 230)), (6, y0))
    screen.blit(font.render(info, True, (190, 190, 200)), (6, y0 + TEXT_ROW_H))
    screen.blit(font.render(HELP, True, (130, 130, 145)), (6, y0 + 2 * TEXT_ROW_H))


def fit_rect(window_size: tuple[int, int]) -> pygame.Rect:
    """Maior retângulo centralizado na janela com as proporções da tela do jogo."""
    (w, h), (cw, ch) = window_size, CANVAS_SIZE
    scale = min(w / cw, h / ch)
    size = max(1, round(cw * scale)), max(1, round(ch * scale))
    return pygame.Rect((w - size[0]) // 2, (h - size[1]) // 2, *size)


def to_canvas(pos: tuple[int, int], view: pygame.Rect) -> tuple[int, int]:
    """Converte uma posição na janela (mouse) para uma posição na tela do jogo."""
    return ((pos[0] - view.x) * CANVAS_SIZE[0] // view.w,
            (pos[1] - view.y) * CANVAS_SIZE[1] // view.h)


def initial_window_size() -> tuple[int, int]:
    """O tamanho da tela do jogo, reduzido se não couber no monitor."""
    sw, sh = pygame.display.get_desktop_sizes()[0]
    limit = int(sw * SCREEN_FRACTION), int(sh * SCREEN_FRACTION)
    if CANVAS_SIZE[0] <= limit[0] and CANVAS_SIZE[1] <= limit[1]:
        return CANVAS_SIZE
    return fit_rect(limit).size


def present(window, canvas, view: pygame.Rect):
    """Copia a tela do jogo para a janela, na escala certa, com barras em volta se preciso."""
    window.fill((0, 0, 0))
    if view.size == canvas.get_size():
        window.blit(canvas, view)
    else:
        window.blit(pygame.transform.smoothscale(canvas, view.size), view)


def main():
    pygame.init()
    pygame.display.set_icon(pygame.image.load(ICON))  # precisa vir antes de set_mode
    # Tamanho fixo (sem RESIZABLE): gerenciadores em mosaico deixam essas janelas flutuarem.
    pygame.display.set_mode(initial_window_size())
    canvas = pygame.Surface(CANVAS_SIZE).convert()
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
        view = fit_rect(pygame.display.get_window_size())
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
                elif event.key == pygame.K_p:
                    world = planets.build("terra", GRID_W, GRID_H)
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
                elif event.key == pygame.K_TAB:
                    step = -1 if event.mod & pygame.KMOD_SHIFT else 1
                    current = tool if tool < len(ELEMENTS) else -step
                    tool = (current + step) % len(ELEMENTS)
                for i, (key, *_rest) in enumerate(TOOLS):
                    if key is not None and event.key == key:
                        tool = i
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                pos = to_canvas(event.pos, view)
                for i, rect in enumerate(palette_rects()):
                    if rect.collidepoint(pos):
                        tool = i
            elif event.type == pygame.MOUSEWHEEL:
                radius = max(0, min(radius + event.y, 20))

        buttons = pygame.mouse.get_pressed()
        mx, my = to_canvas(pygame.mouse.get_pos(), view)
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
                    paint(world, gx, gy, action, radius, paint_temp)
            elif buttons[2]:
                world.erase(gx, gy, radius)

        if not paused:
            world.step()

        draw(canvas, font, grid_surface, world, tool, radius, (mx, my),
             temp_view, paused, clock.get_fps(), paint_temp)
        window = pygame.display.get_surface()
        present(window, canvas, fit_rect(window.get_size()))
        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
