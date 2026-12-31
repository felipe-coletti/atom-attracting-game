"""Atom Attracting Game: a Falling Sand where the earth isn't flat."""

import random

import numpy as np
import pygame

import planets
from particles import (
    BASALT,
    BRINE,
    CO2,
    COAL,
    COLOR,
    DIAMOND,
    DIRT,
    EMPTY,
    GAS,
    GLASS,
    GRAPHITE,
    IRON,
    MATERIALS,
    NITROGEN,
    OBSIDIAN,
    OIL,
    OXYGEN,
    PLANT,
    ROOM_TEMP,
    SALT,
    SAND,
    SEED,
    SOLID,
    STATE_NAMES,
    WATER,
    state_for,
)
from resources import ASSETS
from settings import (
    CANVAS_SIZE,
    CELL,
    FPS,
    GRID_H,
    GRID_W,
    HEAT_RATE,
    HUD_H,
    MAX_PAINT_TEMP,
    PAINT_STEP,
    PALETTE_COLS,
    PALETTE_ROW_H,
    SCREEN_FRACTION,
    SPACE_COLOR,
    SPACE_STEP,
    TEXT_ROW_H,
    TITLE,
)
from world import World


ICON = ASSETS / "icon.png"

# Elements: the first 10 have a key (1 to 9 and 0); all of them can be picked by
# clicking on the palette or with Tab / Shift+Tab. Q and E are the temperature
# tools. (key, label, material or action)
_NUMBER_KEYS = [
    pygame.K_1,
    pygame.K_2,
    pygame.K_3,
    pygame.K_4,
    pygame.K_5,
    pygame.K_6,
    pygame.K_7,
    pygame.K_8,
    pygame.K_9,
    pygame.K_0,
]
# "Air" is not a material: it is a brush that paints the real mixture of nitrogen
# (78%) and oxygen (21%).
AIR_MIX = -1
_ELEMENT_ORDER = [
    SAND,
    DIRT,
    WATER,
    BRINE,
    SALT,
    BASALT,
    OBSIDIAN,
    GLASS,
    IRON,
    AIR_MIX,
    NITROGEN,
    OXYGEN,
    CO2,
    SEED,
    PLANT,
    OIL,
    COAL,
    GRAPHITE,
    DIAMOND,
]


def element_name(material: int) -> str:
    """The name the palette shows for the element."""
    return "Air" if material == AIR_MIX else MATERIALS[material].name


ELEMENTS = []
for _i, _m in enumerate(_ELEMENT_ORDER):
    _key = _NUMBER_KEYS[_i] if _i < len(_NUMBER_KEYS) else None
    _label = f"{(_i + 1) % 10} {element_name(_m)}" if _key else element_name(_m)
    ELEMENTS.append((_key, _label, _m))
TEMPERATURE_TOOLS = [
    (pygame.K_q, "Q Cool", "cool"),
    (pygame.K_e, "E Heat", "heat"),
]
TOOLS = ELEMENTS + TEMPERATURE_TOOLS

HELP = (
    "Left: use  Right: erase  Wheel: size  Tab: element  Up/Down: temp. (Shift 10x)  "
    "R: 293 K  [ ]: space temp.  T: view  Space: pause  C: clear  P: sample planet"
)


# Palette indexed by material * 3 + state; vacuum (material 0) has the color of space.
PALETTE = COLOR.reshape(-1, 3).copy()
PALETTE[EMPTY * 3 : EMPTY * 3 + 3] = SPACE_COLOR
GLOW_COLOR = np.array([200, 60, 40], dtype=np.float32)
FLAME_COLOR = np.array([255, 165, 50], dtype=np.float32)


def material_colors(world: World) -> np.ndarray:
    """Color of each material/state; hot solids get a slight reddish tint.

    The glow is limited so that a hot solid never looks like lava.
    """
    rgb = PALETTE[world.cells.astype(np.intp) * 3 + world.state]
    hot = (world.temp > 1000) & (world.state == SOLID)
    if hot.any():  # only computes the glow where there are hot solids
        glow = np.minimum((world.temp[hot] - 1000) / 2000.0, 0.35)[:, None].astype(np.float32)
        rgb[hot] = rgb[hot] * (1 - glow) + GLOW_COLOR * glow
    # Very hot gas glows like a flame: this is how fire shows up.
    flame = (world.temp > 700) & (world.state == GAS) & (world.cells != EMPTY)
    if flame.any():
        f = np.minimum((world.temp[flame] - 700) / 800.0, 0.9)[:, None].astype(np.float32)
        rgb[flame] = rgb[flame] * (1 - f) + FLAME_COLOR * f
    return rgb


def temperature_colors(world: World) -> np.ndarray:
    """Blue (cold) -> gray (~290 K) -> red -> yellow -> white (very hot)."""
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
    """What the bottom bar says about the cell under the cursor."""
    material = int(world.cells[gx, gy])
    if material == EMPTY:
        return "vacuum"
    m = MATERIALS[material]
    state = int(world.state[gx, gy])
    t = float(world.temp[gx, gy])
    celsius = round(t - 273.15) + 0  # + 0 avoids "-0"
    return (
        f"{m.phase(state).name} ({STATE_NAMES[state]}, {t:.0f} K = {celsius} °C, "
        f"melts at {world.melt[gx, gy]:.0f} K, depth {world.depth[gx, gy]})"
    )


def palette_rects() -> list[pygame.Rect]:
    """Clickable rectangle of each element in the palette of the bottom bar."""
    width = GRID_W * CELL // PALETTE_COLS
    y0 = GRID_H * CELL + 4
    return [
        pygame.Rect((i % PALETTE_COLS) * width, y0 + (i // PALETTE_COLS) * PALETTE_ROW_H, width, PALETTE_ROW_H)
        for i in range(len(ELEMENTS))
    ]


def _painted(material: int) -> int:
    """Material that represents the element in the palette (air shows up as nitrogen)."""
    return NITROGEN if material == AIR_MIX else material


def paint(world: World, gx: int, gy: int, material: int, radius: int, temp: float):
    """Paints the element; "Air" paints the mixture of nitrogen and oxygen."""
    if material == AIR_MIX:
        world.paint(gx, gy, NITROGEN, radius, density=0.5 * 0.79, temp=temp)
        world.paint(gx, gy, OXYGEN, radius, density=0.5 * 0.21 / (1 - 0.5 * 0.79), temp=temp)
    else:
        world.paint(gx, gy, material, radius, density=0.5, temp=temp)


def tools_line(tool: int, paint_temp: float) -> str:
    """Line with the temperature tools and the brush."""
    temps = "  ".join(f">{t[1]}<" if len(ELEMENTS) + i == tool else t[1] for i, t in enumerate(TEMPERATURE_TOOLS))
    action = TOOLS[tool][2]
    if isinstance(action, str):
        brush = f"Shift: 5x ({HEAT_RATE} K/frame)"
    else:
        state = STATE_NAMES[state_for(_painted(action), paint_temp)]
        brush = f"brush: {element_name(action)} at {paint_temp:.0f} K ({state})"
    return f"{temps}   |   {brush}"


_PALETTE_FONT = None
_PALETTE_CACHE = {}  # (tool, brush temperature) -> already drawn surface


def draw_palette(screen, tool: int, paint_temp: float):
    """Draws the palette; it is only redone when the tool or the brush changes."""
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
    """Color swatch and name of each element; the color is that of the state it is created in."""
    global _PALETTE_FONT
    if _PALETTE_FONT is None:
        _PALETTE_FONT = pygame.font.Font(None, 18)
    font = _PALETTE_FONT
    for i, (rect, (_, label, material)) in enumerate(zip(palette_rects(), ELEMENTS, strict=True)):
        rect = rect.move(0, -top)
        shown = _painted(material)
        color = COLOR[shown, state_for(shown, paint_temp)]
        swatch = pygame.Rect(rect.x + 3, rect.y + 3, 10, 10)
        pygame.draw.rect(screen, [int(c) for c in color], swatch)
        if i == tool:
            pygame.draw.rect(screen, (230, 230, 230), rect.inflate(-2, 0), 1)
        text_color = (240, 240, 240) if i == tool else (175, 175, 185)
        screen.blit(font.render(label, True, text_color), (rect.x + 16, rect.y + 2))


def draw(
    screen,
    font,
    grid_surface,
    world: World,
    tool: int,
    radius: int,
    mouse: tuple[int, int],
    temp_view: bool,
    paused: bool,
    fps: float,
    paint_temp: float = ROOM_TEMP,
):
    """Draws the grid, the brush and the bottom bar."""
    mx, my = mouse
    gx, gy = mx // CELL, my // CELL
    rgb = temperature_colors(world) if temp_view else material_colors(world)
    pygame.surfarray.blit_array(grid_surface, rgb)
    # Scale straight to the screen (without creating a new surface every frame)
    # and only clear the bar area; the grid covers the rest.
    pygame.transform.scale(
        grid_surface, (GRID_W * CELL, GRID_H * CELL), screen.subsurface((0, 0, GRID_W * CELL, GRID_H * CELL))
    )
    screen.fill((30, 30, 40), (0, GRID_H * CELL, GRID_W * CELL, HUD_H))
    pygame.draw.circle(screen, (200, 200, 200), (mx, my), max(1, radius * CELL), 1)

    draw_palette(screen, tool, paint_temp)
    info = f"space: {world.space_temp:.0f} K   {world.count()} particles  {fps:.0f} fps"
    if 0 <= gx < GRID_W and 0 <= gy < GRID_H:
        info = f"{describe_cell(world, gx, gy)}   {info}"
    if paused:
        info += "   PAUSED"
    y0 = GRID_H * CELL + 2 * PALETTE_ROW_H + 8
    screen.blit(font.render(tools_line(tool, paint_temp), True, (230, 230, 230)), (6, y0))
    screen.blit(font.render(info, True, (190, 190, 200)), (6, y0 + TEXT_ROW_H))
    screen.blit(font.render(HELP, True, (130, 130, 145)), (6, y0 + 2 * TEXT_ROW_H))


def fit_rect(window_size: tuple[int, int]) -> pygame.Rect:
    """Largest centered rectangle in the window with the proportions of the canvas."""
    (w, h), (cw, ch) = window_size, CANVAS_SIZE
    scale = min(w / cw, h / ch)
    size = max(1, round(cw * scale)), max(1, round(ch * scale))
    return pygame.Rect((w - size[0]) // 2, (h - size[1]) // 2, *size)


def to_canvas(pos: tuple[int, int], view: pygame.Rect) -> tuple[int, int]:
    """Converts a window position (mouse) to a canvas position."""
    return ((pos[0] - view.x) * CANVAS_SIZE[0] // view.w, (pos[1] - view.y) * CANVAS_SIZE[1] // view.h)


def initial_window_size() -> tuple[int, int]:
    """The canvas size, reduced if it does not fit on the screen."""
    sw, sh = pygame.display.get_desktop_sizes()[0]
    limit = int(sw * SCREEN_FRACTION), int(sh * SCREEN_FRACTION)
    if CANVAS_SIZE[0] <= limit[0] and CANVAS_SIZE[1] <= limit[1]:
        return CANVAS_SIZE
    return fit_rect(limit).size


def present(window, canvas, view: pygame.Rect):
    """Copies the canvas to the window, scaled to fit, with bars around it if needed."""
    window.fill((0, 0, 0))
    if view.size == canvas.get_size():
        window.blit(canvas, view)
    else:
        window.blit(pygame.transform.smoothscale(canvas, view.size), view)


class Game:
    """The window and the loop around a world.

    Without a seed, one is drawn; the window's title shows it, so the game can
    be played again. The world advances one tick per frame, whatever the
    frame's length: a tick of a large planet can take longer than a frame, and
    catching up would only slow the frames further.
    """

    def __init__(self, seed=None):
        self.seed = random.randrange(2**32) if seed is None else seed

        pygame.display.set_icon(pygame.image.load(ICON))  # must come before set_mode
        # Fixed size (not RESIZABLE): tiling window managers let such windows float.
        pygame.display.set_mode(initial_window_size())
        self.canvas = pygame.Surface(CANVAS_SIZE).convert()
        pygame.display.set_caption(f"{TITLE} - Seed {self.seed}")
        self.font = pygame.font.Font(None, 20)
        self.clock = pygame.time.Clock()

        self.world = World(GRID_W, GRID_H, seed=self.seed)
        self.grid_surface = pygame.Surface((GRID_W, GRID_H))
        self.tool = 0
        self.radius = 3
        self.paint_temp = float(ROOM_TEMP)
        self.paused = False
        self.temp_view = False
        self.running = True

    def run(self):
        """Plays until the player quits."""
        while self.running:
            view = fit_rect(pygame.display.get_window_size())
            self.handle_events(view)
            mouse = self.use_tools(view)
            self.advance()
            self.draw(mouse)
            self.clock.tick(FPS)

    def handle_events(self, view: pygame.Rect):
        """Takes what the player and the system did since the last frame."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                self.press(event)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                pos = to_canvas(event.pos, view)
                for i, rect in enumerate(palette_rects()):
                    if rect.collidepoint(pos):
                        self.tool = i
            elif event.type == pygame.MOUSEWHEEL:
                self.radius = max(0, min(self.radius + event.y, 20))

    def press(self, event):
        """Does what a key does."""
        world = self.world
        if event.key == pygame.K_ESCAPE:
            self.running = False
        elif event.key == pygame.K_SPACE:
            self.paused = not self.paused
        elif event.key == pygame.K_t:
            self.temp_view = not self.temp_view
        elif event.key == pygame.K_c:
            # Cleared, it starts again from its seed.
            self.world = World(GRID_W, GRID_H, seed=self.seed, space_temp=world.space_temp)
        elif event.key == pygame.K_p:
            self.world = planets.build("earth", GRID_W, GRID_H)
        elif event.key == pygame.K_LEFTBRACKET:
            world.space_temp = max(0.0, world.space_temp - SPACE_STEP)
        elif event.key == pygame.K_RIGHTBRACKET:
            world.space_temp = min(1000.0, world.space_temp + SPACE_STEP)
        elif event.key in (pygame.K_UP, pygame.K_DOWN):
            step = PAINT_STEP * (10 if event.mod & pygame.KMOD_SHIFT else 1)
            step = step if event.key == pygame.K_UP else -step
            self.paint_temp = min(max(self.paint_temp + step, 0.0), MAX_PAINT_TEMP)
        elif event.key == pygame.K_r:
            self.paint_temp = float(ROOM_TEMP)
        elif event.key == pygame.K_TAB:
            step = -1 if event.mod & pygame.KMOD_SHIFT else 1
            current = self.tool if self.tool < len(ELEMENTS) else -step
            self.tool = (current + step) % len(ELEMENTS)
        for i, (key, *_rest) in enumerate(TOOLS):
            if key is not None and event.key == key:
                self.tool = i

    def use_tools(self, view: pygame.Rect) -> tuple[int, int]:
        """Paints, erases, heats or cools under the held mouse; returns where it is on the canvas."""
        buttons = pygame.mouse.get_pressed()
        mx, my = to_canvas(pygame.mouse.get_pos(), view)
        gx, gy = mx // CELL, my // CELL
        if 0 <= gx < GRID_W and 0 <= gy < GRID_H:
            action = TOOLS[self.tool][2]
            if buttons[0]:
                rate = HEAT_RATE * (5 if pygame.key.get_mods() & pygame.KMOD_SHIFT else 1)
                if action == "heat":
                    self.world.heat(gx, gy, rate, self.radius)
                elif action == "cool":
                    self.world.heat(gx, gy, -rate, self.radius)
                else:
                    paint(self.world, gx, gy, action, self.radius, self.paint_temp)
            elif buttons[2]:
                self.world.erase(gx, gy, self.radius)
        return mx, my

    def advance(self):
        """Advances the world by one tick, unless paused."""
        if not self.paused:
            self.world.step()

    def draw(self, mouse: tuple[int, int]):
        """Draws the world and the bar, scaled to the window."""
        draw(
            self.canvas,
            self.font,
            self.grid_surface,
            self.world,
            self.tool,
            self.radius,
            mouse,
            self.temp_view,
            self.paused,
            self.clock.get_fps(),
            self.paint_temp,
        )
        window = pygame.display.get_surface()
        present(window, self.canvas, fit_rect(window.get_size()))
        pygame.display.flip()
