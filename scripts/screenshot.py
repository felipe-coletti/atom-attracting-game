"""Gera um planeta em equilíbrio e salva capturas da tela do jogo.

Uso: python scripts/screenshot.py [pasta] [ticks] [semente] [tamanho]
Padrão: screenshots 1500 1 normal (gera screenshots/planet.png e
screenshots/planet-temperature.png). Tamanhos: normal, grande.
"""
import os
import sys
import time

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import pygame  # noqa: E402

import main  # noqa: E402
from particles import BASALT, DIRT, IRON, LIQUID, OBSIDIAN, SAND, WATER  # noqa: E402
from simulation import World  # noqa: E402

args = sys.argv[1:] + ["screenshots", "1500", "1", "normal"][len(sys.argv) - 1:]
out, ticks, seed, size = args[0], int(args[1]), int(args[2]), args[3]
CX, CY = main.GRID_W // 2, main.GRID_H // 2
# Camadas (material, raio externo em células, densidade do pincel) e raio do
# corpo rochoso (sem o oceano), por tamanho de planeta.
PLANETS = {
    "normal": ([(IRON, 21, 1.0), (BASALT, 26, 1.0), (SAND, 31, 1.0), (DIRT, 35, 1.0),
                (WATER, 47, 0.9)], 35),
    "grande": ([(IRON, 28, 1.0), (BASALT, 40, 1.0), (SAND, 48, 1.0), (DIRT, 54, 1.0),
                (WATER, 66, 0.9)], 54),
}
LAYERS, R_SOLID = PLANETS[size]
CORE_TEMP = 2900        # K no centro; cai em parábola até a superfície
SURFACE_TEMP = 300


BUMPINESS = 0.09        # amplitude das ondulações das camadas (fração do raio)
MIXING = 1.8            # células de mistura aleatória nas fronteiras entre camadas
TEMP_NOISE = 0.12       # variação aleatória da temperatura inicial (fração)
rng = np.random.default_rng(seed)


def wobble():
    """Ondulação de um contorno: soma de ondas de frequências 2 a 7 com fases aleatórias."""
    ks = np.arange(2, 8)
    amps = rng.normal(0, 1, ks.size) / ks
    amps *= BUMPINESS / np.abs(amps).sum()
    phases = rng.uniform(0, 2 * np.pi, ks.size)
    return lambda theta: 1 + np.sum(amps * np.cos(ks * theta + phases))


def initial_temp(r: float) -> float:
    """Perfil parabólico, como o de um corpo aquecido por dentro em equilíbrio."""
    if r >= R_SOLID:
        return SURFACE_TEMP
    t = SURFACE_TEMP + (CORE_TEMP - SURFACE_TEMP) * (1 - (r / R_SOLID) ** 2)
    return t * (1 + rng.normal(0, TEMP_NOISE))


w = World(main.GRID_W, main.GRID_H, seed=seed)
shapes = [wobble() for _ in LAYERS]
r_max = int(LAYERS[-1][1] * (1 + BUMPINESS)) + 2
for x in range(CX - r_max, CX + r_max + 1):
    for y in range(CY - r_max, CY + r_max + 1):
        r = float(np.hypot(x - CX, y - CY))
        theta = float(np.arctan2(y - CY, x - CX))
        jitter = rng.normal(0, MIXING)
        for (material, outer, density), shape in zip(LAYERS, shapes):
            if r + jitter <= outer * shape(theta):
                w.paint(x, y, material, temp=initial_temp(r), density=density)
                break

t0 = time.time()
for i in range(ticks):
    w.step()
o = w.cells == WATER
st = w.cells == BASALT
print(f"{ticks} ticks em {time.time() - t0:.0f}s | água sól/líq/gás:",
      [int(np.sum(w.state[o] == s)) for s in range(3)],
      "| lava:", int(np.sum(w.state[st] == LIQUID)),
      "| ferro líquido:", int(np.sum(w.state[w.cells == IRON] == LIQUID)),
      "| obsidiana:", int(np.sum(w.cells == OBSIDIAN)))

# Cursor sobre o oceano, para a barra inferior mostrar uma célula de água.
xs, ys = np.nonzero(o & (w.state == LIQUID))
k = np.argmin(np.hypot(xs - CX, ys - (CY - r_max)))
mouse = (int(xs[k]) * main.CELL + 2, int(ys[k]) * main.CELL + 2)

os.makedirs(out, exist_ok=True)
pygame.init()
screen = pygame.Surface((main.GRID_W * main.CELL, main.GRID_H * main.CELL + main.HUD_H))
font = pygame.font.Font(None, 20)
grid = pygame.Surface((main.GRID_W, main.GRID_H))
for name, temp_view in (("planet.png", False), ("planet-temperature.png", True)):
    main.draw(screen, font, grid, w, tool=2, radius=0, mouse=mouse,
              temp_view=temp_view, paused=False, fps=60)
    pygame.image.save(screen, os.path.join(out, name))
print("salvo em", out)
