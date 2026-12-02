"""Gera um planeta em equilíbrio e salva capturas da tela do jogo.

Uso: python scripts/screenshot.py [pasta] [ticks] [semente] [tamanho]
Padrão: screenshots 1500 1 normal (gera screenshots/planet.png e
screenshots/planet-temperature.png). Planetas: normal, grande e vivo (com relevo,
oceano raso de água salgada, atmosfera e sementes).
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
from particles import (  # noqa: E402
    AIR, BASALT, BRINE, COAL, DIRT, IRON, LIQUID, OBSIDIAN, OIL, PLANT, SAND, SEED, WATER,
)
from simulation import World  # noqa: E402

args = sys.argv[1:] + ["screenshots", "1500", "1", "normal"][len(sys.argv) - 1:]
out, ticks, seed, size = args[0], int(args[1]), int(args[2]), args[3]
CX, CY = main.GRID_W // 2, main.GRID_H // 2
# Camadas (material, raio externo em células, densidade do pincel, ondulação),
# raio do corpo rochoso (sem oceano e atmosfera), sementes espalhadas
# (densidade numa casca logo acima do corpo rochoso), temperatura no centro e
# variação aleatória da temperatura inicial e temperatura do espaço (que faz o
# papel do Sol: com 3 K a superfície congela), por planeta.
# Raios pensados para uma grade de 150 células de altura; escalam com a grade.
PLANETS = {
    "normal": ([(IRON, 21, 1.0, 0.09), (BASALT, 26, 1.0, 0.09), (SAND, 31, 1.0, 0.09),
                (DIRT, 35, 1.0, 0.09), (WATER, 47, 0.9, 0.09)], 35, 0.0, 2900, 0.12, 3),
    "grande": ([(IRON, 28, 1.0, 0.09), (BASALT, 40, 1.0, 0.09), (SAND, 48, 1.0, 0.09),
                (DIRT, 54, 1.0, 0.09), (WATER, 66, 0.9, 0.09)], 54, 0.0, 2900, 0.12, 3),
    # Relevo forte no basalto (montanhas que podem virar ilhas), terra por cima,
    # oceano raso de água salgada e atmosfera.
    "vivo": ([(IRON, 18, 1.0, 0.09), (BASALT, 38, 1.0, 0.16), (DIRT, 41, 1.0, 0.16),
              (BRINE, 44, 0.9, 0.04), (AIR, 56, 0.3, 0.04)], 41, 0.04, 1900, 0.02, 260),
}
SCALE = main.GRID_H / 150
LAYERS = [(m, r * SCALE, d, b) for m, r, d, b in PLANETS[size][0]]
R_SOLID = PLANETS[size][1] * SCALE
SEED_DENSITY, CORE_TEMP, TEMP_NOISE, SPACE = PLANETS[size][2:]
SURFACE_TEMP = 290      # a temperatura cai em parábola do centro até aqui


MIXING = 1.8            # células de mistura aleatória nas fronteiras entre camadas
rng = np.random.default_rng(seed)


def wobble(bumpiness):
    """Ondulação de um contorno: soma de ondas de frequências 2 a 7 com fases aleatórias.

    `bumpiness` é a amplitude total, como fração do raio.
    """
    ks = np.arange(2, 8)
    amps = rng.normal(0, 1, ks.size) / ks
    amps *= bumpiness / np.abs(amps).sum()
    phases = rng.uniform(0, 2 * np.pi, ks.size)
    return lambda theta: 1 + np.sum(amps * np.cos(ks * theta + phases))


def initial_temp(r: float) -> float:
    """Perfil parabólico, como o de um corpo aquecido por dentro em equilíbrio."""
    if r >= R_SOLID:
        return SURFACE_TEMP
    t = SURFACE_TEMP + (CORE_TEMP - SURFACE_TEMP) * (1 - (r / R_SOLID) ** 2)
    return t * (1 + rng.normal(0, TEMP_NOISE))


w = World(main.GRID_W, main.GRID_H, seed=seed, space_temp=SPACE)
shapes = [wobble(b) for *_, b in LAYERS]
r_max = int(max(r * (1 + b) for _, r, _, b in LAYERS)) + 2
for x in range(CX - r_max, CX + r_max + 1):
    for y in range(CY - r_max, CY + r_max + 1):
        r = float(np.hypot(x - CX, y - CY))
        theta = float(np.arctan2(y - CY, x - CX))
        jitter = rng.normal(0, MIXING)
        for (material, outer, density, _), shape in zip(LAYERS, shapes):
            if r + jitter <= outer * shape(theta):
                w.paint(x, y, material, temp=initial_temp(r), density=density)
                break
        # Sementes numa casca acima do corpo rochoso: caem na terra ou boiam.
        if SEED_DENSITY and R_SOLID * 1.05 <= r <= R_SOLID * 1.3:
            w.paint(x, y, SEED, temp=SURFACE_TEMP, density=SEED_DENSITY)

t0 = time.time()
for i in range(ticks):
    w.step()
o = (w.cells == WATER) | (w.cells == BRINE)
st = w.cells == BASALT
print(f"{ticks} ticks em {time.time() - t0:.0f}s | água (doce e salgada) sól/líq/gás:",
      [int(np.sum(w.state[o] == s)) for s in range(3)],
      "| lava:", int(np.sum(w.state[st] == LIQUID)),
      "| ferro líquido:", int(np.sum(w.state[w.cells == IRON] == LIQUID)),
      "| obsidiana:", int(np.sum(w.cells == OBSIDIAN)),
      "| ar:", int(np.sum(w.cells == AIR)), "| plantas:", int(np.sum(w.cells == PLANT)),
      "| sementes:", int(np.sum(w.cells == SEED)), "| petróleo:", int(np.sum(w.cells == OIL)),
      "| carvão:", int(np.sum(w.cells == COAL)))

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
