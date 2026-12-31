"""Builds a ready-made planet, simulates it for a bit and saves screenshots of the game.

Usage: python scripts/screenshot.py [folder] [ticks] [seed] [planet]
Default: screenshots 600 1 earth (writes screenshots/planet.png and
screenshots/planet-temperature.png). Planets: those in planets.PLANETS
(earth, normal, big).
"""

import os
import sys
import time


os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np  # noqa: E402
import pygame  # noqa: E402

import game  # noqa: E402
import planets  # noqa: E402
from particles import BRINE, EMPTY, LIQUID, MATERIALS, STATE_NAMES, WATER  # noqa: E402


args = sys.argv[1:] + ["screenshots", "600", "1", "earth"][len(sys.argv) - 1 :]
out, ticks, seed, name = args[0], int(args[1]), int(args[2]), args[3]

t0 = time.time()
w = planets.build(name, game.GRID_W, game.GRID_H, seed)
for _ in range(ticks):
    w.step()
print(f"{name}: {w.count()} particles, {ticks} ticks in {time.time() - t0:.0f}s")
counts = []
for m, material in MATERIALS.items():
    for s in range(3):
        n = int(((w.cells == m) & (w.state == s)).sum())
        if n:
            counts.append(f"{material.phase(s).name} ({STATE_NAMES[s]}): {n}")
print("  " + " | ".join(counts))

# Cursor over the water, so that the bottom bar shows an ocean cell.
water = ((w.cells == WATER) | (w.cells == BRINE)) & (w.state == LIQUID)
xs, ys = np.nonzero(water if water.any() else w.cells != EMPTY)
k = np.argmin(ys)
mouse = (int(xs[k]) * game.CELL + 1, int(ys[k]) * game.CELL + 1)

os.makedirs(out, exist_ok=True)
pygame.init()
screen = pygame.Surface((game.GRID_W * game.CELL, game.GRID_H * game.CELL + game.HUD_H))
font = pygame.font.Font(None, 20)
grid = pygame.Surface((game.GRID_W, game.GRID_H))
for filename, temp_view in (("planet.png", False), ("planet-temperature.png", True)):
    game.draw(screen, font, grid, w, tool=2, radius=0, mouse=mouse, temp_view=temp_view, paused=False, fps=60)
    pygame.image.save(screen, os.path.join(out, filename))
print("saved to", out)
