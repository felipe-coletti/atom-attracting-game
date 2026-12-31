"""Measures the performance of the simulation and of the drawing in fixed scenarios.

Usage: python scripts/benchmark.py [ticks]

Each scenario is prepared, runs a few warm-up ticks and then has the time of the
simulation tick and of drawing one frame measured (without opening a window).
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
from particles import BASALT, DIRT, IRON, SAND, WATER  # noqa: E402
from world import World  # noqa: E402


W, H = game.GRID_W, game.GRID_H
CX, CY = W // 2, H // 2


def layered_planet(layers, seed=1, r_solid=None, core_temp=2900, space_temp=3.0):
    """Planet in concentric layers (material, radius, brush density), already with
    a hot interior."""
    w = World(W, H, seed=seed, space_temp=space_temp)
    r_solid = r_solid or layers[-2][1]
    for x in range(W):
        for y in range(H):
            r = float(np.hypot(x - CX, y - CY))
            for material, outer, *density in layers:
                if r <= outer:
                    t = 290 + (core_temp - 290) * max(0.0, 1 - (r / r_solid) ** 2)
                    w.paint(x, y, material, temp=t, density=density[0] if density else 1.0)
                    break
    return w


def balanced_planet():
    """A planet in layers, settled for 300 ticks."""
    w = layered_planet([(IRON, 21), (BASALT, 26), (SAND, 31), (DIRT, 35), (WATER, 47)])
    for _ in range(300):
        w.step()
    return w


def big_planet():
    """A large planet in layers, settled for 100 ticks."""
    w = layered_planet([(IRON, 28), (BASALT, 40), (SAND, 48), (DIRT, 54), (WATER, 64)])
    for _ in range(100):
        w.step()
    return w


def earth_planet():
    """The sample planet (P key in the game), with every element."""
    w = planets.build("earth", W, H)
    for _ in range(150):
        w.step()
    return w


def collapsing_cloud():
    """Particles scattered at random, still falling into each other."""
    w = World(W, H, seed=2)
    rng = np.random.default_rng(2)
    materials = [BASALT, SAND, DIRT, WATER, IRON]
    for _ in range(8000):
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        w.paint(x, y, materials[int(rng.integers(0, len(materials)))])
    for _ in range(5):
        w.step()
    return w


SCENARIOS = [
    ("balanced planet", balanced_planet),
    ("collapsing cloud", collapsing_cloud),
    ("big planet", big_planet),
    ("Earth planet", earth_planet),
]


def measure(world, ticks, screen, font, grid):
    """Milliseconds of a tick and of drawing a frame, on average."""
    times = {"tick": [], "draw": []}
    for _ in range(ticks):
        t0 = time.perf_counter()
        world.step()
        times["tick"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        game.draw(screen, font, grid, world, 2, 3, (400, 300), False, False, 60.0)
        times["draw"].append(time.perf_counter() - t0)

    # Trimmed mean (without the extreme 10% on each side): includes the ticks that
    # recompute the pressure, but resists spikes from other processes on the machine.
    def trimmed(v):
        v = np.sort(v)
        cut = len(v) // 10
        return float(v[cut : len(v) - cut].mean()) * 1000

    return {k: trimmed(v) for k, v in times.items()}


def main_benchmark():
    """Measures every scenario and prints the results."""
    ticks = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    pygame.init()
    screen = pygame.Surface((W * game.CELL, H * game.CELL + game.HUD_H))
    font = pygame.font.Font(None, 20)
    grid = pygame.Surface((W, H))
    for name, build in SCENARIOS:
        world = build()
        n = world.count()
        ms = measure(world, ticks, screen, font, grid)
        frame = sum(ms.values())
        detail = "  ".join(f"{k} {v:4.1f}" for k, v in ms.items())
        print(f"{name:>20} ({n:>5} particles): {frame:5.1f} ms/frame = {1000 / frame:4.0f} fps  |  {detail}")


if __name__ == "__main__":
    main_benchmark()
