"""Mede o desempenho da simulação e do desenho em cenários fixos.

Uso: python scripts/benchmark.py [ticks]

Cada cenário é preparado, roda alguns ticks de aquecimento e depois mede o
tempo mediano de cada etapa do tick e do desenho de um frame (sem abrir janela).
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
from particles import BASALT, DIRT, IRON, SAND, WATER  # noqa: E402
from simulation import World  # noqa: E402

W, H = main.GRID_W, main.GRID_H
CX, CY = W // 2, H // 2


def layered_planet(layers, seed=1):
    """Planeta em camadas concêntricas, já com interior quente."""
    w = World(W, H, seed=seed)
    r_solid = layers[-2][1]
    for x in range(W):
        for y in range(H):
            r = float(np.hypot(x - CX, y - CY))
            for material, outer in layers:
                if r <= outer:
                    t = 300 + 2600 * max(0.0, 1 - (r / r_solid) ** 2)
                    w.paint(x, y, material, temp=t)
                    break
    return w


def balanced_planet():
    w = layered_planet([(IRON, 21), (BASALT, 26), (SAND, 31), (DIRT, 35), (WATER, 47)])
    for _ in range(300):
        w.step()
    return w


def big_planet():
    w = layered_planet([(IRON, 28), (BASALT, 40), (SAND, 48), (DIRT, 54), (WATER, 64)])
    for _ in range(100):
        w.step()
    return w


def collapsing_cloud():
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
    ("planeta equilibrado", balanced_planet),
    ("nuvem desabando", collapsing_cloud),
    ("planeta grande", big_planet),
]


def measure(world, ticks, screen, font, grid):
    parts = {"gravidade": world._compute_fields, "pressão": world.update_pressure,
             "calor": world.exchange_heat, "estados": world.update_states,
             "movimento": world.move}
    times = {name: [] for name in list(parts) + ["desenho"]}
    for _ in range(ticks):
        for name, fn in parts.items():
            t0 = time.perf_counter()
            fn()
            times[name].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        main.draw(screen, font, grid, world, 2, 3, (400, 300), False, False, 60.0)
        times["desenho"].append(time.perf_counter() - t0)
    # Mediana: resiste a picos causados por outros processos na máquina.
    return {k: float(np.median(v)) * 1000 for k, v in times.items()}


def main_benchmark():
    ticks = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    pygame.init()
    screen = pygame.Surface((W * main.CELL, H * main.CELL + main.HUD_H))
    font = pygame.font.Font(None, 20)
    grid = pygame.Surface((W, H))
    for name, build in SCENARIOS:
        world = build()
        n = world.count()
        ms = measure(world, ticks, screen, font, grid)
        frame = sum(ms.values())
        detail = "  ".join(f"{k} {v:4.1f}" for k, v in ms.items())
        print(f"{name:>20} ({n:>5} partículas): {frame:5.1f} ms/frame = {1000 / frame:4.0f} fps"
              f"  |  {detail}")


if __name__ == "__main__":
    main_benchmark()
