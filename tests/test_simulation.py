import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from particles import (  # noqa: E402
    AMBIENT_TEMP, DENSITY, EMPTY, GAS, GLASS, IRON, LIQUID, SAND, SOLID, STONE, WATER,
)
from simulation import GravityField, World, pairwise_force  # noqa: E402


# ---- gravidade ------------------------------------------------------------

def test_falloff_minus_one_is_the_original_formula():
    # Partículas em (0,0), (2,3), (1,4), (-5,-4): com FALLOFF = -1 a força na
    # primeira é a soma simples (2 + 1 - 5, 3 + 4 - 4) = (-2, 3).
    pts = [(0, 0), (2, 3), (1, 4), (-5, -4)]
    fx, fy = pairwise_force(0, pts, falloff=-1)
    assert (round(fx, 9), round(fy, 9)) == (-2, 3)


def test_attraction_weakens_with_distance():
    near = pairwise_force(0, [(0, 0), (2, 0)])
    far = pairwise_force(0, [(0, 0), (20, 0)])
    assert near[0] > far[0] > 0


def test_fft_field_matches_direct_sum():
    rng = random.Random(0)
    w, h = 30, 20
    pts = list({(rng.randrange(w), rng.randrange(h)) for _ in range(40)})
    masses = [rng.choice([1.0, 2.6, 7.8]) for _ in pts]
    grid = np.zeros((w, h))
    for (x, y), m in zip(pts, masses):
        grid[x, y] = m
    fx, fy, _ = GravityField(w, h).compute(grid)
    for i, (x, y) in enumerate(pts):
        ex, ey = pairwise_force(i, pts, masses)
        assert abs(fx[x, y] - ex) < 1e-9 and abs(fy[x, y] - ey) < 1e-9


def test_potential_is_deepest_at_the_center_of_a_blob():
    w = World(40, 40, seed=0)
    w.paint(20, 20, SAND, radius=6)
    mass = DENSITY[w.cells, w.state]
    mass[w.cells == EMPTY] = 0
    _, _, pot = w.gravity.compute(mass)
    assert pot[20, 20] < pot[26, 20] < pot[35, 20]


def test_two_particles_attract():
    w = World(50, 50, seed=1)
    w.paint(5, 25, SAND)
    w.paint(45, 25, SAND)
    for _ in range(40):
        w.step()
    xs = sorted(int(x) for x in w.cells.nonzero()[0])
    assert xs[1] - xs[0] <= 2


def test_particles_are_conserved():
    w = World(60, 60, seed=2)
    w.paint(15, 15, SAND, radius=5)
    w.paint(45, 45, WATER, radius=5)
    w.paint(45, 15, IRON, radius=3)
    before = w.count()
    for _ in range(50):
        w.step()
    assert w.count() == before


# ---- temperatura ----------------------------------------------------------

def test_heat_diffuses_between_neighbours():
    w = World(20, 20, seed=3)
    w.paint(10, 10, STONE, radius=4, temp=500)
    w.temp[10, 10] = 1000
    for _ in range(30):
        w.diffuse_heat()
    assert w.temp[10, 10] < 900
    assert w.temp[11, 10] > 500


def test_isolated_particle_radiates_to_ambient():
    w = World(10, 10, seed=4)
    w.paint(5, 5, STONE, temp=1000)
    for _ in range(500):
        w.diffuse_heat()
    assert AMBIENT_TEMP < w.temp[5, 5] < 1000


def test_vacuum_does_not_conduct():
    w = World(10, 10, seed=5)
    w.paint(2, 5, STONE, temp=1000)
    w.paint(4, 5, STONE, temp=AMBIENT_TEMP)
    w.diffuse_heat()
    assert w.temp[4, 5] == AMBIENT_TEMP


# ---- estados --------------------------------------------------------------

def test_states_follow_temperature():
    w = World(10, 10, seed=6)
    w.paint(1, 1, WATER, temp=-10)
    w.paint(3, 3, WATER, temp=50)
    w.paint(5, 5, WATER, temp=150)
    w.paint(7, 7, STONE, temp=1500)
    assert w.state[1, 1] == SOLID
    assert w.state[3, 3] == LIQUID
    assert w.state[5, 5] == GAS
    assert w.state[7, 7] == LIQUID  # lava


def test_molten_sand_cools_into_glass():
    w = World(10, 10, seed=7)
    w.paint(5, 5, SAND, temp=1800)
    assert (w.cells[5, 5], w.state[5, 5]) == (SAND, LIQUID)
    w.temp[5, 5] = 1000
    w.update_states()
    assert (w.cells[5, 5], w.state[5, 5]) == (GLASS, SOLID)


def test_solid_sand_stays_sand():
    w = World(10, 10, seed=8)
    w.paint(5, 5, SAND, temp=20)
    w.temp[5, 5] = 1000
    w.update_states()
    assert (w.cells[5, 5], w.state[5, 5]) == (SAND, SOLID)


def test_ice_floats_on_water():
    assert DENSITY[WATER, SOLID] < DENSITY[WATER, LIQUID]
    assert DENSITY[WATER, GAS] < DENSITY[WATER, SOLID]
