import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import simulation  # noqa: E402
from particles import (  # noqa: E402
    DENSITY, EMPTY, GAS, GLASS, IRON, LIQUID, ROOM_TEMP, SAND, SOLID, STONE, WATER,
    energy_for, temperature_from_energy,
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


# ---- calor ---------------------------------------------------------------

def _no_external_heat(monkeypatch):
    monkeypatch.setattr(simulation, "RADIOGENIC_SCALE", 0.0)
    monkeypatch.setattr(simulation, "RADIATION", 0.0)
    monkeypatch.setattr(simulation, "FALL_HEAT", 0.0)


def test_energy_and_temperature_round_trip():
    for material, temp in [(WATER, 250), (WATER, 300), (WATER, 450), (STONE, 1600), (IRON, 900)]:
        e = energy_for(material, temp)
        t = temperature_from_energy(np.array([material]), np.array([e]))[0]
        assert abs(t - temp) < 1e-9


def test_heat_diffuses_between_neighbours(monkeypatch):
    _no_external_heat(monkeypatch)
    w = World(20, 20, seed=3)
    w.paint(10, 10, STONE, radius=4, temp=500)
    w.paint(10, 10, STONE)  # já ocupado: não muda nada
    w.heat(10, 10, 500)     # centro a 1000 K
    for _ in range(30):
        w.exchange_heat()
    assert w.temp[10, 10] < 900
    assert w.temp[11, 10] > 500


def test_vacuum_does_not_conduct(monkeypatch):
    _no_external_heat(monkeypatch)
    w = World(10, 10, seed=5)
    w.paint(2, 5, STONE, temp=1000)
    w.paint(4, 5, STONE, temp=ROOM_TEMP)
    w.exchange_heat()
    assert w.temp[4, 5] == ROOM_TEMP


def test_diffusion_conserves_energy(monkeypatch):
    _no_external_heat(monkeypatch)
    w = World(30, 30, seed=9)
    w.paint(15, 15, STONE, radius=8, temp=400)
    w.paint(15, 15, WATER, radius=12, temp=300)
    w.heat(15, 15, 800, radius=3)
    before = w.energy.sum()
    for _ in range(50):
        w.update_pressure()
        w.exchange_heat()
    assert abs(w.energy.sum() - before) < 1e-6 * before


def test_radiation_goes_towards_space_temperature(monkeypatch):
    monkeypatch.setattr(simulation, "RADIOGENIC_SCALE", 0.0)
    hot = World(10, 10, seed=4, space_temp=3)
    hot.paint(5, 5, STONE, temp=1000)
    cold = World(10, 10, seed=4, space_temp=600)
    cold.paint(5, 5, STONE, temp=ROOM_TEMP)
    for _ in range(50):
        hot.exchange_heat()
        cold.exchange_heat()
    assert 3 < hot.temp[5, 5] < 1000
    assert ROOM_TEMP < cold.temp[5, 5] < 600


def test_radiogenic_heat_leaves_big_bodies_hot_inside():
    w = World(60, 60, seed=6)
    w.paint(30, 30, STONE, radius=15)
    w.paint(5, 5, STONE)  # grão isolado
    for _ in range(300):
        w.update_pressure()
        w.exchange_heat()
    assert w.temp[30, 30] > w.temp[44, 30] > w.temp[5, 5]


def test_falling_turns_potential_energy_into_heat(monkeypatch):
    _no_external_heat(monkeypatch)
    monkeypatch.setattr(simulation, "FALL_HEAT", 0.05)
    w = World(60, 60, seed=10)
    w.paint(30, 30, STONE, radius=20, density=0.3)  # nuvem de poeira
    before = w.energy.sum()
    for _ in range(60):
        w.step()
    assert w.energy.sum() > before * 1.05


# ---- pressão --------------------------------------------------------------

def test_depth_map():
    filled = np.zeros((9, 9), dtype=bool)
    filled[2:7, 2:7] = True
    d = simulation.depth_map(filled)
    assert d[4, 4] == 2 and d[3, 4] == 1 and d[2, 4] == 0 and d[0, 0] == 0


def test_pressure_keeps_the_deep_interior_solid(monkeypatch):
    _no_external_heat(monkeypatch)
    w = World(40, 40, seed=11)
    w.paint(20, 20, STONE, radius=14)
    # Toda a pedra recebe energia de lava a ~1520 K (na pressão da superfície).
    w.energy[w.cells == STONE] = energy_for(STONE, 1520, LIQUID)
    w._refresh_thermal()
    assert w.state[20, 6] == LIQUID    # superfície: derrete
    assert w.state[20, 20] == SOLID    # centro: a pressão sobe a fusão
    assert w.melt[20, 20] > w.melt[20, 6]


def test_pressure_raises_boiling_point_of_deep_water():
    w = World(30, 30, seed=12)
    w.paint(15, 15, WATER, radius=10)
    w.update_pressure()
    assert w.boil[15, 15] > w.boil[15, 5] == 373
    assert w.melt[15, 15] == w.melt[15, 5] == 273


def test_space_temperature_is_adjustable():
    assert World(5, 5, space_temp=123).space_temp == 123


# ---- estados --------------------------------------------------------------

def test_states_follow_temperature_in_kelvin():
    w = World(10, 10, seed=6)
    w.paint(1, 1, WATER, temp=263)
    w.paint(3, 3, WATER, temp=323)
    w.paint(5, 5, WATER, temp=423)
    w.paint(7, 7, STONE, temp=1600)
    assert w.state[1, 1] == SOLID
    assert w.state[3, 3] == LIQUID
    assert w.state[5, 5] == GAS
    assert w.state[7, 7] == LIQUID  # lava


def test_melting_absorbs_latent_heat(monkeypatch):
    _no_external_heat(monkeypatch)
    w = World(5, 5, seed=7)
    w.paint(2, 2, WATER, temp=263)        # gelo
    w.heat(2, 2, 10)                      # chega ao ponto de fusão
    assert w.state[2, 2] == SOLID and w.temp[2, 2] == 273
    w.heat(2, 2, 100)                     # 100 K × 1.9 = 190 J < 334 J de calor latente
    assert w.state[2, 2] == SOLID and w.temp[2, 2] == 273
    w.heat(2, 2, 100)                     # 380 J no total: derrete e sobram 46 J
    assert w.state[2, 2] == LIQUID
    assert abs(w.temp[2, 2] - (273 + 46 / 4.2)) < 1e-6


def test_freezing_releases_latent_heat_before_solidifying(monkeypatch):
    _no_external_heat(monkeypatch)
    w = World(5, 5, seed=8)
    w.paint(2, 2, WATER, temp=274)
    w.heat(2, 2, -20)                     # perde 84 J: chega a 273 K mas segue líquida
    assert w.state[2, 2] == LIQUID and w.temp[2, 2] == 273


def test_molten_sand_cools_into_glass(monkeypatch):
    _no_external_heat(monkeypatch)
    w = World(10, 10, seed=7)
    w.paint(5, 5, SAND, temp=2100)
    assert (w.cells[5, 5], w.state[5, 5]) == (SAND, LIQUID)
    w.heat(5, 5, -1000)
    assert (w.cells[5, 5], w.state[5, 5]) == (GLASS, SOLID)


def test_solid_sand_stays_sand(monkeypatch):
    _no_external_heat(monkeypatch)
    w = World(10, 10, seed=8)
    w.paint(5, 5, SAND)
    w.heat(5, 5, 1000)
    assert (w.cells[5, 5], w.state[5, 5]) == (SAND, SOLID)


def test_ice_floats_on_water():
    assert DENSITY[WATER, SOLID] < DENSITY[WATER, LIQUID]
    assert DENSITY[WATER, GAS] < DENSITY[WATER, SOLID]


def test_melting_point_follows_moving_particles():
    w = World(30, 30, seed=13)
    w.paint(15, 15, STONE, radius=6)
    w.paint(15, 2, WATER, radius=1)
    for _ in range(5):
        w.step()
        occ = w.cells != EMPTY
        assert (w.melt[occ & (w.cells == WATER)] == 273).all()
        assert (w.melt[occ & (w.cells == STONE)] >= 1473).all()
