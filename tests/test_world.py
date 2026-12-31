import itertools
import random
import unittest

import numpy as np

import world
from particles import (
    BASALT,
    BRINE,
    CO2,
    COAL,
    DENSITY,
    DIAMOND,
    DIRT,
    EMPTY,
    GAS,
    GLASS,
    GRAPHITE,
    IRON,
    LIQUID,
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
    WATER,
    energy_for,
    temperature_from_energy,
)
from tests.patches import Patches
from world import GravityField, World, pairwise_force


# ---- heat ----------------------------------------------------------------


def _no_external_heat(patches):
    patches.setattr(world, "RADIOGENIC_SCALE", 0.0)
    patches.setattr(world, "RADIATION", 0.0)
    patches.setattr(world, "FALL_HEAT", 0.0)


# ---- lava, basalt, obsidian and dirt -------------------------------------


def _lava_cell(world, x, y, material=BASALT):
    world.paint(x, y, material, temp=1500)
    assert world.state[x, y] == LIQUID


def _falling_block(seed):
    w = World(160, 80, seed=seed)
    w.paint(120, 40, BASALT, radius=14)
    for x in range(72, 78):
        for y in range(37, 43):
            w.paint(x, y, BASALT)
    for _ in range(15):
        w.step()
    xs, ys = np.nonzero((w.cells != EMPTY) & (np.indices(w.cells.shape)[0] < 104))
    return xs.mean(), xs.std()


# ---- salt and salt water --------------------------------------------------


def _settle(w):
    """Prepares fields and pressure without moving anything (to test react in isolation)."""
    w._compute_fields()
    w.update_pressure()


# ---- plants ----------------------------------------------------------------


def _ground(w, material, top):
    """Strip of `material` from row `top` to the bottom: gravity points to +y."""
    for x in range(w.width):
        for y in range(top, w.height):
            w.paint(x, y, material)


# ---- oil, coal, graphite and diamond ---------------------------------------


def _buried(material, temp, depth_layers=6):
    w = World(30, 30, seed=37)
    w.paint(15, 15, BASALT, radius=12)
    w.erase(15, 15)
    w.paint(15, 15, material, temp=temp)
    w.temp[15, 15] = temp
    _settle(w)
    assert w.depth[15, 15] >= depth_layers
    return w


def _react_many(w, patches, n=5):
    patches.setattr(world, "FOSSIL_CHANCE", 1.0)
    for _ in range(n):
        w.react()


def _atmosphere_kept(radius, ticks=600, margin=30):
    """Fraction of air left around a planet, with the same distance to the edge."""
    n = 2 * (radius + 6 + margin)
    c = n // 2
    w = World(n, n, seed=43)
    w.paint(c, c, BASALT, radius=radius)
    for r in range(radius + 1, radius + 6):
        for a in np.linspace(0, 2 * np.pi, 8 * r, endpoint=False):
            w.paint(int(c + r * np.cos(a)), int(c + r * np.sin(a)), NITROGEN)
    start = int((w.cells == NITROGEN).sum())
    for _ in range(ticks):
        w.step()
    return (w.cells == NITROGEN).sum() / start


# ---- fire --------------------------------------------------------------------


def _no_heat_loss(patches):
    patches.setattr(world, "RADIOGENIC_SCALE", 0.0)
    patches.setattr(world, "RADIATION", 0.0)
    patches.setattr(world, "FALL_HEAT", 0.0)


# ---- plants without support and on sand ---------------------------------------


def _tree(w, x, top, height):
    for y in range(top - height, top):
        w.paint(x, y, PLANT)


# ---- air: nitrogen, oxygen and turbulence; photosynthesis -------------------------


def _gas_column(patches, seed, bottom, top, ticks):
    """Iron ground below, `bottom` in the lower half of the gas and `top` in the upper half.

    Escape through the edge of the world is turned off: the test is only about mixing.
    """
    patches.setattr(World, "_escape_gas", lambda self: None)
    w = World(30, 80, seed=seed, space_temp=ROOM_TEMP)
    for x in range(30):
        for y in range(60, 80):
            w.paint(x, y, IRON)
        for y in range(20, 60):
            w.paint(x, y, bottom if y >= 40 else top, density=0.6, temp=ROOM_TEMP)
    for _ in range(ticks):
        w.step()
    return w


def _mean_height(w, material):
    return np.nonzero(w.cells == material)[1].mean()


class WorldTest(unittest.TestCase):
    # ---- gravity --------------------------------------------------------------
    def test_falloff_minus_one_is_the_original_formula(self):
        # Particles at (0,0), (2,3), (1,4), (-5,-4): with FALLOFF = -1 the force on the
        # first one is the plain sum (2 + 1 - 5, 3 + 4 - 4) = (-2, 3).
        pts = [(0, 0), (2, 3), (1, 4), (-5, -4)]
        fx, fy = pairwise_force(0, pts, falloff=-1)
        assert (round(fx, 9), round(fy, 9)) == (-2, 3)

    def test_attraction_weakens_with_distance(self):
        near = pairwise_force(0, [(0, 0), (2, 0)])
        far = pairwise_force(0, [(0, 0), (20, 0)])
        assert near[0] > far[0] > 0

    def test_fft_field_matches_direct_sum(self):
        rng = random.Random(0)
        w, h = 30, 20
        pts = list({(rng.randrange(w), rng.randrange(h)) for _ in range(40)})
        masses = [rng.choice([1.0, 2.6, 7.8]) for _ in pts]
        grid = np.zeros((w, h))
        for (x, y), m in zip(pts, masses, strict=True):
            grid[x, y] = m
        fx, fy, _ = GravityField(w, h).compute(grid)
        for i, (x, y) in enumerate(pts):
            ex, ey = pairwise_force(i, pts, masses)
            # The FFT runs in single precision (float32): relative error ~1e-6.
            scale = max(1.0, abs(ex), abs(ey))
            assert abs(fx[x, y] - ex) < 1e-5 * scale and abs(fy[x, y] - ey) < 1e-5 * scale

    def test_potential_is_deepest_at_the_center_of_a_blob(self):
        w = World(40, 40, seed=0)
        w.paint(20, 20, SAND, radius=6)
        mass = DENSITY[w.cells, w.state]
        mass[w.cells == EMPTY] = 0
        _, _, pot = w.gravity.compute(mass)
        assert pot[20, 20] < pot[26, 20] < pot[35, 20]

    def test_two_particles_attract(self):
        w = World(50, 50, seed=1)
        w.paint(5, 25, SAND)
        w.paint(45, 25, SAND)
        for _ in range(40):
            w.step()
        xs = sorted(int(x) for x in w.cells.nonzero()[0])
        assert xs[1] - xs[0] <= 2

    def test_particles_are_conserved(self):
        w = World(60, 60, seed=2)
        w.paint(15, 15, SAND, radius=5)
        w.paint(45, 45, WATER, radius=5)
        w.paint(45, 15, IRON, radius=3)
        before = w.count()
        for _ in range(50):
            w.step()
        assert w.count() == before

    def test_energy_and_temperature_round_trip(self):
        for material, temp in [(WATER, 250), (WATER, 300), (WATER, 450), (BASALT, 1600), (IRON, 900)]:
            e = energy_for(material, temp)
            t = temperature_from_energy(np.array([material]), np.array([e]))[0]
            assert abs(t - temp) < 1e-9

    def test_heat_diffuses_between_neighbours(self):
        patches = Patches(self)
        _no_external_heat(patches)
        w = World(20, 20, seed=3)
        w.paint(10, 10, BASALT, radius=4, temp=500)
        w.paint(10, 10, BASALT)  # already occupied: changes nothing
        w.heat(10, 10, 500)  # center at 1000 K
        for _ in range(30):
            w.exchange_heat()
        assert w.temp[10, 10] < 900
        assert w.temp[11, 10] > 500

    def test_vacuum_does_not_conduct(self):
        patches = Patches(self)
        _no_external_heat(patches)
        w = World(10, 10, seed=5)
        w.paint(2, 5, BASALT, temp=1000)
        w.paint(4, 5, BASALT, temp=ROOM_TEMP)
        w.exchange_heat()
        assert w.temp[4, 5] == ROOM_TEMP

    def test_diffusion_conserves_energy(self):
        patches = Patches(self)
        _no_external_heat(patches)
        w = World(30, 30, seed=9)
        w.paint(15, 15, BASALT, radius=8, temp=400)
        w.paint(15, 15, WATER, radius=12, temp=300)
        w.heat(15, 15, 800, radius=3)
        before = w.energy.sum()
        for _ in range(50):
            w.update_pressure()
            w.exchange_heat()
        assert abs(w.energy.sum() - before) < 1e-6 * before

    def test_radiation_goes_towards_space_temperature(self):
        patches = Patches(self)
        patches.setattr(world, "RADIOGENIC_SCALE", 0.0)
        hot = World(10, 10, seed=4, space_temp=3)
        hot.paint(5, 5, BASALT, temp=1000)
        cold = World(10, 10, seed=4, space_temp=600)
        cold.paint(5, 5, BASALT, temp=ROOM_TEMP)
        for _ in range(50):
            hot.exchange_heat()
            cold.exchange_heat()
        assert 3 < hot.temp[5, 5] < 1000
        assert ROOM_TEMP < cold.temp[5, 5] < 600

    def test_radiogenic_heat_leaves_big_bodies_hot_inside(self):
        w = World(60, 60, seed=6)
        w.paint(30, 30, BASALT, radius=15)
        w.paint(5, 5, BASALT)  # isolated grain
        for _ in range(300):
            w.update_pressure()
            w.exchange_heat()
        assert w.temp[30, 30] > w.temp[44, 30] > w.temp[5, 5]

    def test_falling_turns_potential_energy_into_heat(self):
        patches = Patches(self)
        _no_external_heat(patches)
        patches.setattr(world, "FALL_HEAT", 0.05)
        w = World(60, 60, seed=10)
        w.paint(30, 30, BASALT, radius=20, density=0.3)  # dust cloud
        before = w.energy.sum()
        for _ in range(60):
            w.step()
        assert w.energy.sum() > before * 1.05

    # ---- pressure -------------------------------------------------------------
    def test_depth_map(self):
        filled = np.zeros((9, 9), dtype=bool)
        filled[2:7, 2:7] = True
        d = world.depth_map(filled)
        assert d[4, 4] == 2 and d[3, 4] == 1 and d[2, 4] == 0 and d[0, 0] == 0

    def test_pressure_keeps_the_deep_interior_solid(self):
        patches = Patches(self)
        _no_external_heat(patches)
        w = World(40, 40, seed=11)
        w.paint(20, 20, BASALT, radius=14)
        # All the rock gets the energy of lava at ~1520 K (at surface pressure).
        w.energy[w.cells == BASALT] = energy_for(BASALT, 1520, LIQUID)
        w._refresh_thermal()
        assert w.state[20, 6] == LIQUID  # surface: melts
        assert w.state[20, 20] == SOLID  # center: pressure raises the melting point
        assert w.melt[20, 20] > w.melt[20, 6]

    def test_pressure_raises_boiling_point_of_deep_water(self):
        w = World(30, 30, seed=12)
        w.paint(15, 15, WATER, radius=10)
        w.update_pressure()
        assert w.boil[15, 15] > w.boil[15, 5] == 373
        assert w.melt[15, 15] == w.melt[15, 5] == 273

    def test_space_temperature_is_adjustable(self):
        assert World(5, 5, space_temp=123).space_temp == 123

    # ---- states ---------------------------------------------------------------
    def test_states_follow_temperature_in_kelvin(self):
        w = World(10, 10, seed=6)
        w.paint(1, 1, WATER, temp=263)
        w.paint(3, 3, WATER, temp=323)
        w.paint(5, 5, WATER, temp=423)
        w.paint(7, 7, BASALT, temp=1600)
        assert w.state[1, 1] == SOLID
        assert w.state[3, 3] == LIQUID
        assert w.state[5, 5] == GAS
        assert w.state[7, 7] == LIQUID  # lava

    def test_melting_absorbs_latent_heat(self):
        patches = Patches(self)
        _no_external_heat(patches)
        w = World(5, 5, seed=7)
        w.paint(2, 2, WATER, temp=263)  # ice
        w.heat(2, 2, 10)  # reaches the melting point
        assert w.state[2, 2] == SOLID and w.temp[2, 2] == 273
        w.heat(2, 2, 100)  # 100 K × 1.9 = 190 J < 334 J of latent heat
        assert w.state[2, 2] == SOLID and w.temp[2, 2] == 273
        w.heat(2, 2, 100)  # 380 J in total: it melts with 46 J to spare
        assert w.state[2, 2] == LIQUID
        assert abs(w.temp[2, 2] - (273 + 46 / 4.2)) < 1e-6

    def test_freezing_releases_latent_heat_before_solidifying(self):
        patches = Patches(self)
        _no_external_heat(patches)
        w = World(5, 5, seed=8)
        w.paint(2, 2, WATER, temp=274)
        w.heat(2, 2, -20)  # loses 84 J: reaches 273 K but stays liquid
        assert w.state[2, 2] == LIQUID and w.temp[2, 2] == 273

    def test_molten_sand_cools_into_glass(self):
        patches = Patches(self)
        _no_external_heat(patches)
        w = World(10, 10, seed=7)
        w.paint(5, 5, SAND, temp=2100)
        assert (w.cells[5, 5], w.state[5, 5]) == (SAND, LIQUID)
        w.heat(5, 5, -1000)
        assert (w.cells[5, 5], w.state[5, 5]) == (GLASS, SOLID)

    def test_solid_sand_stays_sand(self):
        patches = Patches(self)
        _no_external_heat(patches)
        w = World(10, 10, seed=8)
        w.paint(5, 5, SAND)
        w.heat(5, 5, 1000)
        assert (w.cells[5, 5], w.state[5, 5]) == (SAND, SOLID)

    def test_ice_floats_on_water(self):
        assert DENSITY[WATER, SOLID] < DENSITY[WATER, LIQUID]
        assert DENSITY[WATER, GAS] < DENSITY[WATER, SOLID]

    def test_melting_point_follows_moving_particles(self):
        w = World(30, 30, seed=13)
        w.paint(15, 15, BASALT, radius=6)
        w.paint(15, 2, WATER, radius=1)
        for _ in range(5):
            w.step()
            occ = w.cells != EMPTY
            assert (w.melt[occ & (w.cells == WATER)] == 273).all()
            assert (w.melt[occ & (w.cells == BASALT)] >= 1473).all()

    def test_lava_cooled_slowly_becomes_basalt(self):
        patches = Patches(self)
        _no_external_heat(patches)
        w = World(5, 5, seed=14)
        _lava_cell(w, 2, 2)
        for _ in range(200):  # loses little heat at a time
            w.heat(2, 2, -5)
            if w.state[2, 2] == SOLID:
                break
        assert (w.cells[2, 2], w.state[2, 2]) == (BASALT, SOLID)

    def test_lava_quenched_becomes_obsidian(self):
        patches = Patches(self)
        _no_external_heat(patches)
        w = World(5, 5, seed=15)
        _lava_cell(w, 2, 2)
        w.heat(2, 2, -1000)  # strong cooling tool: cools all at once
        assert (w.cells[2, 2], w.state[2, 2]) == (OBSIDIAN, SOLID)

    def test_lava_touching_water_becomes_obsidian(self):
        patches = Patches(self)
        patches.setattr(world, "RADIOGENIC_SCALE", 0.0)
        patches.setattr(world, "FALL_HEAT", 0.0)
        w = World(12, 12, seed=16, space_temp=ROOM_TEMP)
        w.paint(6, 6, WATER, radius=5, temp=280)
        w.erase(6, 6)
        _lava_cell(w, 6, 6)
        for _ in range(100):
            w.update_pressure()
            w.exchange_heat()
            w.update_states()
            if w.state[6, 6] == SOLID:
                break
        assert (w.cells[6, 6], w.state[6, 6]) == (OBSIDIAN, SOLID)

    def test_dirt_and_obsidian_melt_into_lava(self):
        w = World(5, 5, seed=17)
        w.paint(1, 1, DIRT, temp=1500)
        w.paint(3, 3, OBSIDIAN, temp=1500)
        for x, y in ((1, 1), (3, 3)):
            m = world.MATERIALS[int(w.cells[x, y])]
            assert w.state[x, y] == LIQUID and m.liquid.name == "Lava"

    def test_molten_dirt_freezes_into_rock(self):
        patches = Patches(self)
        _no_external_heat(patches)
        w = World(5, 5, seed=18)
        _lava_cell(w, 2, 2, material=DIRT)
        w.heat(2, 2, -1000)
        assert w.cells[2, 2] in (BASALT, OBSIDIAN) and w.state[2, 2] == SOLID

    def test_obsidian_floats_on_basalt(self):
        assert DENSITY[OBSIDIAN, SOLID] < DENSITY[BASALT, SOLID]

    def test_rocks_sink_in_powders_and_powders_sink_in_water(self):
        for powder in (SAND, DIRT):
            p = DENSITY[powder, SOLID]
            assert DENSITY[OBSIDIAN, SOLID] > p and DENSITY[BASALT, SOLID] > p
            assert DENSITY[WATER, LIQUID] < p

    def test_rock_sinks_through_powder(self):
        for rock, powder in itertools.product((OBSIDIAN, BASALT), (SAND, DIRT)):
            with self.subTest(rock=rock, powder=powder):
                w = World(30, 60, seed=19)
                w.paint(15, 55, BASALT, radius=4)  # "ground" that pulls everything down
                for y in range(30, 51):
                    for x in range(8, 23):
                        w.paint(x, y, powder)
                w.erase(15, 32)
                w.paint(15, 32, rock, temp=ROOM_TEMP)
                start = 32
                for _ in range(150):
                    w.step()
                ys = [y for x, y in zip(*np.nonzero(w.cells == rock), strict=True) if y < 51 or rock != BASALT]
                if rock == BASALT:
                    # The basalt grain merges with the ground: it just must not have stayed up there.
                    assert not any(y <= start + 5 for y in ys)
                else:
                    assert len(ys) == 1 and ys[0] > start + 5

    # ---- optimization: skipping stuck particles -------------------------------
    def test_mobile_mask_skips_the_inside_of_a_body(self):
        w = World(40, 40, seed=20)
        w.paint(20, 20, BASALT, radius=10)
        w._compute_fields()
        fx, fy, _ = w._fields
        mobile = w.mobile_mask(fx, fy)
        assert not mobile[20, 20]  # center: surrounded by identical neighbors
        assert mobile.sum() < 0.5 * w.count()
        w.paint(20, 3, SAND)  # loose grain above the body
        w._compute_fields()
        fx, fy, _ = w._fields
        assert w.mobile_mask(fx, fy)[20, 3]

    def test_gas_is_always_mobile(self):
        w = World(10, 10, seed=21)
        w.paint(5, 5, WATER, radius=3, temp=450)
        w._compute_fields()
        fx, fy, _ = w._fields
        assert w.mobile_mask(fx, fy)[w.state == GAS].all()

    def test_skipping_stuck_particles_does_not_change_falling(self):
        patches = Patches(self)
        results = {}
        for skip in (False, True):
            patches.setattr(world, "SKIP_STUCK", skip)
            results[skip] = np.mean([_falling_block(s) for s in range(4)], axis=0)
        (x0, spread0), (x1, spread1) = results[False], results[True]
        assert x0 > 75 and x1 > 75  # the block really fell
        assert abs(x0 - x1) < 0.6 and abs(spread0 - spread1) < 0.4

    def test_salt_dissolves_in_fresh_water(self):
        patches = Patches(self)
        patches.setattr(world, "DISSOLVE_CHANCE", 1.0)
        w = World(10, 10, seed=30)
        w.paint(4, 5, SALT)
        w.paint(5, 5, WATER)
        _settle(w)
        w.react()
        assert w.cells[4, 5] == BRINE and w.cells[5, 5] == BRINE
        assert w.state[4, 5] == LIQUID

    def test_boiling_brine_leaves_salt_and_vapor(self):
        w = World(30, 30, seed=31)
        w.paint(15, 15, BRINE, radius=6, temp=ROOM_TEMP)
        w.heat(15, 15, 1500, radius=6)  # boils everything
        _settle(w)
        w.react()
        assert not (w.cells == BRINE).any()
        assert (w.cells == SALT).any() and ((w.cells == WATER) & (w.state == GAS)).any()

    def test_brine_freezes_below_fresh_water(self):
        w = World(6, 6, seed=32)
        w.paint(1, 1, BRINE, temp=263)  # -10 °C
        w.paint(4, 4, WATER, temp=263)
        assert w.state[1, 1] == LIQUID and w.state[4, 4] == SOLID

    def test_seed_on_dirt_grows_a_plant_upwards(self):
        patches = Patches(self)
        patches.setattr(world, "GERMINATE_CHANCE", 1.0)
        patches.setattr(world, "GROW_CHANCE", 1.0)
        w = World(30, 60, seed=33)
        _ground(w, DIRT, 40)
        w.paint(15, 39, SEED)
        _settle(w)
        for _ in range(8):
            w.react()
        xs, ys = np.nonzero(w.cells == PLANT)
        assert len(xs) >= 4 and ys.min() < 36  # grew upwards (smaller y)

    def test_seed_sinks_in_water_and_stays_dormant(self):
        patches = Patches(self)
        patches.setattr(world, "GERMINATE_CHANCE", 1.0)
        w = World(30, 60, seed=34)
        _ground(w, BASALT, 50)
        for x in range(30):
            for y in range(35, 50):
                w.paint(x, y, WATER)
        w.paint(15, 30, SEED)
        for _ in range(40):
            w.step()
        ys = np.nonzero(w.cells == SEED)[1]
        assert len(ys) == 1 and ys[0] >= 45  # sank to near the bottom
        assert not (w.cells == PLANT).any()  # and did not germinate underwater

    def test_dirt_buries_a_plant_instead_of_sinking_through_it(self):
        w = World(20, 40, seed=35)
        _ground(w, BASALT, 30)
        for x in range(20):
            w.paint(x, 29, PLANT)
        for x in range(20):
            for y in range(20, 29):
                w.paint(x, y, DIRT)
        for _ in range(40):
            w.step()
        assert (w.cells[:, 29] == PLANT).all()  # still under the dirt

    def test_ice_floats_but_plants_stay_put_when_flooded(self):
        w = World(20, 40, seed=36)
        _ground(w, BASALT, 30)  # heavy ground: gravity points to +y
        for x in range(20):
            for y in range(15, 30):
                w.paint(x, y, WATER)
        w.erase(10, 29)
        w.paint(10, 29, PLANT)  # plant at the bottom, flooded
        w.erase(5, 28)
        w.paint(5, 28, WATER, temp=250)  # submerged ice
        for _ in range(60):
            w.step()
        assert w.cells[10, 29] == PLANT
        iy = np.nonzero((w.cells == WATER) & (w.state == SOLID))[1]
        assert iy.min() < 20

    def test_a_rock_layer_holds_up_like_an_arch_but_a_loose_rock_sinks(self):
        # Thick basalt slab (gravity points to +y in the upper part) with an oil
        # pocket closed at the sides and below, covered by a layer of obsidian: the
        # rock rests on the sides and does not sink into it.
        w = World(60, 80, seed=45)
        _ground(w, BASALT, 30)
        pocket = (slice(20, 40), slice(36, 40))
        cap = (slice(20, 40), slice(33, 36))
        w.erase(30, 38, radius=30)
        _ground(w, BASALT, 30)
        w.cells[pocket] = EMPTY
        w.cells[cap] = EMPTY
        for x in range(20, 40):
            for y in range(36, 40):
                w.paint(x, y, OIL)
            for y in range(33, 36):
                w.paint(x, y, OBSIDIAN)
        w.paint(30, 10, OBSIDIAN)  # loose rock falling
        for _ in range(60):
            w.step()
        assert (w.cells[pocket] == OIL).all()  # the oil stayed trapped
        assert w.cells[30, 10] == EMPTY

    def test_a_loose_block_still_sinks_in_water(self):
        w = World(30, 60, seed=46)
        _ground(w, BASALT, 50)
        for x in range(30):
            for y in range(30, 50):
                w.paint(x, y, WATER)
        for x in range(13, 18):
            for y in range(25, 30):
                w.paint(x, y, OBSIDIAN)  # 5x5 block on top of the water
        for _ in range(150):
            w.step()
        ys = np.nonzero(w.cells == OBSIDIAN)[1]
        assert ys.mean() > 40  # sank (crumbling from the edges)

    def test_buried_warm_plant_becomes_oil(self):
        patches = Patches(self)
        w = _buried(PLANT, 380)
        _react_many(w, patches)
        assert w.cells[15, 15] == OIL

    def test_buried_hot_plant_becomes_coal(self):
        patches = Patches(self)
        w = _buried(PLANT, 500)
        _react_many(w, patches)
        assert w.cells[15, 15] == COAL

    def test_covered_plant_without_air_chars_into_coal_above_600_k(self):
        w = World(10, 10, seed=38)
        w.paint(5, 5, BASALT, radius=3)
        w.erase(5, 5)
        w.paint(5, 5, PLANT, temp=700)
        w.temp[5, 5] = 700
        _settle(w)
        w.react()
        assert w.cells[5, 5] == COAL

    def test_hot_plant_at_the_surface_stays_a_plant_until_there_is_air(self):
        w = World(10, 10, seed=38)
        w.paint(5, 5, PLANT, temp=700)  # alone in vacuum: neither burns nor turns into coal
        _settle(w)
        w.react()
        assert w.cells[5, 5] == PLANT

    def test_hot_buried_coal_becomes_graphite(self):
        patches = Patches(self)
        w = _buried(COAL, 1100)
        _react_many(w, patches)
        assert w.cells[15, 15] == GRAPHITE

    def test_deep_hot_carbon_becomes_diamond_and_shallow_heat_reverts_it(self):
        patches = Patches(self)
        w = World(60, 60, seed=39)
        w.paint(30, 30, BASALT, radius=25)
        w.erase(30, 30)
        w.paint(30, 30, GRAPHITE, temp=1300)
        _settle(w)
        assert w.depth[30, 30] >= world.DIAMOND_DEPTH
        _react_many(w, patches)
        assert w.cells[30, 30] == DIAMOND
        shallow = World(10, 10, seed=40)
        shallow.paint(5, 5, DIAMOND, temp=2000)
        _settle(shallow)
        _react_many(shallow, patches)
        assert shallow.cells[5, 5] == GRAPHITE

    def test_oil_floats_on_water_and_rises_through_dirt(self):
        assert DENSITY[OIL, LIQUID] < DENSITY[WATER, LIQUID] < DENSITY[DIRT, SOLID]

    # ---- atmosphere --------------------------------------------------------------
    def test_gas_at_the_edge_of_the_world_escapes(self):
        w = World(10, 10, seed=41)
        w.paint(0, 5, NITROGEN)
        w.paint(5, 5, NITROGEN)
        w.react()
        assert w.cells[0, 5] == EMPTY and w.cells[5, 5] == NITROGEN

    def test_air_exposed_to_space_barely_cools(self):
        patches = Patches(self)
        patches.setattr(world, "RADIOGENIC_SCALE", 0.0)
        rock = World(10, 10, seed=42)
        rock.paint(5, 5, BASALT, temp=300)
        air = World(10, 10, seed=42)
        air.paint(5, 5, NITROGEN, temp=300)
        for _ in range(50):
            for w in (rock, air):
                w.update_pressure()
                w.exchange_heat()
        assert air.temp[5, 5] > rock.temp[5, 5] + 20

    def test_big_planets_keep_their_atmosphere_and_small_ones_lose_it(self):
        patches = Patches(self)
        # All the gas moves every tick: the test is about the physics, not about the
        # optimization that moves only a fraction of it.
        patches.setattr(world, "GAS_STEP_FRACTION", 1.0)
        small, big = _atmosphere_kept(8), _atmosphere_kept(30)
        assert big > 0.9 and small < big - 0.1

    def test_lone_drop_falls_steadily_without_being_pulled_back_by_itself(self):
        # The field includes the pull of the drop itself where it was when the field
        # was computed; without subtracting it, the drop jittered in place instead of
        # falling.
        w = World(120, 60, seed=44, space_temp=ROOM_TEMP)
        w.paint(100, 30, BASALT, radius=12)
        w.paint(20, 30, WATER, temp=ROOM_TEMP)
        xs = []
        for _ in range(20):
            w.step()
            xs.append(int(np.nonzero(w.cells == WATER)[0][0]))
        assert xs[-1] - 20 >= 15  # moved towards the planet
        assert sum(b < a for a, b in zip(xs, xs[1:], strict=False)) <= 2  # almost never went back

    def test_hot_plant_touching_air_burns(self):
        patches = Patches(self)
        patches.setattr(world, "BURN_CHANCE", 1.0)
        patches.setattr(world, "OXYGEN_USE", 1.0)
        w = World(10, 10, seed=50)
        w.paint(5, 5, OXYGEN, radius=3)
        w.erase(5, 5)
        w.paint(5, 5, PLANT, temp=600)
        air_before = int((w.cells == OXYGEN).sum())
        _settle(w)
        w.react()
        assert w.cells[5, 5] in (CO2, WATER) and w.state[5, 5] == GAS
        assert w.temp[5, 5] > 1000  # combustion gas, as hot as a flame
        assert (w.cells == OXYGEN).sum() == air_before - 1  # used up one air cell

    def test_nothing_burns_without_air(self):
        patches = Patches(self)
        patches.setattr(world, "BURN_CHANCE", 1.0)
        w = World(10, 10, seed=51)
        w.paint(5, 5, PLANT, temp=550)  # in vacuum
        w.paint(2, 2, CO2, radius=1)
        w.erase(2, 2)
        w.paint(2, 2, OIL, temp=550)  # surrounded by carbon dioxide
        _settle(w)
        w.react()
        assert w.cells[5, 5] == PLANT and w.cells[2, 2] == OIL

    def test_each_fuel_needs_its_ignition_temperature(self):
        patches = Patches(self)
        patches.setattr(world, "BURN_CHANCE", 1.0)
        w = World(20, 10, seed=52)
        w.paint(10, 5, OXYGEN, radius=4)
        for x, t in ((7, 650), (13, 750)):
            w.erase(x, 5)
            w.paint(x, 5, COAL, temp=t)
        _settle(w)
        w.react()
        assert w.cells[7, 5] == COAL  # below coal's ~700 K
        assert w.cells[13, 5] == CO2

    def test_fire_spreads_through_plants_in_air(self):
        patches = Patches(self)
        _no_heat_loss(patches)
        w = World(60, 20, seed=53, space_temp=ROOM_TEMP)
        for x in range(60):
            for y in range(20):
                w.paint(x, y, OXYGEN, temp=ROOM_TEMP)
        for x in range(10, 50):
            w.erase(x, 10)
            w.paint(x, 10, PLANT, temp=ROOM_TEMP)
        w.heat(10, 10, 400)  # lights one end
        plants = int((w.cells == PLANT).sum())
        for _ in range(200):
            w.update_pressure()
            w.exchange_heat()
            w.update_states()
            w.react()
        assert (w.cells == PLANT).sum() < plants * 0.3  # the fire ran along the row

    def test_fire_in_a_closed_box_goes_out_when_the_air_runs_out(self):
        patches = Patches(self)
        _no_heat_loss(patches)
        w = World(20, 20, seed=54, space_temp=ROOM_TEMP)
        for x in range(20):
            for y in range(20):
                edge = x in (0, 19) or y in (0, 19)
                w.paint(x, y, GLASS if edge else PLANT, temp=ROOM_TEMP)
        w.erase(5, 5)
        w.paint(5, 5, OXYGEN)  # a little bit of air inside
        w.erase(6, 5)
        w.paint(6, 5, OXYGEN)
        w.heat(5, 6, 900)  # lights the plant touching the air
        for _ in range(100):
            w.update_pressure()
            w.exchange_heat()
            w.update_states()
            w.react()
        assert (w.cells == OXYGEN).sum() < 2  # the fire used up the air...
        assert (w.cells == PLANT).sum() > 250  # ... and went out: almost everything is still plant

    def test_a_tree_on_the_ground_stays_put(self):
        w = World(30, 60, seed=60)
        _ground(w, DIRT, 40)
        _tree(w, 15, 40, 8)
        for _ in range(40):
            w.step()
        assert (w.cells[15, 32:40] == PLANT).all()

    def test_a_tree_that_loses_its_ground_falls(self):
        w = World(30, 60, seed=61)
        _ground(w, BASALT, 50)
        for x in range(30):
            for y in range(40, 50):
                w.paint(x, y, DIRT)
        _tree(w, 15, 40, 8)
        for x in range(8, 23):  # opens a wide hole under the tree
            for y in range(40, 50):
                w.erase(x, y)
        for _ in range(80):
            w.step()
        ys = np.nonzero(w.cells == PLANT)[1]
        assert len(ys) == 8 and ys.min() > 40  # fell to the bottom of the hole

    def test_branches_hang_on_the_tree(self):
        w = World(30, 60, seed=62)
        _ground(w, DIRT, 40)
        _tree(w, 15, 40, 8)
        for x in (13, 14, 16, 17):
            w.paint(x, 33, PLANT)  # branches attached to the trunk
        w.update_pressure()
        assert not w.loose.any()

    def test_seed_on_sand_grows_a_small_plant(self):
        patches = Patches(self)
        patches.setattr(world, "GERMINATE_CHANCE", 1.0)
        w = World(30, 60, seed=63)
        _ground(w, SAND, 40)
        w.paint(15, 39, SEED)
        _settle(w)
        w.react()
        assert w.cells[15, 39] == PLANT
        assert world.SAND_PLANT_SIZE[0] <= w.life[15, 39] <= world.SAND_PLANT_SIZE[1]

    def test_nitrogen_and_oxygen_mix(self):
        patches = Patches(self)
        patches.setattr(world, "GAS_STEP_FRACTION", 1.0)
        # They start separated (20 cells between the means): turbulence mixes them.
        w = _gas_column(patches, 70, NITROGEN, OXYGEN, 600)
        assert abs(_mean_height(w, OXYGEN) - _mean_height(w, NITROGEN)) < 6

    def test_only_large_density_differences_separate_gases(self):
        patches = Patches(self)
        # Without agitation, a gas only descends by swapping with a much lighter one:
        # carbon dioxide sinks in nitrogen; oxygen (14% denser) does not.
        patches.setattr(world, "GAS_AGITATION", 0.0)
        patches.setattr(world, "GAS_STEP_FRACTION", 1.0)
        patches.setattr(World, "_escape_gas", lambda self: None)
        results = {}
        for heavy in (OXYGEN, CO2):
            w = World(20, 60, seed=74, space_temp=ROOM_TEMP)
            _ground(w, IRON, 40)
            for x in range(20):
                for y in range(30, 40):
                    w.paint(x, y, NITROGEN, temp=ROOM_TEMP)
                for y in range(25, 30):
                    w.paint(x, y, heavy, temp=ROOM_TEMP)
            for _ in range(60):
                w.step()
            center = w.cells[5:15]  # far from the edges, where gravity is skewed
            results[heavy] = np.nonzero(center == heavy)[1].mean()
        assert results[CO2] > 31  # sank in the nitrogen (larger y = lower down)
        assert results[OXYGEN] < 30  # stayed on top

    def test_fire_needs_oxygen_not_nitrogen(self):
        patches = Patches(self)
        patches.setattr(world, "BURN_CHANCE", 1.0)
        w = World(10, 10, seed=72)
        w.paint(5, 5, NITROGEN, radius=4)
        w.erase(5, 5)
        w.paint(5, 5, PLANT, temp=700)
        _settle(w)
        w.react()
        assert w.cells[5, 5] == PLANT

    def test_plants_turn_carbon_dioxide_into_oxygen_and_grow(self):
        patches = Patches(self)
        patches.setattr(world, "PHOTOSYNTHESIS_CHANCE", 1.0)
        w = World(10, 10, seed=73)
        w.paint(5, 5, PLANT)
        w.paint(6, 5, CO2)
        _settle(w)
        w.react()
        assert w.cells[6, 5] == OXYGEN and w.state[6, 5] == GAS
        assert w.life[5, 5] >= 1  # the carbon became plant
