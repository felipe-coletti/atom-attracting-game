"""Ready-made planets: the sample one, resembling Earth's layers, and simpler ones.

Each builder receives an empty World and fills it. The game uses `build` with the
P key; the screenshot and benchmark scripts use it too.
"""

import math

import numpy as np

from particles import (
    BASALT,
    BRINE,
    CO2,
    COAL,
    DIAMOND,
    DIRT,
    EMPTY,
    GLASS,
    GRAPHITE,
    IRON,
    NITROGEN,
    OBSIDIAN,
    OIL,
    OXYGEN,
    PLANT,
    SALT,
    SAND,
    SEED,
    SOLID,
    WATER,
    energies_for,
    natural_states,
)
from world import World


# Cells where trees and seeds can be placed: vacuum or atmosphere.
GAS_CELLS = (EMPTY, NITROGEN, OXYGEN, CO2)


# ---- tools ---------------------------------------------------------------------


def fill(world: World, xs, ys, material: int, temp):
    """Puts `material` in the given cells (replacing whatever is there), at the given temperature.

    The state and energy are set later, in `settle`, with pressure already included.
    """
    xs, ys = np.asarray(xs), np.asarray(ys)
    world.cells[xs, ys] = material
    world.temp[xs, ys] = temp
    world.state[xs, ys] = SOLID
    world.life[xs, ys] = 0


def settle(world: World):
    """Sets the state and energy of each cell for the temperature it has, taking
    into account the melting and boiling points raised by pressure.

    Without this, the iron of the core, painted with the surface melting points,
    would be born all liquid and change state (and temperature) on the first tick.
    """
    world.update_pressure()
    occ = world.cells != EMPTY
    mat, temp = world.cells[occ], world.temp[occ]
    melt, boil = world.melt[occ], world.boil[occ]
    state = natural_states(mat, temp, melt, boil)
    world.state[occ] = state
    world.energy[occ] = energies_for(mat, temp, state, melt, boil)
    world.energy[~occ] = 0.0
    world.temp[~occ] = 0.0
    world._fields = None


def _harmonics(rng, amplitude, ks=range(2, 7)):
    """Smooth undulation around the planet: sum of waves with random phases."""
    ks = np.array(list(ks))
    amps = rng.normal(0, 1, ks.size) / ks
    amps *= amplitude / np.abs(amps).sum()
    phases = rng.uniform(0, 2 * np.pi, ks.size)
    return lambda theta: np.sum(amps[:, None] * np.cos(ks[:, None] * np.atleast_1d(theta) + phases[:, None]), axis=0)


def _land_arcs(angles, land):
    """Continuous stretches of land (central angle, half width), from largest to smallest."""
    n = len(angles)
    if land.all() or not land.any():
        return [(0.0, np.pi)]
    start = int(np.argmin(land))  # starts at a stretch of sea
    runs, length = [], 0
    for k in range(1, n + 1):
        i = (start + k) % n
        if land[i]:
            length += 1
        elif length:
            runs.append((i - length, length))
            length = 0
    if length:
        runs.append(((start + n + 1 - length) % n, length))
    step = 2 * np.pi / n
    arcs = [(angles[(s0 + ln // 2) % n], ln * step / 2) for s0, ln in runs]
    return sorted(arcs, key=lambda a: -a[1])


def _angle_in(theta, center, half_width):
    """Whether the angle is inside the arc centered at `center` (radians)."""
    return np.abs((theta - center + np.pi) % (2 * np.pi) - np.pi) <= half_width


# ---- sample planet: Earth's layers -------------------------------------------------

# Radius of the solid surface, as a fraction of the grid height. The cost of the
# simulation grows with the size of the planet (~30 thousand particles at 0.34).
EARTH_SIZE = 0.34


def earth(world: World, seed: int = 1):
    """Planet resembling the diagrams of Earth's layers, with every element.

    From the inside out: solid iron inner core and liquid iron outer core (pressure
    decides which part is solid), basalt mantle with diamonds at the bottom,
    continental crust (soil, sand and basalt basement, with coal, graphite and a
    trapped oil pocket), oceanic crust under a saltwater ocean, a volcanic island
    with lava, a freshwater lake, a desert with glass, a salt flat, a glacier on the
    highest peak, forests and an atmosphere.
    """
    rng = np.random.default_rng(seed)
    w, h = world.width, world.height
    cx, cy = w / 2, h / 2
    radius = EARTH_SIZE * h  # mean radius of the solid surface
    outer_core_r = 0.55 * radius  # the inner core comes from the pressure (see settle)
    crust = 7.0  # thickness of the crust (cells)
    sea = radius + 1.0  # sea level
    atmosphere = radius + 0.09 * h

    xs, ys = np.meshgrid(np.arange(w), np.arange(h), indexing="ij")
    dx, dy = xs + 0.5 - cx, ys + 0.5 - cy
    r = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx)

    # Relief: continents where the surface rises above sea level.
    waves = _harmonics(rng, 6.0)
    relief = waves(theta.ravel()).reshape(r.shape)
    angles = np.linspace(-np.pi, np.pi, 720, endpoint=False)
    profile = waves(angles)
    arcs = _land_arcs(angles, profile > sea - radius + 0.5)
    (main_at, main_half), (other_at, other_half) = arcs[0], arcs[min(1, len(arcs) - 1)]
    # Volcanic island: a narrow cone in the middle of the deepest ocean.
    volcano_at = angles[np.argmin(profile)]
    cone = np.clip(1 - np.abs((theta - volcano_at + np.pi) % (2 * np.pi) - np.pi) / 0.09, 0, 1)
    relief = np.maximum(relief, -6 + 9.5 * cone)
    # On the largest continent: desert on one side, forest and a lake on the other,
    # and the glacier at the highest point. On the second: salt flat and oil.
    desert_at, desert_half = main_at - main_half * 0.6, main_half * 0.3
    lake_at = main_at + main_half * 0.55
    lake = _angle_in(theta, lake_at, min(0.07, main_half * 0.2))
    relief = np.where(lake, relief - 3.5, relief)
    in_main = np.abs((angles - main_at + np.pi) % (2 * np.pi) - np.pi) <= main_half
    peak_at = angles[np.argmax(np.where(in_main, profile, -np.inf))]
    surface = radius + relief

    continent = surface > sea
    depth = surface - r  # depth below the local surface

    # Temperature: core at a single temperature, mantle cooling down to the base of
    # the crust and crust cooling down to the surface.
    mantle_top = radius - crust - 3
    # The base of the mantle is slightly colder than the core (like the boundary layer
    # between the two on Earth): it stays below the melting point of basalt at that pressure.
    core_temp, mantle_base, mantle_temp, surface_temp = 3150.0, 2950.0, 1500.0, 290.0
    temp = np.where(
        r < outer_core_r,
        core_temp,
        np.where(
            r < mantle_top,
            mantle_temp
            + (mantle_base - mantle_temp) * np.clip((mantle_top - r) / (mantle_top - outer_core_r), 0, 1) ** 0.8,
            # In the crust the temperature rises slowly near the surface and
            # quickly near the base, as in the real crust.
            surface_temp + (mantle_temp - surface_temp) * np.clip(depth / (crust + 3), 0, 1) ** 3,
        ),
    )

    solid = r <= surface
    layer = np.full(r.shape, EMPTY, dtype=np.uint8)
    layer[solid & (r < outer_core_r)] = IRON
    layer[solid & (r >= outer_core_r)] = BASALT  # mantle and base of the crust

    # Continental crust: soil on top, sand, basalt basement.
    land = continent & solid
    desert = land & _angle_in(theta, desert_at, desert_half)
    forest = land & ~desert
    layer[land & (depth < 5)] = SAND
    layer[forest & (depth < 2)] = DIRT
    # Oceanic crust: basalt with a thin layer of sediment.
    layer[solid & ~continent & (depth < 1)] = SAND

    # Volcanic island: volcanic rock on top and lava in the vent.
    island = cone > 0.3
    layer[solid & island & (depth < 2)] = OBSIDIAN
    vent = island & (cone > 0.85) & (depth >= 1.5) & (depth < 9) & solid
    layer[vent] = BASALT
    temp = np.where(vent, 2100.0, temp)  # above melting, even under pressure

    # Deposits in the continental crust.
    coal = forest & _angle_in(theta, main_at + main_half * 0.1, main_half * 0.3) & (depth >= 5) & (depth < 6.5)
    layer[coal] = COAL  # ancient buried forest
    # Oil in a dome of the basement: the basalt rises close to the surface and the
    # pocket sits inside it, covered and surrounded by firm rock.
    dome = land & _angle_in(theta, other_at - other_half * 0.3, other_half * 0.45) & (depth >= 2) & (depth < crust + 2)
    layer[dome] = BASALT
    # The pocket is a rectangle aligned with the grid: this way the roof and walls have
    # rock on both sides for any direction of gravity (see "arch" in simulation.py)
    # and the oil stays trapped.
    oil_at = other_at - other_half * 0.3
    oil_r = radius + float(waves(np.array([oil_at]))[0]) - 5.5
    ox, oy = int(cx + oil_r * math.cos(oil_at)), int(cy + oil_r * math.sin(oil_at))
    oil = np.zeros(r.shape, dtype=bool)
    oil[ox - 2 : ox + 3, oy - 1 : oy + 2] = True
    oil &= dome
    layer[oil] = OIL
    graphite = land & _angle_in(theta, main_at - main_half * 0.2, 0.06) & (depth >= 9) & (depth < 11)
    layer[graphite] = GRAPHITE
    glass = desert & (depth < 1) & (rng.random(r.shape) < 0.08)
    layer[glass] = GLASS  # sand fused by lightning
    salt_flat = (
        land
        & _angle_in(theta, other_at + other_half * 0.45, other_half * 0.25)
        & (depth < 1.2)
        & ~_angle_in(theta, lake_at, 0.3)
    )
    layer[salt_flat] = SALT
    # Diamonds at the bottom of the mantle.
    diamond_at = rng.uniform(-np.pi, np.pi)
    diamonds = (
        _angle_in(theta, diamond_at, 0.08)
        & (r > outer_core_r + 4)
        & (r < outer_core_r + 9)
        & (rng.random(r.shape) < 0.35)
    )
    layer[diamonds] = DIAMOND

    # Water: salty ocean in the basins, freshwater lake on the continent.
    lake_water = lake & ~solid & (r <= radius + relief + 3.5)
    ocean = ~solid & ~continent & (r <= sea) & ~lake
    layer[ocean] = BRINE
    layer[lake_water] = WATER
    temp = np.where(ocean | lake_water, 284.0, temp)

    # Glacier on the highest peak.
    peak = _angle_in(theta, peak_at, 0.05)
    glacier = peak & ~solid & (r <= surface + 2.5)
    layer[glacier] = WATER
    temp = np.where(glacier, 250.0, temp)

    filled = layer != EMPTY
    for material in np.unique(layer[filled]):
        mask = layer == material
        fill(world, xs[mask], ys[mask], int(material), temp[mask])

    # Atmosphere: denser below, rarefied above. Like real air, ~78% nitrogen and
    # ~21% oxygen, with a little carbon dioxide and steam.
    top = np.maximum(surface, sea)
    above = (world.cells == EMPTY) & (r > top) & (r < atmosphere)
    height = r - top
    air = above & (rng.random(r.shape) < 0.5 * np.exp(-height / 8.0))
    air_temp = 270.0 - 1.5 * height
    oxygen = air & (rng.random(r.shape) < 0.21 / 0.99)
    fill(world, xs[air & ~oxygen], ys[air & ~oxygen], NITROGEN, air_temp[air & ~oxygen])
    fill(world, xs[oxygen], ys[oxygen], OXYGEN, air_temp[oxygen])
    # A little carbon dioxide mixed into the air near the surface.
    co2 = air & (height < 8) & (rng.random(r.shape) < 0.04)
    fill(world, xs[co2], ys[co2], CO2, 280.0)
    vapor = (world.cells == EMPTY) & (r > top) & (height < 6) & (rng.random(r.shape) < 0.03)
    fill(world, xs[vapor], ys[vapor], WATER, 380.0)

    settle(world)
    _plant_forests(world, rng, forest & (depth >= 0) & (depth < 1), cx, cy)
    return world


def _plant_forests(world: World, rng, soil, cx, cy):
    """Grass, trees (trunks growing up, against gravity) and seeds on the soil.

    Grass covers almost all of the soil and the tree crowns touch each other: the
    forest is continuous, so a fire can run through it.
    """
    xs, ys = np.nonzero(soil & (world.cells == DIRT))
    grass = []
    for x, y in zip(xs.tolist(), ys.tolist(), strict=True):
        ux, uy = x + 0.5 - cx, y + 0.5 - cy
        norm = math.hypot(ux, uy)
        px, py = int(round(x + ux / norm)), int(round(y + uy / norm))
        if world.cells[px, py] in GAS_CELLS and rng.random() < 0.8:
            grass.append((px, py))
    order = rng.permutation(len(xs))
    for k in order[: len(xs) // 3]:
        x, y = int(xs[k]), int(ys[k])
        ux, uy = x + 0.5 - cx, y + 0.5 - cy
        norm = math.hypot(ux, uy)
        ux, uy = ux / norm, uy / norm
        height = int(rng.integers(3, 9))
        trunk = []
        for step in range(1, height + 1):
            px, py = int(round(x + ux * step)), int(round(y + uy * step))
            if not (0 <= px < world.width and 0 <= py < world.height):
                break
            if world.cells[px, py] not in GAS_CELLS:
                break
            trunk.append((px, py))
        if not trunk:
            continue
        # Crown: a few branches around the tip of the trunk.
        tx, ty = trunk[-1]
        crown = [
            (tx + ox, ty + oy)
            for ox in range(-2, 3)
            for oy in range(-2, 3)
            if ox * ox + oy * oy <= 5 and rng.random() < 0.6
        ]
        cells = [
            (px, py)
            for px, py in trunk + crown
            if 0 <= px < world.width and 0 <= py < world.height and world.cells[px, py] in GAS_CELLS
        ]
        if cells:
            px, py = zip(*cells, strict=True)
            fill(world, px, py, PLANT, 290.0)
    grass = [(px, py) for px, py in grass if world.cells[px, py] in GAS_CELLS]
    if grass:
        px, py = zip(*grass, strict=True)
        fill(world, px, py, PLANT, 290.0)
    # Seeds just above the grass (the soil is already almost fully covered).
    seeds = soil & (rng.random(soil.shape) < 0.05)
    sx, sy = np.nonzero(seeds)
    for x, y in zip(sx.tolist(), sy.tolist(), strict=True):
        ux, uy = x + 0.5 - cx, y + 0.5 - cy
        norm = math.hypot(ux, uy)
        for step in (1, 2):
            px, py = int(round(x + ux * step / norm)), int(round(y + uy * step / norm))
            if world.cells[px, py] in GAS_CELLS:
                fill(world, [px], [py], SEED, 290.0)
                break
    settle(world)


# ---- simple layered planets -----------------------------------------------------------


def layered(
    world: World, layers, r_solid, seed: int = 1, core_temp=2900.0, temp_noise=0.12, mixing=1.8, surface_temp=290.0
):
    """Wavy concentric layers: (material, outer radius, density, undulation)."""
    rng = np.random.default_rng(seed)
    cx, cy = world.width // 2, world.height // 2
    shapes = [_harmonics(rng, b, range(2, 8)) for *_, b in layers]
    r_max = int(max(r * (1 + b) for _, r, _, b in layers)) + 2
    for x in range(cx - r_max, cx + r_max + 1):
        for y in range(cy - r_max, cy + r_max + 1):
            if not (0 <= x < world.width and 0 <= y < world.height):
                continue
            r = float(np.hypot(x - cx, y - cy))
            theta = float(np.arctan2(y - cy, x - cx))
            jitter = rng.normal(0, mixing)
            for (material, outer, density, _), shape in zip(layers, shapes, strict=True):
                if r + jitter <= outer * (1 + shape(theta)[0]):
                    if r >= r_solid:
                        t = surface_temp
                    else:
                        t = surface_temp + (core_temp - surface_temp) * (1 - (r / r_solid) ** 2)
                        t *= 1 + rng.normal(0, temp_noise)
                    world.paint(x, y, material, temp=t, density=density)
                    break
    return world


def _scaled(world, radii):
    """Radii designed for a grid 150 cells high, scaled to this one."""
    return world.height / 150 * np.asarray(radii, dtype=float)


def normal(world: World, seed: int = 1):
    """Builds a planet in layers, of medium size."""
    r = _scaled(world, [21, 26, 31, 35, 47])
    return layered(
        world,
        [
            (IRON, r[0], 1.0, 0.09),
            (BASALT, r[1], 1.0, 0.09),
            (SAND, r[2], 1.0, 0.09),
            (DIRT, r[3], 1.0, 0.09),
            (WATER, r[4], 0.9, 0.09),
        ],
        r[3],
        seed,
    )


def big(world: World, seed: int = 1):
    """Builds a planet in layers, large enough to keep its atmosphere."""
    r = _scaled(world, [28, 40, 48, 54, 66])
    return layered(
        world,
        [
            (IRON, r[0], 1.0, 0.09),
            (BASALT, r[1], 1.0, 0.09),
            (SAND, r[2], 1.0, 0.09),
            (DIRT, r[3], 1.0, 0.09),
            (WATER, r[4], 0.9, 0.09),
        ],
        r[3],
        seed,
    )


# Name -> (builder, space temperature in K). The space temperature plays the role of
# the Sun: at 3 K the surface freezes.
PLANETS = {
    "earth": (earth, 260.0),
    "normal": (normal, 3.0),
    "big": (big, 3.0),
}


def build(name: str, width: int, height: int, seed: int = 1) -> World:
    """Creates a World with the requested planet, with the right space temperature."""
    builder, space = PLANETS[name]
    world = World(width, height, seed=seed, space_temp=space)
    builder(world, seed)
    return world
