"""2D grid simulation where every particle attracts all the others.

Gravity
-------
The force on particle i is the sum of the pull of all the others, weaker with
distance:

    F_i = sum_{j != i} m_j * (p_j - p_i) / |p_j - p_i| ^ (FALLOFF + 1)

that is, magnitude m_j / r^FALLOFF in the direction of j. With FALLOFF = 1 we
get the "real" gravity of a 2D world; with FALLOFF = -1 we are back to the
plain sum of (p_j - p_i) from the first prototype, which pulls everything
towards the center of mass.

Computing this pair by pair would cost O(n²). Since the sum is a convolution of
the mass grid with a fixed kernel, it is done with an FFT, in O(G log G) for
grid size G, and gives exactly the same result as the direct sum.

The force only sets the direction of movement; the speed comes from the
material, the state and the temperature.

Heat (temperatures in kelvin)
-----------------------------
Each cell stores its thermal energy; temperature and state are derived from it
(see particles.py), which gives latent heat in state changes. Every tick:

- diffusion: neighbors exchange heat proportionally to the temperature difference;
- radiation: whatever touches the vacuum exchanges heat with space
  (Stefan-Boltzmann law, proportional to T⁴ - T_space⁴);
- radioactive decay: rocks generate a little heat all the time;
- falling: the potential energy of whatever falls turns into heat (and whatever
  rises cools down). Newly formed planets are born hot and cool over time.

Pressure (approximated by depth: how many layers of matter there are up to the
vacuum) raises the melting and boiling points. That is why the deep interior of
a hot planet can remain solid, like Earth's inner core.
"""

import math
import random
from array import array

import numpy as np

from particles import (
    BOIL,
    BRINE,
    BURN_PRODUCTS,
    CO2,
    COAL,
    DENSITY,
    DIAMOND,
    DIFFUSIVITY,
    DIRT,
    EMISSIVITY,
    EMPTY,
    FREEZES_INTO,
    GAS,
    GRAPHITE,
    HEAT_CAPACITY,
    IGNITION,
    LIQUID,
    MATERIALS,
    MELT,
    OIL,
    OXYGEN,
    PLANT,
    PRESSURE_BOIL,
    PRESSURE_MELT,
    QUENCH_INTO,
    RADIOGENIC,
    RIGID,
    ROOM_TEMP,
    SALT,
    SAND,
    SEED,
    SOLID,
    SPEED,
    WATER,
    energies_for,
    energy_for,
    natural_states,
    state_for,
    state_from_energy,
    temperature_from_energy,
)


FALLOFF = 1.0  # force ∝ 1 / r^FALLOFF
SPACE_TEMP = 3.0  # K; real space is close to 3 K. Adjustable in the game.
RADIATION = 2e-9  # radiation constant (J per tick per exposed side per K⁴)
RADIOGENIC_SCALE = 1.0  # multiplies the radioactive heat of each material
FALL_HEAT = 0.05  # fraction of the potential energy that turns into heat when falling
QUENCH_RATE = 90.0  # J lost in one tick above which solidification is "fast"
SKIP_STUCK = True  # skips particles that have nowhere to go (see World.mobile_mask)
# Margin (cells) around the particles where gravity and movement are computed.
# It must be larger than the maximum number of steps of a particle in one tick
# (very hot gas: 1.5 × 3 = 4.5).
MOVE_MARGIN = 6
# Distance (cells) to a mobile particle for a stuck particle to enter the
# movement loop: only those can be woken up in this tick. A falling block up to
# ~WAKE_RADIUS layers thick falls as a whole.
WAKE_RADIUS = 4
# Margin around the dense matter where heat and states are computed: it covers
# the nearby atmosphere. Gas farther away than this is rarefied and keeps the
# temperature it had.
HEAT_MARGIN = 12
PRESSURE_EVERY = 4  # how many ticks between recomputations of depth (pressure)
GRAVITY_EVERY = 3  # how many ticks between recomputations of the gravitational field
# Thermal agitation of gases against gravity: at each step, a gas moves in a
# random direction with chance A·T / (A·T + |g|), and otherwise descends. Where
# gravity is weak (small planets) it spreads out and escapes through the edge of
# the world; on a large planet, the atmosphere is held. Like Jeans escape.
GAS_AGITATION = 40.0
GAS_STEP_FRACTION = 0.35  # fraction of the gas particles that move each tick
# Turbulence: when agitated, a gas swaps places with another gas with this
# chance, and gases only separate by density if the difference exceeds
# GAS_STRATIFY. So nitrogen and oxygen (14% apart) stay mixed, as in real air,
# while carbon dioxide (~50% denser) tends to accumulate at the bottom.
GAS_MIX = 0.5
GAS_STRATIFY = 0.2
RIGID_SLIDE = 0.15  # chance of a rigid solid sliding diagonally (toppling)
MAX_TEMP = 6000.0

# ---- chemistry and biology (World.react) ---------------------------------------
# Chances per tick: transformations take a few seconds, not an instant.
DISSOLVE_CHANCE = 0.05  # salt touching fresh water: both become salt water
GERMINATE_CHANCE = 0.02  # seed resting on dirt, with open sky above
GERMINATE_TEMP = (275.0, 320.0)
LAND_PLANT_SIZE = (6, 14)  # cells a plant on dirt can grow
SAND_PLANT_SIZE = (2, 4)  # ... and a plant on sand (small)
LOOSE_PLANT_SPEED = 1.0  # speed of a plant that lost its support and is falling
GROW_CHANCE = 0.03
GROW_TEMP = (260.0, 330.0)
BRANCH_CHANCE = 0.15  # chance of the tip continuing to grow and also branching
CHAR_TEMP = 600.0  # above this, plants and seeds turn into coal (pyrolysis)
BURIAL_DEPTH = 3  # layers above a plant for it to count as buried
FOSSIL_CHANCE = 0.003
OIL_WINDOW = (320.0, 450.0)  # a buried plant in this range turns into oil; above it, coal
GRAPHITE_TEMP = 1000.0  # buried coal above this turns into graphite
DIAMOND_DEPTH = 15  # coal or graphite this deep and hot turns into diamond...
DIAMOND_TEMP = 1200.0
DIAMOND_BREAKDOWN_TEMP = 1900.0  # ... and a shallow, overheated diamond goes back to graphite

# ---- combustion (World._burn) ---------------------------------------------------
BURN_CHANCE = 0.6  # chance per tick of a hot fuel touching air to burn
FLAME_TEMP = 1700.0  # temperature of the combustion gases (a flame)
BURN_HEAT = 600.0  # J each burn passes to each neighbor (8): this is how fire spreads
OXYGEN_REACH = 3  # oxygen within this distance (cells) feeds the fire
OXYGEN_USE = 0.3  # chance of each burn using up the oxygen particle (each one feeds ~3)

# ---- photosynthesis (World._photosynthesis) -------------------------------------
PHOTOSYNTHESIS_CHANCE = 0.05  # per tick, carbon dioxide touching a plant turns into oxygen
MAX_PLANT_GROWTH = 14  # the carbon becomes plant: the plant gains growth up to this limit
_IGNITION = np.full(256, np.inf)
for _m, _t in IGNITION.items():
    _IGNITION[_m] = _t

# The 8 neighbors, in order of angle (0°, 45°, 90°, ...).
DIRECTIONS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
EIGHTH = math.pi / 4
# Largest angle between gravity and a direction the particle may try: the chosen
# direction is within 45° of the force; solids try up to ±45° more (diagonals)
# and liquids up to ±90° (flowing sideways). In eighths of a turn.
MAX_ANGLE_EIGHTHS = {SOLID: 2.0 + 1e-9, LIQUID: 3.0 + 1e-9}


# ---- tables for the movement loop -------------------------------------------
# Python lists indexed by material (or material * 3 + state): much faster than
# accessing NumPy arrays element by element inside a loop.
WALL = 255  # fictitious material for the grid border: never empty, never lighter
_DENS_TAB = [-1.0] * (256 * 3)
_SPEED_TAB = [0.0] * (256 * 3)
_HEAT_CAPACITY_FLAT = HEAT_CAPACITY.ravel()
_DIFFUSIVITY_FLAT = DIFFUSIVITY.ravel()
_EMISSIVITY_FLAT = EMISSIVITY.ravel()
_RIGID_TAB = [False] * (256 * 3)
_POWDER = [False] * 256
_MELT_L = [0.0] * 256
_BOIL_L = [0.0] * 256
for _id, _m in MATERIALS.items():
    _POWDER[_id], _MELT_L[_id], _BOIL_L[_id] = _m.powder, float(_m.melt), float(_m.boil)
    for _s in (SOLID, LIQUID, GAS):
        _DENS_TAB[_id * 3 + _s] = float(DENSITY[_id, _s])
        _RIGID_TAB[_id * 3 + _s] = bool(RIGID[_id, _s])
        _SPEED_TAB[_id * 3 + _s] = _m.phase(_s).speed
for _s in (SOLID, LIQUID, GAS):
    _DENS_TAB[WALL * 3 + _s] = math.inf
    _RIGID_TAB[WALL * 3 + _s] = True  # the edge of the world supports rock layers

# Directions a particle tries, in order, given the direction d of gravity and
# the randomly picked side: rigid solids only try d; those that slide also try
# the diagonals (d ± 1); fluids also try the sides (d ± 2).
# Indexed by [side][d], with side False (-1) or True (+1).
_RIGID_CANDS = [(d,) for d in range(8)]
_SLIDE_CANDS = [[(d, (d + s) & 7, (d - s) & 7) for d in range(8)] for s in (-1, 1)]
_FLUID_CANDS = [[(d, (d + s) & 7, (d - s) & 7, (d + 2 * s) & 7, (d - 2 * s) & 7) for d in range(8)] for s in (-1, 1)]


def pairwise_force(i, positions, masses=None, falloff=FALLOFF):
    """Direct O(n) sum of the force on positions[i]. Reference for tests."""
    xi, yi = positions[i]
    fx = fy = 0.0
    for j, (xj, yj) in enumerate(positions):
        if j == i:
            continue
        dx, dy = xj - xi, yj - yi
        r = math.hypot(dx, dy)
        if r == 0:
            continue
        w = (1.0 if masses is None else masses[j]) / r ** (falloff + 1)
        fx += w * dx
        fy += w * dy
    return fx, fy


def _smooth(n: int) -> int:
    """Smallest number >= n whose only prime factors are 2, 3 and 5."""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


class GravityField:
    """Gravitational field and potential via FFT, computed only where there are particles.

    The FFT runs over the rectangle containing the particles (plus a margin), not
    over the whole grid: the surrounding vacuum contributes no mass. The
    convolution kernels depend on the FFT size; to reuse them, the size is rounded
    up to the next number with only 2, 3 and 5 as factors (which the FFT computes
    quickly) and the last kernels used are cached.
    """

    MAX_KERNELS = 12

    def __init__(self, width: int, height: int, falloff: float = FALLOFF):
        self.width, self.height = width, height
        self.falloff = falloff
        self._kernels = {}

    def _kernel(self, shape: tuple[int, int]):
        if shape in self._kernels:
            self._kernels[shape] = self._kernels.pop(shape)  # most recent goes last
        else:
            if len(self._kernels) >= self.MAX_KERNELS:
                self._kernels.pop(next(iter(self._kernels)))  # discard the oldest
            ox = np.fft.fftfreq(shape[0], 1 / shape[0])[:, None]  # x offsets
            oy = np.fft.fftfreq(shape[1], 1 / shape[1])[None, :]
            r = np.hypot(ox, oy)
            r[0, 0] = 1.0
            w = r ** -(self.falloff + 1)
            w[0, 0] = 0.0
            # Potential φ(r) with F = -∇φ: log r for FALLOFF = 1, r^(1-a)/(1-a) otherwise.
            a = self.falloff
            phi = np.log(r) if a == 1 else r ** (1 - a) / (1 - a)
            phi[0, 0] = 0.0
            # Field at p = sum_q m_q (q - p) w(q - p) = -(m * K)(p), with K(d) = d w(d).
            # x and y go together in one complex kernel (x + iy): one inverse FFT instead of two.
            # Everything in single precision: half the FFT time, and more than enough precision
            # (the field only sets directions; the potential only sorts and heats falls).
            kfield = np.fft.fft2(-(ox + 1j * oy) * w).astype(np.complex64)
            kphi = np.fft.rfft2(phi).astype(np.complex64)
            self._kernels[shape] = (kfield, kphi)
        return self._kernels[shape]

    def compute(self, mass: np.ndarray, box=None, far_field: bool = False):
        """Returns (x field, y field, potential) with the size of `mass`.

        With `box` (a pair of slices), only the mass inside it is considered. Outside
        it the results are zero or, with `far_field`, come from the monopole
        approximation: all the mass of the box concentrated at its center of mass.
        That is how a planet attracts something distant, and it is good enough for the
        rarefied gas far from the surface.
        """
        if box is None:
            box = (slice(0, mass.shape[0]), slice(0, mass.shape[1]))
        sub = mass[box].astype(np.float32, copy=False)
        bw, bh = sub.shape
        # Zero padding to at least twice the size: the convolution does not wrap around.
        shape = (_smooth(2 * bw), _smooth(2 * bh))
        kfield, kphi = self._kernel(shape)
        m = np.fft.fft2(sub, s=shape)
        field = np.fft.ifft2(m * kfield)[:bw, :bh]
        # The spectrum of a real signal is symmetric: half of it is enough for the rfft.
        pot = np.fft.irfft2(m[:, : shape[1] // 2 + 1] * kphi, s=shape)[:bw, :bh]
        total = float(sub.sum())
        covers_all = sub.shape == mass.shape
        if far_field and total > 0 and not covers_all:
            xs = np.arange(mass.shape[0], dtype=np.float32)[:, None]
            ys = np.arange(mass.shape[1], dtype=np.float32)[None, :]
            bx = np.arange(box[0].start, box[0].stop, dtype=np.float32)
            by = np.arange(box[1].start, box[1].stop, dtype=np.float32)
            cx = float((sub.sum(axis=1) * bx).sum()) / total
            cy = float((sub.sum(axis=0) * by).sum()) / total
            dx, dy = cx - xs, cy - ys
            r2 = np.maximum(dx * dx + dy * dy, 1.0)
            a = self.falloff
            if a == 1:  # the default case, with no root or power
                w = total / r2
                p = 0.5 * total * np.log(r2)
            else:
                r = np.sqrt(r2)
                w = total / r ** (a + 1)
                p = total * r ** (1 - a) / (1 - a)
            fx, fy, p = dx * w, dy * w, p.astype(np.float32)
        else:
            fx = np.zeros(mass.shape, dtype=np.float32)
            fy = np.zeros(mass.shape, dtype=np.float32)
            p = np.zeros(mass.shape, dtype=np.float32)
        fx[box], fy[box], p[box] = field.real, field.imag, pot
        return fx, fy, p


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Expands the mask by `radius` cells in all directions (8-neighborhood)."""
    out = mask.copy()
    for _ in range(radius):
        grown = out.copy()
        grown[1:] |= out[:-1]
        grown[:-1] |= out[1:]
        out = grown.copy()
        out[:, 1:] |= grown[:, :-1]
        out[:, :-1] |= grown[:, 1:]
    return out


def depth_map(filled: np.ndarray) -> np.ndarray:
    """Depth of each cell: 0 at the surface, +1 for each layer inwards.

    Computed by successive erosions (remove the layer exposed to the vacuum, count,
    repeat). The erosions alternate between the 4-neighborhood (sides) and the
    8-neighborhood (with diagonals): with only one of them the layers would come
    out as diamonds or squares; alternating gives octagons, much closer to circles.
    The edges of the world count as walls, not as vacuum.
    """
    depth = np.zeros(filled.shape, dtype=np.int32)
    cur = filled.copy()
    padded = np.ones((filled.shape[0] + 2, filled.shape[1] + 2), dtype=bool)
    inner = padded[1:-1, 1:-1]
    diagonal = False
    while True:
        inner[...] = cur
        cur &= padded[:-2, 1:-1]
        cur &= padded[2:, 1:-1]
        cur &= padded[1:-1, :-2]
        cur &= padded[1:-1, 2:]
        if diagonal:
            cur &= padded[:-2, :-2]
            cur &= padded[2:, 2:]
            cur &= padded[:-2, 2:]
            cur &= padded[2:, :-2]
        diagonal = not diagonal
        if not cur.any():
            return depth
        depth += cur


class World:
    """The grid of particles, their temperature and everything that moves and changes them."""

    def __init__(
        self, width: int, height: int, seed: int | None = None, falloff: float = FALLOFF, space_temp: float = SPACE_TEMP
    ):
        self.width = width
        self.height = height
        self.space_temp = space_temp
        self.cells = np.zeros((width, height), dtype=np.uint8)  # material, indexed [x, y]
        self.state = np.zeros((width, height), dtype=np.uint8)  # SOLID / LIQUID / GAS
        self.energy = np.zeros((width, height))  # J/cm³
        self.temp = np.zeros((width, height))  # K, derived from the energy
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.ticks = 0
        self.gravity = GravityField(width, height, falloff)
        self.field = None
        self._fields = None
        self._pot = None
        # Melting/boiling points of each cell, raised by pressure.
        self.depth = np.zeros((width, height), dtype=np.int32)
        self.melt = np.zeros((width, height))
        self.boil = np.zeros((width, height))
        self.cooling = np.zeros((width, height))  # J lost in the last tick
        self.life = np.zeros((width, height), dtype=np.uint8)  # how much a plant still has to grow
        # Plants that lost their connection to the ground and are falling (see update_support).
        self.loose = np.zeros((width, height), dtype=bool)
        # Where each particle was (index x * height + y) when the gravitational field
        # was computed: the field includes its own pull at that place, which the
        # movement subtracts after it leaves.
        self.field_origin = np.arange(width * height, dtype=np.int64).reshape(width, height)

    # ---- editing ------------------------------------------------------
    def _brush(self, cx: int, cy: int, radius: int):
        for x in range(max(0, cx - radius), min(self.width, cx + radius + 1)):
            for y in range(max(0, cy - radius), min(self.height, cy + radius + 1)):
                if (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius:
                    yield x, y

    def paint(self, cx: int, cy: int, material: int, radius: int = 0, density: float = 1.0, temp: float = ROOM_TEMP):
        """Fills the empty cells of a circle with the material, at that temperature."""
        state = state_for(material, temp)
        energy = energy_for(material, temp, state)
        for x, y in self._brush(cx, cy, radius):
            if self.cells[x, y] == EMPTY and self.rng.random() < density:
                self.cells[x, y] = material
                self.state[x, y] = state
                self.energy[x, y] = energy
                self.temp[x, y] = temp
                self.melt[x, y] = MELT[material]  # pressure recomputed on the next tick
                self.boil[x, y] = BOIL[material]
                self.life[x, y] = 0

    def erase(self, cx: int, cy: int, radius: int = 0):
        """Empties the cells of a circle."""
        for x, y in self._brush(cx, cy, radius):
            self.cells[x, y] = EMPTY
            self.state[x, y] = SOLID
            self.energy[x, y] = 0.0
            self.temp[x, y] = 0.0
            self.life[x, y] = 0

    def heat(self, cx: int, cy: int, kelvin: float, radius: int = 0):
        """Heats (or cools, if negative) as if adding `kelvin` degrees.

        The energy added is kelvin × heat capacity of the current state; during a
        state change it goes into latent heat and the temperature does not rise.
        """
        self.cooling[:] = 0.0
        for x, y in self._brush(cx, cy, radius):
            m = self.cells[x, y]
            if m != EMPTY:
                e = max(0.0, self.energy[x, y] + kelvin * HEAT_CAPACITY[m, self.state[x, y]])
                self.cooling[x, y] = self.energy[x, y] - e
                self.energy[x, y] = e
        self._refresh_thermal()

    def count(self) -> int:
        """The number of particles."""
        return int(np.count_nonzero(self.cells))

    # ---- simulation ---------------------------------------------------
    def step(self):
        """Advances the world by one tick."""
        self.ticks += 1
        # The gravitational field changes slowly: recomputing it every GRAVITY_EVERY
        # ticks changes nothing visible and saves the FFT.
        if self._fields is None or (self.ticks - 1) % GRAVITY_EVERY == 0:
            self._compute_fields()
        # Depth changes slowly; between computations, the melting and boiling points
        # follow the particles that move.
        if (self.ticks - 1) % PRESSURE_EVERY == 0:
            self.update_pressure()
        self.exchange_heat()
        self.update_states()
        self.react()
        self.move()

    def _box(self, margin: int = 1, dense: bool = False):
        """Rectangle (with `margin` spare cells) containing the particles.

        With `dense`, only solids and liquids count: the rarefied gas that spreads far
        from the planets does not enlarge the box. Outside the rectangle there is only
        vacuum (or that gas), so gravity, pressure, heat, states and movement are
        computed only inside it.
        """
        occ = (self.cells != EMPTY) & (self.state != GAS) if dense else self.cells
        xs = np.flatnonzero(occ.any(axis=1))
        if len(xs) == 0:
            return None
        ys = np.flatnonzero(occ.any(axis=0))
        return (
            slice(max(xs[0] - margin, 0), min(xs[-1] + 1 + margin, self.width)),
            slice(max(ys[0] - margin, 0), min(ys[-1] + 1 + margin, self.height)),
        )

    def _dense_box(self):
        """Box for pressure, heat, states and chemistry: the dense matter and the
        nearby atmosphere (HEAT_MARGIN)."""
        return self._box(HEAT_MARGIN, dense=True) or self._box()

    def _compute_fields(self):
        mass = DENSITY[self.cells, self.state]
        mass[self.cells == EMPTY] = 0.0
        # Exact FFT around the dense matter (the margin covers whatever moves in this
        # tick); distant gas uses the monopole approximation.
        box = self._box(MOVE_MARGIN, dense=True) or self._box(MOVE_MARGIN)
        self._fields = self.gravity.compute(mass, box, far_field=True)
        self.field_origin = np.arange(self.width * self.height, dtype=np.int64).reshape(self.width, self.height)

    def update_pressure(self):
        """Depth of each cell and melting/boiling points raised by pressure.

        Gases exert no pressure: only solids and liquids count as layers.
        """
        self.depth.fill(0)
        box = self._dense_box()
        if box is None:
            return
        c = self.cells[box]
        depth = depth_map((c != EMPTY) & (self.state[box] != GAS))
        self.depth[box] = depth
        self.melt[box] = MELT[c] * (1.0 + PRESSURE_MELT[c] * depth)
        self.boil[box] = BOIL[c] * (1.0 + PRESSURE_BOIL[c] * depth)
        self.update_support(box)

    def update_support(self, box=None):
        """Marks the plants that lost their connection to the ground.

        A plant is anchored if it touches (8 neighbors) a solid that is not a plant,
        or an anchored plant: the tree is held up by the foot of its trunk and the
        branch by the tree. The others come loose and fall like solids.
        """
        self.loose.fill(False)
        box = box or self._dense_box()
        if box is None:
            return
        c, st = self.cells[box], self.state[box]
        plant = c == PLANT
        if not plant.any():
            return
        ground = (c != EMPTY) & (st == SOLID) & ~plant
        anchored = plant & _dilate(ground, 1)
        while True:
            grown = plant & _dilate(anchored, 1)
            if (grown == anchored).all():
                break
            anchored = grown
        self.loose[box] = plant & ~anchored

    def _temperature(self, box=None):
        """Temperature of the whole grid (0 in vacuum), computed only inside the rectangle."""
        t = self.temp.copy()  # outside the box (distant gas), the temperature does not change
        box = box or self._dense_box()
        if box is not None:
            c = self.cells[box]
            tb = temperature_from_energy(c, self.energy[box], self.melt[box], self.boil[box])
            tb[c == EMPTY] = 0.0
            t[box] = np.minimum(tb, MAX_TEMP)
        return t

    def exchange_heat(self):
        """Diffusion between neighbors, radiation into space and radioactive heat."""
        box = self._dense_box()
        self.cooling.fill(0.0)
        if box is None:
            return
        # self.temp comes from the end of the previous tick (movement only reordered
        # it): the heat of falling enters the balance at the end of this tick.
        cells, state, t = self.cells[box], self.state[box], self.temp[box]
        key = cells.astype(np.intp) * 3 + state  # a single index for the [material, state] tables
        occ = cells != EMPTY
        gas = occ & (state == GAS)
        # Where heat radiates through: vacuum, or a gas for anything that is not a gas
        # (the atmosphere is transparent to the surface; the gas itself only radiates
        # into the vacuum).
        empty = ~occ
        cap = _HEAT_CAPACITY_FLAT[key]
        # "Conductance" of each cell: fraction of the difference exchanged × heat capacity.
        g = _DIFFUSIVITY_FLAT[key] * cap  # vacuum has zero diffusivity
        delta = np.zeros_like(t)
        exposed = np.zeros_like(t)
        for axis in (0, 1):
            a = [slice(None)] * 2
            b = [slice(None)] * 2
            a[axis], b[axis] = slice(0, -1), slice(1, None)
            a, b = tuple(a), tuple(b)
            # Flux in each neighboring pair, limited by the worse conductor of the pair.
            flux = np.minimum(g[a], g[b]) * (t[b] - t[a])
            delta[a] += flux
            delta[b] -= flux
            exposed[a] += occ[a] & (empty[b] | (gas[b] & ~gas[a]))
            exposed[b] += occ[b] & (empty[a] | (gas[a] & ~gas[b]))
        # The edges of the world count as walls, not as vacuum.

        # Radiation: Stefan-Boltzmann, limited to 20% of the difference per tick so
        # that a very hot cell does not overshoot.
        ts = self.space_temp
        t2 = t * t
        rad = RADIATION * _EMISSIVITY_FLAT[key] * exposed * (t2 * t2 - ts**4)
        limit = 0.2 * cap * np.abs(t - ts)
        delta -= np.clip(rad, -limit, limit)

        delta += RADIOGENIC_SCALE * RADIOGENIC[cells]

        delta[~occ] = 0.0
        self.cooling[box] = -delta
        energy = self.energy[box]  # view: the changes go straight into self.energy
        energy += delta
        np.maximum(energy, 0.0, out=energy)
        energy[~occ] = 0.0
        self.temp = self._temperature(box)

    def update_states(self):
        """Updates the state from the energy (with latent heat).

        A liquid that solidifies may become another material: molten sand turns into
        glass, and lava turns into basalt if it cools slowly or obsidian if it cools
        fast (losing more than QUENCH_RATE J in the tick, as when touching water, the
        vacuum or the cooling tool).
        """
        box = self._dense_box()
        if box is None:
            return
        cells, state = self.cells[box], self.state[box]  # views: they modify the grid
        occ = cells != EMPTY
        new_state = state_from_energy(cells, self.energy[box], state, self.melt[box], self.boil[box])
        freezing = occ & (state == LIQUID) & (new_state == SOLID)
        if freezing.any():
            quenched = self.cooling[box][freezing] > QUENCH_RATE
            cells[freezing] = np.where(quenched, QUENCH_INTO[cells[freezing]], FREEZES_INTO[cells[freezing]])
        state[...] = np.where(occ, new_state, SOLID)

    # ---- chemistry and biology ------------------------------------------
    def react(self):
        """Transformations that are not just state changes.

        Gas escaping through the edge of the world, salt dissolving, salt water
        boiling, seeds germinating, plants growing and organic matter turning into
        oil, coal, graphite and diamond.
        """
        self._escape_gas()
        box = self._dense_box()
        if box is None:
            return
        self._dissolve_salt(box)
        self._separate_brine(box)
        self._burn(box)
        self._photosynthesis(box)
        self._grow_plants(box)
        self._fossilize(box)

    def _convert(self, xs, ys, material, state=None):
        """Swaps the material of the given cells, keeping the temperature.

        Without `state`, each cell takes the natural state of the new material at
        that temperature. The energy is recomputed for the new material.
        """
        if len(xs) == 0:
            return
        mat = np.full(len(xs), material, dtype=np.uint8)
        temp = self.temp[xs, ys]
        st = natural_states(mat, temp) if state is None else np.full(len(xs), state, np.uint8)
        self.cells[xs, ys] = material
        self.state[xs, ys] = st
        self.energy[xs, ys] = energies_for(mat, temp, st)
        depth = self.depth[xs, ys]
        self.melt[xs, ys] = MELT[material] * (1.0 + PRESSURE_MELT[material] * depth)
        self.boil[xs, ys] = BOIL[material] * (1.0 + PRESSURE_BOIL[material] * depth)
        self.life[xs, ys] = 0

    def _clear(self, xs, ys):
        self.cells[xs, ys] = EMPTY
        self.state[xs, ys] = SOLID
        self.energy[xs, ys] = 0.0
        self.temp[xs, ys] = 0.0
        self.life[xs, ys] = 0
        self.loose[xs, ys] = False

    def _escape_gas(self):
        """Gas that reaches the edge of the world escapes into space."""
        edge = np.zeros(self.cells.shape, dtype=bool)
        edge[[0, -1], :] = True
        edge[:, [0, -1]] = True
        xs, ys = np.nonzero(edge & (self.cells != EMPTY) & (self.state == GAS))
        self._clear(xs, ys)

    def _dissolve_salt(self, box):
        """Salt touching fresh water: both become salt water."""
        xs, ys = np.nonzero(self.cells[box] == SALT)
        if len(xs) == 0:
            return
        xs, ys = xs + box[0].start, ys + box[1].start
        solid = self.state[xs, ys] == SOLID
        xs, ys = xs[solid], ys[solid]
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = xs + dx, ys + dy
            inside = (nx >= 0) & (nx < self.width) & (ny >= 0) & (ny < self.height)
            nx, ny = np.clip(nx, 0, self.width - 1), np.clip(ny, 0, self.height - 1)
            pairs = (
                inside
                & (self.cells[nx, ny] == WATER)
                & (self.state[nx, ny] == LIQUID)
                & (self.cells[xs, ys] == SALT)
                & (self.np_rng.random(len(xs)) < DISSOLVE_CHANCE)
            )
            # Each water cell dissolves only one grain at a time.
            _, first = np.unique(nx[pairs] * self.height + ny[pairs], return_index=True)
            ax, ay = xs[pairs][first], ys[pairs][first]
            self._convert(ax, ay, BRINE)
            self._convert(nx[pairs][first], ny[pairs][first], BRINE)

    def _separate_brine(self, box):
        """Salt water that boiled separates into steam and salt crystals."""
        boiled = (self.cells[box] == BRINE) & (self.state[box] == GAS)
        xs, ys = np.nonzero(boiled)
        if len(xs) == 0:
            return
        xs, ys = xs + box[0].start, ys + box[1].start
        to_salt = self.np_rng.random(len(xs)) < 0.5
        self._convert(xs[to_salt], ys[to_salt], SALT)
        self._convert(xs[~to_salt], ys[~to_salt], WATER, GAS)

    def _burn(self, box):
        """Combustion: fuel above its ignition temperature and touching air.

        The cell becomes hot gas (carbon dioxide or water vapor, at the temperature
        of a flame), uses up a nearby air cell (the oxygen) and heats its neighbors,
        which may catch fire too. Without air there is no fire: in a closed space, it
        goes out when the air runs out.
        """
        cells, temp = self.cells[box], self.temp[box]
        hot = temp >= _IGNITION[cells]
        if not hot.any():
            return
        x0, y0 = box[0].start, box[1].start
        for x, y in self._lucky(box, hot, BURN_CHANCE):
            x, y = x + x0, y + y0
            fuel = int(self.cells[x, y])
            if fuel not in BURN_PRODUCTS:
                continue
            neighbours = [n for n in (self._cell(x, y, d) for d in range(8)) if n is not None]
            air = self._air_near(x, y)
            if not air:
                continue
            if self.rng.random() < OXYGEN_USE:  # the oxygen is used up
                ax, ay = air[self.rng.randrange(len(air))]
                self._clear(np.array([ax]), np.array([ay]))
            for n in neighbours:
                if self.cells[n] != EMPTY:
                    self.energy[n] += BURN_HEAT
            self.temp[x, y] = FLAME_TEMP
            product = self.rng.choice(BURN_PRODUCTS[fuel])
            self._convert(np.array([x]), np.array([y]), product, GAS)

    def _photosynthesis(self, box):
        """Carbon dioxide touching a living plant turns into oxygen.

        The carbon does not come out separately: as in real photosynthesis, it becomes
        the body of the plant, which gains growth. This closes the fire cycle: burning
        uses up plants and oxygen and produces carbon dioxide; plants give the oxygen
        back.
        """
        xs, ys = np.nonzero(self.cells[box] == CO2)
        if len(xs) == 0:
            return
        xs, ys = xs + box[0].start, ys + box[1].start
        gas = self.state[xs, ys] == GAS
        xs, ys = xs[gas], ys[gas]
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            px = np.clip(xs + dx, 0, self.width - 1)
            py = np.clip(ys + dy, 0, self.height - 1)
            temp = self.temp[px, py]
            alive = (
                (self.cells[px, py] == PLANT)
                & (self.cells[xs, ys] == CO2)
                & (temp >= GROW_TEMP[0])
                & (temp <= GROW_TEMP[1])
                & (self.np_rng.random(len(xs)) < PHOTOSYNTHESIS_CHANCE)
            )
            if not alive.any():
                continue
            self._convert(xs[alive], ys[alive], OXYGEN, GAS)
            growth = self.life[px[alive], py[alive]].astype(np.int32) + 1
            self.life[px[alive], py[alive]] = np.minimum(growth, MAX_PLANT_GROWTH)

    def _air_near(self, x, y):
        """Oxygen (gas) cells within OXYGEN_REACH cells of (x, y).

        The atmosphere is made of scattered particles with vacuum between them: each
        particle represents the region of gas around it.
        """
        r = OXYGEN_REACH
        x0, x1 = max(x - r, 0), min(x + r + 1, self.width)
        y0, y1 = max(y - r, 0), min(y + r + 1, self.height)
        ax, ay = np.nonzero((self.cells[x0:x1, y0:y1] == OXYGEN) & (self.state[x0:x1, y0:y1] == GAS))
        return list(zip((ax + x0).tolist(), (ay + y0).tolist(), strict=True))

    def _touches_air(self, xs, ys):
        """Which of the given cells have oxygen (gas) within OXYGEN_REACH cells."""
        air = _dilate((self.cells == OXYGEN) & (self.state == GAS), OXYGEN_REACH)
        return air[xs, ys]

    def _gravity_dir(self, x, y):
        """Index (0 to 7) of the neighbor closest to the direction of gravity."""
        fx, fy = self._fields[0][x, y], self._fields[1][x, y]
        if fx == 0 and fy == 0:
            return None
        return int(round(math.atan2(fy, fx) / EIGHTH)) % 8

    def _cell(self, x, y, d):
        dx, dy = DIRECTIONS[d % 8]
        nx, ny = x + dx, y + dy
        if 0 <= nx < self.width and 0 <= ny < self.height:
            return nx, ny
        return None

    def _open_sky(self, nx_ny):
        """Cell free for a plant: empty or with gas."""
        if nx_ny is None:
            return False
        return self.cells[nx_ny] == EMPTY or self.state[nx_ny] == GAS

    def _grow_plants(self, box):
        """Seeds germinate and plants grow upwards (against gravity)."""
        if self._fields is None:
            self._compute_fields()
        x0, y0 = box[0].start, box[1].start

        # Germination: a seed resting on dirt or sand, with open sky above (vacuum or
        # gas) and a mild temperature. Underwater it stays dormant.
        for x, y in self._lucky(box, self.cells[box] == SEED, GERMINATE_CHANCE):
            x, y = x + x0, y + y0
            if not GERMINATE_TEMP[0] <= self.temp[x, y] <= GERMINATE_TEMP[1]:
                continue
            d = self._gravity_dir(x, y)
            if d is None or not self._open_sky(self._cell(x, y, d + 4)):
                continue
            below = self._cell(x, y, d)
            if below is None:
                continue
            if self.state[below] != SOLID or self.cells[below] not in (DIRT, SAND):
                continue
            size = LAND_PLANT_SIZE if self.cells[below] == DIRT else SAND_PLANT_SIZE
            self._convert(np.array([x]), np.array([y]), PLANT, SOLID)
            self.life[x, y] = self.rng.randint(*size)

        # Growth: the tip of the plant (life > 0) grows upwards, sometimes crooked,
        # and sometimes branches.
        tips = (self.cells[box] == PLANT) & (self.life[box] > 0)
        for x, y in self._lucky(box, tips, GROW_CHANCE):
            x, y = x + x0, y + y0
            if not GROW_TEMP[0] <= self.temp[x, y] <= GROW_TEMP[1]:
                continue
            d = self._gravity_dir(x, y)
            if d is None:
                continue
            target = self._cell(x, y, d + 4 + self.rng.choice((-1, 0, 0, 1)))
            if not self._open_sky(target):
                continue
            tx, ty = target
            if self.cells[tx, ty] != EMPTY:
                self._clear(np.array([tx]), np.array([ty]))  # the plant takes the place of the gas
            self.temp[tx, ty] = self.temp[x, y]
            self._convert(np.array([tx]), np.array([ty]), PLANT, SOLID)
            self.life[tx, ty] = self.life[x, y] - 1
            if self.rng.random() >= BRANCH_CHANCE:
                self.life[x, y] = 0

    def _lucky(self, box, mask, chance):
        """Positions (in the box) of `mask` picked at random with the given chance."""
        xs, ys = np.nonzero(mask)
        keep = self.np_rng.random(len(xs)) < chance
        return zip(xs[keep].tolist(), ys[keep].tolist(), strict=True)

    def _fossilize(self, box):
        """Organic matter and carbon changing with heat and pressure."""
        cells = self.cells[box]
        relevant = (cells == PLANT) | (cells == SEED) | (cells == COAL) | (cells == GRAPHITE) | (cells == DIAMOND)
        xs, ys = np.nonzero(relevant)
        if len(xs) == 0:
            return
        xs, ys = xs + box[0].start, ys + box[1].start
        mat, temp, depth = self.cells[xs, ys], self.temp[xs, ys], self.depth[xs, ys]
        chance = self.np_rng.random(len(xs)) < FOSSIL_CHANCE
        organic = (mat == PLANT) | (mat == SEED)
        buried = organic & (depth >= BURIAL_DEPTH) & chance
        carbon = (mat == COAL) | (mat == GRAPHITE)
        rules = [
            # A very hot plant or seed, covered and without air, turns into coal
            # (pyrolysis). At the surface it remains a plant and catches fire when
            # there is air (see _burn).
            (organic & (temp >= CHAR_TEMP) & (depth >= 1) & ~self._touches_air(xs, ys), COAL),
            # Buried plant: warm, it turns into oil; hotter, into coal.
            (buried & (temp >= OIL_WINDOW[0]) & (temp < OIL_WINDOW[1]), OIL),
            (buried & (temp >= OIL_WINDOW[1]), COAL),
            # Buried, very hot coal turns into graphite.
            ((mat == COAL) & (depth >= BURIAL_DEPTH) & (temp >= GRAPHITE_TEMP) & chance, GRAPHITE),
            # Very deep and hot coal or graphite turns into diamond.
            (carbon & (depth >= DIAMOND_DEPTH) & (temp >= DIAMOND_TEMP) & chance, DIAMOND),
            # Shallow, overheated diamond goes back to graphite.
            ((mat == DIAMOND) & (depth < DIAMOND_DEPTH) & (temp >= DIAMOND_BREAKDOWN_TEMP) & chance, GRAPHITE),
        ]
        for mask, material in rules:
            self._convert(xs[mask], ys[mask], material)

    def _refresh_thermal(self):
        self.update_pressure()
        self.update_states()
        self.temp = self._temperature()

    def move(self):
        """Moves the particles, from the deepest in the gravity well to the uppermost.

        This loop is the only part of the simulation done particle by particle, in
        pure Python. To make it fast:

        - the grid gets a "wall" border (WALL) and is flattened: each cell is an
          integer index, neighbors are sums of fixed offsets and there is no need to
          check for leaving the grid;
        - material and state live in ``bytearray`` (fast access and conversion back to
          NumPy without copying);
        - energy, temperature and melting/boiling points are not swapped at every
          step: the loop only records where each cell came from (``src``) and at the
          end the arrays are reordered all at once with NumPy;
        - gravity direction, speeds and densities come from tables computed before the
          loop.
        """
        if np.count_nonzero(self.cells) < 2:
            self.field = None
            return
        if self._fields is None:
            self._compute_fields()
        self._pot = self._fields[2]
        self.field = self._fields[:2]
        # Everything is done inside the rectangle of the particles, with room for
        # whatever moves (MOVE_MARGIN): the wall border of the box is never reached in
        # one tick, except where it coincides with the real edge of the world.
        box = self._box(MOVE_MARGIN)
        fx, fy, pot = (f[box] for f in self._fields)
        cells, state_grid = self.cells[box], self.state[box]
        w, h = cells.shape
        hp = h + 2
        size = (w + 2) * hp

        cb = bytearray(np.pad(cells, 1, constant_values=WALL).tobytes())
        sb = bytearray(np.pad(state_grid, 1).tobytes())

        # Direction of gravity in each cell, in eighths of a turn: between the two
        # neighbors closest to the real angle, the particle picks at random, weighted
        # by proximity. So, on average, it follows the exact direction and clusters
        # come out round instead of octagonal. lo = -1 marks a null field.
        # array.array built from the NumPy bytes: without creating one Python object
        # per cell, as .tolist() would.
        angle = np.arctan2(fy, fx) / EIGHTH
        lo = np.floor(angle)
        frac_l = array("d", np.pad(angle - lo, 1).astype(np.float64).tobytes())
        lo = lo.astype(np.int8) % 8
        lo[(fx == 0) & (fy == 0)] = -1
        lo_l = array("b", np.pad(lo, 1, constant_values=-1).tobytes())
        pot_l = array("d", np.pad(pot, 1).astype(np.float64).tobytes())
        temp_l = array("d", np.pad(self.temp[box], 1).astype(np.float64).tobytes())
        loose_l = bytearray(np.pad(self.loose[box], 1).tobytes())
        gmag_l = array("d", np.pad(np.hypot(fx, fy), 1).astype(np.float64).tobytes())
        fx_l = array("d", np.pad(fx, 1).astype(np.float64).tobytes())
        fy_l = array("d", np.pad(fy, 1).astype(np.float64).tobytes())
        # Index in the whole grid of each cell of the bordered box, and where each
        # particle was when the field was computed.
        gx0, gy0 = box[0].start - 1, box[1].start - 1
        full = np.arange(gx0, gx0 + w + 2)[:, None] * self.height + np.arange(gy0, gy0 + h + 2)[None, :]
        full_l = array("q", full.astype(np.int64).tobytes())
        origin_l = array("q", np.pad(self.field_origin[box], 1).tobytes())
        height = self.height
        self_exp = (FALLOFF + 1) / 2

        # Order: whatever is at the bottom of the gravity well moves first, making room
        # for what comes from above (as Falling Sand processes from bottom to top).
        xs, ys = np.nonzero(cells)
        st_p = state_grid[xs, ys]
        if SKIP_STUCK:
            mobile = self._mobile(cells, state_grid, self.loose[box], (xs + 1) * hp + (ys + 1), angle[xs, ys], st_p)
            # Only a fraction of the gas moves each tick (gas is most of the work in an
            # atmosphere, and the shape of the atmosphere does not depend on speed).
            gas = st_p == GAS
            mobile[gas] &= self.np_rng.random(int(gas.sum())) < GAS_STEP_FRACTION
            # The loop takes the mobile particles and those near them (WAKE_RADIUS): only
            # these can be woken up in this tick by something that moved away. The others
            # are left out without even being visited.
            near = np.zeros(cells.shape, dtype=bool)
            near[xs[mobile], ys[mobile]] = True
            near = _dilate(near, WAKE_RADIUS)
            keep = near[xs, ys]
            xs, ys, mobile = xs[keep], ys[keep], mobile[keep]
        else:
            mobile = np.ones(len(xs), dtype=bool)
        order = np.argsort(pot[xs, ys])
        xs, ys, mobile = xs[order], ys[order], mobile[order]
        order_l = ((xs + 1) * hp + (ys + 1)).tolist()
        mobile_l = mobile.tolist()

        # src: which cell the content of each cell came from.
        src = array("q", np.arange(size, dtype=np.int64).tobytes())
        gains = array("d", bytes(8 * size))  # heat of falling, by source cell
        moved = bytearray(size)
        woken = bytearray(size)  # neighbors of whatever moved away in this tick
        ones3 = b"\x01\x01\x01"

        offs = [dx * hp + dy for dx, dy in DIRECTIONS]
        fluid_c, slide_c, rigid_c = _FLUID_CANDS, _SLIDE_CANDS, _RIGID_CANDS
        dens_tab, speed_tab, rigid_tab = _DENS_TAB, _SPEED_TAB, _RIGID_TAB
        powder_l, melt_l, boil_l = _POWDER, _MELT_L, _BOIL_L
        rand = self.rng.random
        atan2, floor, eighth = math.atan2, math.floor, EIGHTH
        east, west, south, north = offs[0], offs[4], offs[2], offs[6]

        def supported(i, d):
            """Rigid solid supported on its sides by other rigid solids (or by the edge
            of the world), relative to gravity d: with vertical gravity, the sides are
            east and west; horizontal, north and south; diagonal, either pair will do."""
            # d = 0, 4 (horizontal) or diagonal
            if (
                (d & 2 == 0 or d & 1)
                and rigid_tab[cb[i + north] * 3 + sb[i + north]]
                and rigid_tab[cb[i + south] * 3 + sb[i + south]]
            ):
                return True
            # d = 2, 6 (vertical) or diagonal
            return bool(
                (d & 2 or d & 1)
                and rigid_tab[cb[i + east] * 3 + sb[i + east]]
                and rigid_tab[cb[i + west] * 3 + sb[i + west]]
            )

        fall_heat, agitation, rigid_slide = FALL_HEAT, GAS_AGITATION, RIGID_SLIDE
        gas_mix, gas_stratify = GAS_MIX, 1.0 - GAS_STRATIFY
        skip = SKIP_STUCK
        any_move = False

        for i, can_move in zip(order_l, mobile_l, strict=True):
            if not can_move and not woken[i]:
                continue
            if moved[i]:
                continue
            m = cb[i]
            if m == EMPTY:
                continue
            st = sb[i]
            key = m * 3 + st
            # Speed (cells per tick): solids move at the base speed; liquids get more
            # fluid as they heat up (from 1x at melting to 2x at boiling) and gases more
            # agitated (+1x every 500 K, up to 3x).
            speed = speed_tab[key]
            if m == PLANT and loose_l[src[i]]:
                speed = LOOSE_PLANT_SPEED  # lost its support: falls
            if st == LIQUID:
                f = (temp_l[src[i]] - melt_l[m]) / max(1, boil_l[m] - melt_l[m])
                speed *= 1.0 + (0.0 if f < 0 else 1.0 if f > 1 else f)
            elif st == GAS:
                f = 1.0 + max(temp_l[src[i]] - boil_l[m], 0) / 500.0
                speed *= f if f < 3.0 else 3.0
            steps = int(speed)
            if rand() < speed - steps:
                steps += 1
            my_d = dens_tab[key]
            my_rigid = rigid_tab[key]
            start = i
            if st == GAS:
                heat = agitation * temp_l[src[i]]
            for _ in range(steps):
                agitated = st == GAS and rand() * (heat + gmag_l[i]) < heat
                if agitated:
                    # Thermal agitation: one step in a random direction.
                    cands = rigid_c[int(rand() * 8)]
                else:
                    origin = origin_l[src[i]]
                    here = full_l[i]
                    if origin == here:
                        d = lo_l[i]
                        if d < 0:
                            break
                        if rand() < frac_l[i]:
                            d = (d + 1) & 7
                    else:
                        # The particle left the place where it was when the field was computed:
                        # subtract its own pull at that place.
                        ox, oy = divmod(origin, height)
                        cx, cy = divmod(here, height)
                        dx, dy = ox - cx, oy - cy
                        wself = my_d / (dx * dx + dy * dy) ** self_exp
                        gx = fx_l[i] - dx * wself
                        gy = fy_l[i] - dy * wself
                        if gx == 0 and gy == 0:
                            break
                        a = atan2(gy, gx) / eighth
                        d = floor(a)
                        if rand() < a - d:
                            d += 1
                        d &= 7
                    if st != SOLID:
                        cands = fluid_c[rand() < 0.5][d]
                    elif powder_l[m] or rand() < rigid_slide:
                        cands = slide_c[rand() < 0.5][d]
                    else:
                        cands = rigid_c[d]
                nxt = -1
                k = 0
                for c in cands:
                    j = i + offs[c]
                    t = cb[j]
                    if t == EMPTY:
                        cb[j], sb[j], cb[i], sb[i] = m, st, EMPTY, SOLID
                        src[i], src[j] = src[j], src[i]
                        gains[src[j]] += fall_heat * my_d * (pot_l[i] - pot_l[j])
                        nxt = j
                        break
                    # Sinks into whatever is less dense (only in the direction of the force,
                    # not sideways). Rigid solids are only crossed by liquids: dirt does not
                    # pass through a buried plant, but water makes ice float. A rigid solid
                    # supported on both sides by other rigid solids (a rock layer) holds up
                    # like an arch: it does not sink into what is below. And a rigid solid
                    # resting on rock does not topple sideways into a liquid or powder (the
                    # wall of a pocket stays standing).
                    if k < 3 and not moved[j]:
                        ts = sb[j]
                        tkey = t * 3 + ts
                        od = dens_tab[tkey]
                        mixing = False
                        if st == GAS and ts == GAS:
                            # Turbulence: when agitated, gases mix; and they only separate by density
                            # if the difference is large.
                            if agitated and t != m and rand() < gas_mix:
                                mixing = True
                            elif od >= my_d * gas_stratify:
                                k += 1
                                continue
                        if (
                            (mixing or od < my_d)
                            and (st == LIQUID or not rigid_tab[tkey])
                            and not (
                                my_rigid
                                and (supported(i, d) or (c != d and rigid_tab[cb[i + offs[d]] * 3 + sb[i + offs[d]]]))
                            )
                        ):
                            cb[j], sb[j], cb[i], sb[i] = m, st, t, ts
                            src[i], src[j] = src[j], src[i]
                            gains[src[j]] += fall_heat * my_d * (pot_l[i] - pot_l[j])
                            gains[src[i]] += fall_heat * od * (pot_l[j] - pot_l[i])  # whatever rose cools down
                            moved[i] = 1  # the displaced particle has already "moved" in this tick
                            nxt = j
                            break
                    k += 1
                if nxt < 0:
                    break
                any_move = True
                if skip:
                    # Only the neighborhood the particle left can gain options (an empty cell,
                    # or something lighter that swapped places); occupying the destination cell
                    # only takes options away from its neighbors.
                    woken[i - hp - 1 : i - hp + 2] = ones3
                    woken[i - 1 : i + 2] = ones3
                    woken[i + hp - 1 : i + hp + 2] = ones3
                i = nxt
            # Only mark what really moved: a particle that stood still can still be
            # displaced by a denser one in this same tick.
            if i != start:
                moved[i] = 1

        if any_move:
            inner = (slice(1, -1), slice(1, -1))
            self.cells[box] = np.frombuffer(cb, dtype=np.uint8).reshape(w + 2, hp)[inner]
            self.state[box] = np.frombuffer(sb, dtype=np.uint8).reshape(w + 2, hp)[inner]
            perm = np.frombuffer(src, dtype=np.int64)
            energy = np.pad(self.energy[box], 1).ravel() + np.frombuffer(gains, dtype=np.float64)
            np.maximum(energy, 0.0, out=energy)
            self.energy[box] = energy[perm].reshape(w + 2, hp)[inner]
            for arr in (self.temp, self.melt, self.boil, self.life, self.loose):
                arr[box] = np.pad(arr[box], 1).ravel()[perm].reshape(w + 2, hp)[inner]
            origin = np.frombuffer(origin_l, dtype=np.int64)[perm]
            self.field_origin[box] = origin.reshape(w + 2, hp)[inner]

    def mobile_mask(self, fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
        """Grid with True for the particles that have any chance of moving."""
        xs, ys = np.nonzero(self.cells)
        angle = np.arctan2(fy, fx) / EIGHTH
        flat = (xs + 1) * (self.height + 2) + (ys + 1)
        mask = np.zeros(self.cells.shape, dtype=bool)
        mask[xs, ys] = self._mobile(self.cells, self.state, self.loose, flat, angle[xs, ys], self.state[xs, ys])
        return mask

    @staticmethod
    def _mobile(
        cells: np.ndarray,
        state_grid: np.ndarray,
        loose: np.ndarray,
        flat: np.ndarray,
        angle: np.ndarray,
        state: np.ndarray,
    ) -> np.ndarray:
        """Which of the given particles have any chance of moving in this tick.

        A particle only moves to an empty neighbor or swaps with a less dense one, and
        only tries directions within MAX_ANGLE_EIGHTHS of gravity. If none of the 8
        neighbors will do, it is stuck: inside a planet this is true for almost all of
        them, and the movement loop (the expensive part, in Python) skips them. Gases
        are agitated in any direction and are never skipped.

        `cells` and `state_grid` are the grid (or a box of it), `flat` the indices of
        the particles in that grid with a 1-cell border, `angle` the direction of
        gravity in eighths of a turn and `state` the state of each one.
        """
        hp = cells.shape[1] + 2
        occ = cells != EMPTY
        dens = np.where(occ, DENSITY[cells, state_grid], -1.0)  # empty: lighter than everything
        dens_p = np.pad(dens, 1, constant_values=np.inf).ravel()  # the edges of the world are walls
        rigid_p = np.pad(RIGID[cells, state_grid] & occ, 1).ravel()
        mine = dens_p[flat]
        liquid = state == LIQUID  # only liquids pass through rigid solids
        offsets = [dx * hp + dy for dx, dy in DIRECTIONS]
        mobile = state == GAS

        # 1st stage, cheap: is there any empty or lighter, passable neighbor, in any
        # direction? Inside a body almost nothing gets past this.
        candidate = np.zeros(len(flat), dtype=bool)
        for off in offsets:
            nb = flat + off
            candidate |= (dens_p[nb] < mine) & (liquid | ~rigid_p[nb])
        idx = np.flatnonzero(candidate & ~mobile)

        # 2nd stage, only for those that passed: is that neighbor in a direction the
        # particle tries (within MAX_ANGLE_EIGHTHS of gravity)?
        if len(idx):
            f, a, mi, liq = flat[idx], angle[idx], mine[idx], liquid[idx]
            limit = np.where(state[idx] == SOLID, MAX_ANGLE_EIGHTHS[SOLID], MAX_ANGLE_EIGHTHS[LIQUID])
            ok = np.zeros(len(idx), dtype=bool)
            for k, off in enumerate(offsets):
                # Angular distance between direction k and gravity, in eighths (0 to 4).
                dist = np.abs((k - a + 4.0) % 8.0 - 4.0)
                nb = f + off
                ok |= (dens_p[nb] < mi) & (liq | ~rigid_p[nb]) & (dist <= limit)
            mobile[idx] = ok

        # Whatever does not move by itself (anchored plants, speed 0) never enters the
        # loop: it only moves when something else pushes it.
        px, py = flat // hp - 1, flat % hp - 1
        still = (SPEED[cells[px, py], state] == 0) & ~loose[px, py]
        return mobile & ~still
