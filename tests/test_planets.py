import unittest

import numpy as np

import planets
from particles import (
    BASALT,
    DIAMOND,
    IRON,
    LIQUID,
    MATERIALS,
    OIL,
    SOLID,
)


W, H = 360, 270


def _at_radius(world, fraction):
    """A cell at `fraction` of the surface radius, to the right of the center."""
    r = planets.EARTH_SIZE * H * fraction
    return int(W / 2 + r), int(H / 2)


class PlanetsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Built once: the tests only look at it.
        cls.earth = planets.build("earth", W, H)

    def test_earth_has_every_element(self):
        earth = self.earth
        present = set(np.unique(earth.cells).tolist())
        missing = [m.name for k, m in MATERIALS.items() if k not in present]
        assert not missing

    def test_earth_has_a_solid_inner_core_and_a_liquid_outer_core(self):
        earth = self.earth
        center = W // 2, H // 2
        assert earth.cells[center] == IRON and earth.state[center] == SOLID
        outer = _at_radius(earth, 0.47)
        assert earth.cells[outer] == IRON and earth.state[outer] == LIQUID

    def test_earth_mantle_is_solid_basalt(self):
        earth = self.earth
        for fraction in (0.62, 0.75, 0.85):
            cell = _at_radius(earth, fraction)
            assert earth.cells[cell] in (BASALT, DIAMOND) and earth.state[cell] == SOLID

    def test_earth_layers_and_deposits_survive_a_while(self):
        w = planets.build("earth", W, H)
        oil = int((w.cells == OIL).sum())
        for _ in range(150):
            w.step()
        center = W // 2, H // 2
        assert w.state[center] == SOLID
        assert w.state[_at_radius(w, 0.47)] == LIQUID
        # The oil stays trapped (it may even increase: buried plants turn into oil).
        assert (w.cells == OIL).sum() >= oil
