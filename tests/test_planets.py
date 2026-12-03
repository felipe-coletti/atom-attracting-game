import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import planets  # noqa: E402
from particles import (  # noqa: E402
    BASALT, DIAMOND, IRON, LIQUID, MATERIALS, OIL, SOLID,
)

W, H = 360, 270


@pytest.fixture(scope="module")
def earth():
    return planets.build("terra", W, H)


def _at_radius(world, fraction):
    """Uma célula a `fraction` do raio da superfície, à direita do centro."""
    r = planets.EARTH_SIZE * H * fraction
    return int(W / 2 + r), int(H / 2)


def test_earth_has_every_element(earth):
    present = set(np.unique(earth.cells).tolist())
    missing = [m.name for k, m in MATERIALS.items() if k not in present]
    assert not missing


def test_earth_has_a_solid_inner_core_and_a_liquid_outer_core(earth):
    center = W // 2, H // 2
    assert earth.cells[center] == IRON and earth.state[center] == SOLID
    outer = _at_radius(earth, 0.47)
    assert earth.cells[outer] == IRON and earth.state[outer] == LIQUID


def test_earth_mantle_is_solid_basalt(earth):
    for fraction in (0.62, 0.75, 0.85):
        cell = _at_radius(earth, fraction)
        assert earth.cells[cell] in (BASALT, DIAMOND) and earth.state[cell] == SOLID


def test_earth_layers_and_deposits_survive_a_while():
    w = planets.build("terra", W, H)
    oil = int((w.cells == OIL).sum())
    for _ in range(150):
        w.step()
    center = W // 2, H // 2
    assert w.state[center] == SOLID
    assert w.state[_at_radius(w, 0.47)] == LIQUID
    # O petróleo continua preso (pode até aumentar: planta enterrada vira petróleo).
    assert (w.cells == OIL).sum() >= oil
