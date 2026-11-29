import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from particles import EMPTY, SAND, WATER  # noqa: E402
from simulation import World, force_on  # noqa: E402


def test_force_matches_manual_example():
    # Partículas em (0,0), (2,3), (1,4), (-5,-4): a força na primeira é
    # x = 2 + 1 - 5 = -2 e y = 3 + 4 - 4 = 3.
    pts = [(0, 0), (2, 3), (1, 4), (-5, -4)]
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    assert force_on(0, 0, sx, sy, len(pts)) == (-2, 3)


def test_force_is_translation_invariant():
    pts = [(10, 10), (12, 13), (11, 14), (5, 6)]
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    assert force_on(10, 10, sx, sy, len(pts)) == (-2, 3)


def test_two_particles_attract():
    w = World(50, 50, seed=1)
    w.paint(5, 25, SAND)
    w.paint(45, 25, SAND)
    for _ in range(30):
        w.step()
    xs = sorted(int(x) for x, _ in zip(*w.cells.nonzero()))
    assert xs[1] - xs[0] <= 2


def test_particles_are_conserved():
    w = World(60, 60, seed=2)
    w.paint(15, 15, SAND, radius=5)
    w.paint(45, 45, WATER, radius=5)
    before = {k: int((w.cells == k).sum()) for k in (SAND, WATER)}
    for _ in range(50):
        w.step()
    after = {k: int((w.cells == k).sum()) for k in (SAND, WATER)}
    assert before == after
    assert int((w.cells != EMPTY).sum()) == sum(before.values())
