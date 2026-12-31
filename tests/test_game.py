import unittest

import game
from tests.patches import Patches


SIZES = [game.CANVAS_SIZE, (1280, 720), (500, 900), (1920, 1080), (1, 1)]


class GameTest(unittest.TestCase):
    def test_view_fits_in_the_window(self):
        for size in SIZES:
            with self.subTest(size=size):
                view = game.fit_rect(size)
                assert view.left >= 0 and view.top >= 0 and view.right <= size[0] and view.bottom <= size[1]

    def test_mouse_hits_the_same_palette_element_at_any_size(self):
        for size in SIZES[:-1]:
            with self.subTest(size=size):
                view = game.fit_rect(size)
                for rect in game.palette_rects():
                    x = view.x + round(rect.centerx * view.w / game.CANVAS_SIZE[0])
                    y = view.y + round(rect.centery * view.h / game.CANVAS_SIZE[1])
                    assert rect.collidepoint(game.to_canvas((x, y), view))

    def test_initial_window_fits_on_a_small_screen(self):
        patches = Patches(self)
        for screen in ((1280, 720), (1366, 768), (1920, 1080), (800, 1280)):
            patches.setattr(game.pygame.display, "get_desktop_sizes", lambda screen=screen: [screen])
            w, h = game.initial_window_size()
            assert w <= screen[0] and h <= screen[1]
