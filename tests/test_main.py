import os
import sys

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main  # noqa: E402

SIZES = [main.CANVAS_SIZE, (1280, 720), (500, 900), (1920, 1080), (1, 1)]


@pytest.mark.parametrize("size", SIZES)
def test_view_fits_in_the_window(size):
    view = main.fit_rect(size)
    assert view.left >= 0 and view.top >= 0 and view.right <= size[0] and view.bottom <= size[1]


@pytest.mark.parametrize("size", SIZES[:-1])
def test_mouse_hits_the_same_palette_element_at_any_size(size):
    view = main.fit_rect(size)
    for rect in main.palette_rects():
        x = view.x + round(rect.centerx * view.w / main.CANVAS_SIZE[0])
        y = view.y + round(rect.centery * view.h / main.CANVAS_SIZE[1])
        assert rect.collidepoint(main.to_canvas((x, y), view))


def test_initial_window_fits_on_a_small_screen(monkeypatch):
    for screen in ((1280, 720), (1366, 768), (1920, 1080), (800, 1280)):
        monkeypatch.setattr(main.pygame.display, "get_desktop_sizes", lambda: [screen])
        w, h = main.initial_window_size()
        assert w <= screen[0] and h <= screen[1]
