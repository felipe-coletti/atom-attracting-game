"""Simulação em grade 2D onde cada partícula atrai todas as outras.

Força sobre a partícula i (direção do movimento):

    F_i = soma_{j != i} (p_j - p_i) = (S - p_i) - (n - 1) * p_i

onde S é a soma das posições de todas as partículas. Como S é calculado uma
única vez por tick, o custo é O(n) em vez de O(n²). O módulo da força é
ignorado: ele só define a direção; a velocidade vem do tipo e da temperatura.
"""
import math
import random

import numpy as np

from particles import EMPTY, REFERENCE_TEMP, TYPES, speed_for

# As 8 vizinhanças, em ordem de ângulo (0°, 45°, 90°, ...).
DIRECTIONS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
EIGHTH = math.pi / 4


def force_on(x: int, y: int, sum_x: int, sum_y: int, n: int) -> tuple[int, int]:
    """Soma dos vetores (p_j - p_i) para todas as outras partículas j."""
    return (sum_x - x) - (n - 1) * x, (sum_y - y) - (n - 1) * y


def direction_index(fx: float, fy: float, rng: random.Random) -> int:
    """Converte a força numa das 8 direções da grade.

    Sorteia entre as duas direções vizinhas ao ângulo real, com peso
    proporcional à proximidade. Assim, na média, a partícula segue a direção
    exata e os aglomerados ficam redondos em vez de octogonais.
    """
    a = math.atan2(fy, fx) / EIGHTH
    lo = math.floor(a)
    idx = lo + 1 if rng.random() < a - lo else lo
    return idx % 8


class World:
    def __init__(self, width: int, height: int, seed: int | None = None):
        self.width = width
        self.height = height
        self.cells = np.zeros((width, height), dtype=np.uint8)   # indexado [x, y]
        self.temp = np.full((width, height), REFERENCE_TEMP, dtype=np.int16)
        self.rng = random.Random(seed)
        self.center: tuple[float, float] | None = None

    # ---- edição -------------------------------------------------------
    def _brush(self, cx: int, cy: int, radius: int):
        for x in range(max(0, cx - radius), min(self.width, cx + radius + 1)):
            for y in range(max(0, cy - radius), min(self.height, cy + radius + 1)):
                if (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius:
                    yield x, y

    def paint(self, cx: int, cy: int, kind: int, radius: int = 0, density: float = 1.0):
        for x, y in self._brush(cx, cy, radius):
            if self.cells[x, y] == EMPTY and self.rng.random() < density:
                self.cells[x, y] = kind
                self.temp[x, y] = REFERENCE_TEMP

    def erase(self, cx: int, cy: int, radius: int = 0):
        for x, y in self._brush(cx, cy, radius):
            self.cells[x, y] = EMPTY
            self.temp[x, y] = REFERENCE_TEMP

    def heat(self, cx: int, cy: int, delta: int, radius: int = 0):
        for x, y in self._brush(cx, cy, radius):
            if self.cells[x, y] != EMPTY:
                self.temp[x, y] = max(-273, min(int(self.temp[x, y]) + delta, 2000))

    def count(self) -> int:
        return int(np.count_nonzero(self.cells))

    # ---- simulação ----------------------------------------------------
    def step(self):
        xs, ys = np.nonzero(self.cells)
        n = len(xs)
        if n == 0:
            self.center = None
            return
        sum_x, sum_y = int(xs.sum()), int(ys.sum())
        cx, cy = sum_x / n, sum_y / n
        self.center = (cx, cy)
        if n < 2:
            return

        # Quem está mais perto do centro se move primeiro, para abrir espaço
        # para quem vem de fora (como o Falling Sand processa de baixo pra cima).
        order = np.argsort((xs - cx) ** 2 + (ys - cy) ** 2)
        moved = np.zeros(self.cells.shape, dtype=bool)

        for i in order:
            x, y = int(xs[i]), int(ys[i])
            if moved[x, y] or self.cells[x, y] == EMPTY:
                continue
            kind = int(self.cells[x, y])
            speed = speed_for(kind, int(self.temp[x, y]))
            steps = int(speed) + (1 if self.rng.random() < speed - int(speed) else 0)
            start = (x, y)
            for _ in range(steps):
                fx, fy = force_on(x, y, sum_x, sum_y, n)
                if fx == 0 and fy == 0:
                    break
                nxt = self._try_move(x, y, kind, direction_index(fx, fy, self.rng), moved)
                if nxt is None:
                    break
                x, y = nxt
            # Só marca quem realmente andou: uma partícula parada ainda pode
            # ser deslocada por outra mais densa neste mesmo tick.
            if (x, y) != start:
                moved[x, y] = True

    def _try_move(self, x, y, kind, d, moved):
        pt = TYPES[kind]
        side = [1, -1] if self.rng.random() < 0.5 else [-1, 1]
        candidates = [d, d + side[0], d + side[1]]
        if pt.liquid:
            candidates += [d + 2 * side[0], d + 2 * side[1]]
        for k, c in enumerate(candidates):
            dx, dy = DIRECTIONS[c % 8]
            nx, ny = x + dx, y + dy
            if not (0 <= nx < self.width and 0 <= ny < self.height):
                continue
            target = int(self.cells[nx, ny])
            if target == EMPTY:
                self._swap(x, y, nx, ny)
                return nx, ny
            # Afunda no material menos denso (só na direção da força, não de lado).
            if k < 3 and not moved[nx, ny] and TYPES[target].density < pt.density:
                self._swap(x, y, nx, ny)
                moved[x, y] = True  # a partícula deslocada já "andou" neste tick
                return nx, ny
        return None

    def _swap(self, x, y, nx, ny):
        c, t = self.cells, self.temp
        c[x, y], c[nx, ny] = c[nx, ny], c[x, y]
        t[x, y], t[nx, ny] = t[nx, ny], t[x, y]
