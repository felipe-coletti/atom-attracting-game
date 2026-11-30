"""Simulação em grade 2D onde cada partícula atrai todas as outras.

Gravidade
---------
A força sobre a partícula i é a soma da atração de todas as outras, mais
fraca com a distância:

    F_i = soma_{j != i} m_j * (p_j - p_i) / |p_j - p_i| ^ (FALLOFF + 1)

ou seja, intensidade m_j / r^FALLOFF na direção de j. Com FALLOFF = 1 temos
a gravidade "de verdade" de um mundo 2D; com FALLOFF = -1 voltamos à soma
simples de (p_j - p_i) do primeiro protótipo, que puxa tudo para o centro de
massa.

Calcular isso par a par custaria O(n²). Como a soma é uma convolução da
grade de massas com um núcleo fixo, ela é feita com FFT, em O(G log G) no
tamanho G da grade, e dá exatamente o mesmo resultado que a soma direta.

A força define só a direção do movimento; a velocidade vem do material, do
estado e da temperatura.

Temperatura
-----------
Partículas vizinhas trocam calor (difusão) e as que tocam o vácuo irradiam
lentamente para o espaço. A temperatura define o estado de cada partícula.
"""
import math
import random

import numpy as np

from particles import (
    AMBIENT_TEMP, BOIL, CONDUCTIVITY, DENSITY, EMPTY, FREEZES_INTO, GAS, LIQUID,
    MATERIALS, MELT, SOLID, speed_for,
)

FALLOFF = 1.0            # força ∝ 1 / r^FALLOFF
RADIATION = 0.001        # fração da diferença para AMBIENT_TEMP perdida por lado exposto
GAS_RANDOMNESS = 0.6     # chance de um gás andar numa direção aleatória (agitação)
MIN_TEMP, MAX_TEMP = -273, 5000

# As 8 vizinhanças, em ordem de ângulo (0°, 45°, 90°, ...).
DIRECTIONS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
EIGHTH = math.pi / 4


def pairwise_force(i, positions, masses=None, falloff=FALLOFF):
    """Soma direta (O(n)) da força sobre positions[i]. Referência para testes."""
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


class GravityField:
    """Calcula o campo gravitacional e o potencial da grade inteira via FFT."""

    def __init__(self, width: int, height: int, falloff: float = FALLOFF):
        self.width, self.height = width, height
        self.shape = (2 * width, 2 * height)  # preenchimento com zeros: sem "dar a volta"
        ox = np.fft.fftfreq(self.shape[0], 1 / self.shape[0])[:, None]  # deslocamentos em x
        oy = np.fft.fftfreq(self.shape[1], 1 / self.shape[1])[None, :]
        r = np.hypot(ox, oy)
        r[0, 0] = 1.0
        w = r ** -(falloff + 1)
        w[0, 0] = 0.0
        # Potencial φ(r) com F = -∇φ: log r para FALLOFF = 1, r^(1-a)/(1-a) nos demais.
        phi = np.log(r) if falloff == 1 else r ** (1 - falloff) / (1 - falloff)
        phi[0, 0] = 0.0
        # Campo em p = soma_q m_q (q - p) w(q - p) = -(m * K)(p), com K(d) = d w(d).
        # x e y vão juntos num núcleo complexo (x + iy): uma FFT inversa em vez de duas.
        self.kfield = np.fft.fft2(-(ox + 1j * oy) * w)
        self.kphi = np.fft.rfft2(phi)

    def compute(self, mass: np.ndarray):
        m = np.fft.fft2(mass, s=self.shape)
        crop = (slice(0, self.width), slice(0, self.height))
        field = np.fft.ifft2(m * self.kfield)[crop]
        # O espectro de um sinal real é simétrico: a metade dele basta para a rfft.
        half = m[:, : self.shape[1] // 2 + 1]
        pot = np.fft.irfft2(half * self.kphi, s=self.shape)[crop]
        return field.real, field.imag, pot


class World:
    def __init__(self, width: int, height: int, seed: int | None = None, falloff: float = FALLOFF):
        self.width = width
        self.height = height
        self.cells = np.zeros((width, height), dtype=np.uint8)    # material, indexado [x, y]
        self.state = np.zeros((width, height), dtype=np.uint8)    # SOLID / LIQUID / GAS
        self.temp = np.full((width, height), AMBIENT_TEMP, dtype=np.int32)
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.gravity = GravityField(width, height, falloff)
        self.field = None

    # ---- edição -------------------------------------------------------
    def _brush(self, cx: int, cy: int, radius: int):
        for x in range(max(0, cx - radius), min(self.width, cx + radius + 1)):
            for y in range(max(0, cy - radius), min(self.height, cy + radius + 1)):
                if (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius:
                    yield x, y

    def paint(self, cx: int, cy: int, material: int, radius: int = 0,
              density: float = 1.0, temp: int = AMBIENT_TEMP):
        for x, y in self._brush(cx, cy, radius):
            if self.cells[x, y] == EMPTY and self.rng.random() < density:
                self.cells[x, y] = material
                self.temp[x, y] = temp
                self.state[x, y] = self._state_of(material, temp)

    def erase(self, cx: int, cy: int, radius: int = 0):
        for x, y in self._brush(cx, cy, radius):
            self.cells[x, y] = EMPTY
            self.temp[x, y] = AMBIENT_TEMP

    def heat(self, cx: int, cy: int, delta: int, radius: int = 0):
        for x, y in self._brush(cx, cy, radius):
            if self.cells[x, y] != EMPTY:
                self.temp[x, y] = max(MIN_TEMP, min(int(self.temp[x, y]) + delta, MAX_TEMP))

    @staticmethod
    def _state_of(material: int, temp: int) -> int:
        if temp < MELT[material]:
            return SOLID
        return LIQUID if temp < BOIL[material] else GAS

    def count(self) -> int:
        return int(np.count_nonzero(self.cells))

    # ---- simulação ----------------------------------------------------
    def step(self):
        self.diffuse_heat()
        self.update_states()
        self.move()

    def diffuse_heat(self):
        """Troca de calor entre vizinhos (4-vizinhança) e irradiação para o vácuo."""
        occ = self.cells != EMPTY
        if not occ.any():
            return
        t = self.temp.astype(np.float64)
        k = np.where(occ, CONDUCTIVITY[self.cells], 0.0)
        delta = np.zeros_like(t)
        exposed = np.zeros_like(t)
        # Fluxo em cada par horizontal e vertical; condutividade do par = a menor.
        for axis in (0, 1):
            a = [slice(None)] * 2
            b = [slice(None)] * 2
            a[axis], b[axis] = slice(0, -1), slice(1, None)
            a, b = tuple(a), tuple(b)
            both = occ[a] & occ[b]
            flux = np.where(both, np.minimum(k[a], k[b]) * (t[b] - t[a]), 0.0)
            delta[a] += flux
            delta[b] -= flux
            exposed[a] += occ[a] & ~occ[b]
            exposed[b] += occ[b] & ~occ[a]
        # As bordas do mundo contam como paredes, não como vácuo.
        delta -= RADIATION * exposed * (t - AMBIENT_TEMP)
        delta[~occ] = 0.0
        # Arredondamento estocástico: mantém a temperatura inteira sem "travar"
        # diferenças pequenas (que um arredondamento comum zeraria).
        step = np.floor(delta + self.np_rng.random(delta.shape)).astype(np.int32)
        np.clip(self.temp + step, MIN_TEMP, MAX_TEMP, out=self.temp)

    def update_states(self):
        """Atualiza o estado de cada partícula pela temperatura.

        Um líquido que solidifica pode virar outro material (areia derretida
        que esfria vira vidro).
        """
        occ = self.cells != EMPTY
        new_state = np.where(self.temp < MELT[self.cells], SOLID,
                             np.where(self.temp < BOIL[self.cells], LIQUID, GAS)).astype(np.uint8)
        freezing = occ & (self.state == LIQUID) & (new_state == SOLID)
        self.cells[freezing] = FREEZES_INTO[self.cells[freezing]]
        self.state[occ] = new_state[occ]

    def move(self):
        xs, ys = np.nonzero(self.cells)
        n = len(xs)
        if n < 2:
            self.field = None
            return
        mass = DENSITY[self.cells, self.state]
        mass[self.cells == EMPTY] = 0.0
        fx, fy, pot = self.gravity.compute(mass)
        self.field = (fx, fy)

        # Quem está no fundo do poço gravitacional se move primeiro, abrindo
        # espaço para quem vem de cima (como o Falling Sand processa de baixo
        # para cima).
        order = np.argsort(pot[xs, ys])
        moved = np.zeros(self.cells.shape, dtype=bool)

        for i in order:
            x, y = int(xs[i]), int(ys[i])
            if moved[x, y] or self.cells[x, y] == EMPTY:
                continue
            material, state = int(self.cells[x, y]), int(self.state[x, y])
            speed = speed_for(material, state, int(self.temp[x, y]))
            steps = int(speed) + (1 if self.rng.random() < speed - int(speed) else 0)
            start = (x, y)
            for _ in range(steps):
                if state == GAS and self.rng.random() < GAS_RANDOMNESS:
                    d = self.rng.randrange(8)
                else:
                    gx, gy = fx[x, y], fy[x, y]
                    if gx == 0 and gy == 0:
                        break
                    d = direction_index(gx, gy, self.rng)
                nxt = self._try_move(x, y, material, state, d, moved)
                if nxt is None:
                    break
                x, y = nxt
            # Só marca quem realmente andou: uma partícula parada ainda pode
            # ser deslocada por outra mais densa neste mesmo tick.
            if (x, y) != start:
                moved[x, y] = True

    def _try_move(self, x, y, material, state, d, moved):
        side = [1, -1] if self.rng.random() < 0.5 else [-1, 1]
        candidates = [d]
        if state != SOLID or MATERIALS[material].powder:
            candidates += [d + side[0], d + side[1]]
        if state != SOLID:
            candidates += [d + 2 * side[0], d + 2 * side[1]]
        my_density = DENSITY[material, state]
        for k, c in enumerate(candidates):
            dx, dy = DIRECTIONS[c % 8]
            nx, ny = x + dx, y + dy
            if not (0 <= nx < self.width and 0 <= ny < self.height):
                continue
            target = self.cells[nx, ny]
            if target == EMPTY:
                self._swap(x, y, nx, ny)
                return nx, ny
            # Afunda no que é menos denso (só na direção da força, não de lado).
            if (k < 3 and not moved[nx, ny]
                    and DENSITY[target, self.state[nx, ny]] < my_density):
                self._swap(x, y, nx, ny)
                moved[x, y] = True  # a partícula deslocada já "andou" neste tick
                return nx, ny
        return None

    def _swap(self, x, y, nx, ny):
        for a in (self.cells, self.state, self.temp):
            a[x, y], a[nx, ny] = a[nx, ny], a[x, y]
