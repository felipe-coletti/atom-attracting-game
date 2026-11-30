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

Calor (temperaturas em kelvin)
------------------------------
Cada célula guarda sua energia térmica; temperatura e estado saem dela (ver
particles.py), o que dá calor latente nas mudanças de estado. A cada tick:

- difusão: vizinhos trocam calor proporcionalmente à diferença de temperatura;
- irradiação: quem toca o vácuo troca calor com o espaço (lei de
  Stefan-Boltzmann, proporcional a T⁴ - T_espaço⁴);
- compressão: quem tem muita massa em volta (o interior dos planetas) é
  aquecido pela pressão. Planetas grandes ficam com núcleo quente e
  superfície fria; planetas pequenos esfriam por inteiro.
"""
import math
import random

import numpy as np

from particles import (
    DENSITY, DIFFUSIVITY, EMPTY, FREEZES_INTO, GAS, HEAT_CAPACITY, LIQUID, MATERIALS,
    ROOM_TEMP, SOLID, energy_for, speed_for, state_for, state_from_energy,
    temperature_from_energy,
)

FALLOFF = 1.0              # força ∝ 1 / r^FALLOFF
SPACE_TEMP = 3.0           # K; o espaço real fica perto de 3 K. Ajustável no jogo.
RADIATION = 2e-9           # constante de irradiação (J por tick por lado exposto por K⁴)
COMPRESSION_RADIUS = 10    # raio (células) da vizinhança usada para medir a pressão
COMPRESSION_HEAT = 3.0     # J por tick ganhos por uma célula sob pressão máxima
GAS_RANDOMNESS = 0.6       # chance de um gás andar numa direção aleatória (agitação)
RIGID_SLIDE = 0.15         # chance de um sólido rígido escorregar pela diagonal (tombar)
MAX_TEMP = 6000.0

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
    """Campo gravitacional, potencial e massa local da grade inteira via FFT."""

    def __init__(self, width: int, height: int, falloff: float = FALLOFF,
                 local_radius: int = COMPRESSION_RADIUS):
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
        disk = (np.hypot(ox, oy) <= local_radius).astype(float)
        self.disk_area = disk.sum()
        self.kdisk = np.fft.rfft2(disk)

    def compute(self, mass: np.ndarray):
        """Devolve (campo x, campo y, potencial, massa num disco em volta de cada célula)."""
        m = np.fft.fft2(mass, s=self.shape)
        crop = (slice(0, self.width), slice(0, self.height))
        field = np.fft.ifft2(m * self.kfield)[crop]
        # O espectro de um sinal real é simétrico: a metade dele basta para a rfft.
        half = m[:, : self.shape[1] // 2 + 1]
        pot = np.fft.irfft2(half * self.kphi, s=self.shape)[crop]
        local = np.fft.irfft2(half * self.kdisk, s=self.shape)[crop]
        return field.real, field.imag, pot, local


class World:
    def __init__(self, width: int, height: int, seed: int | None = None,
                 falloff: float = FALLOFF, space_temp: float = SPACE_TEMP):
        self.width = width
        self.height = height
        self.space_temp = space_temp
        self.cells = np.zeros((width, height), dtype=np.uint8)    # material, indexado [x, y]
        self.state = np.zeros((width, height), dtype=np.uint8)    # SOLID / LIQUID / GAS
        self.energy = np.zeros((width, height))                   # J/cm³
        self.temp = np.zeros((width, height))                     # K, derivada da energia
        self.rng = random.Random(seed)
        self.gravity = GravityField(width, height, falloff)
        self.field = None
        self._fields = None

    # ---- edição -------------------------------------------------------
    def _brush(self, cx: int, cy: int, radius: int):
        for x in range(max(0, cx - radius), min(self.width, cx + radius + 1)):
            for y in range(max(0, cy - radius), min(self.height, cy + radius + 1)):
                if (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius:
                    yield x, y

    def paint(self, cx: int, cy: int, material: int, radius: int = 0,
              density: float = 1.0, temp: float = ROOM_TEMP):
        state = state_for(material, temp)
        energy = energy_for(material, temp, state)
        for x, y in self._brush(cx, cy, radius):
            if self.cells[x, y] == EMPTY and self.rng.random() < density:
                self.cells[x, y] = material
                self.state[x, y] = state
                self.energy[x, y] = energy
                self.temp[x, y] = temp

    def erase(self, cx: int, cy: int, radius: int = 0):
        for x, y in self._brush(cx, cy, radius):
            self.cells[x, y] = EMPTY
            self.energy[x, y] = 0.0
            self.temp[x, y] = 0.0

    def heat(self, cx: int, cy: int, kelvin: float, radius: int = 0):
        """Esquenta (ou esfria, se negativo) como se somasse `kelvin` graus.

        A energia somada é kelvin × capacidade térmica do estado atual; numa
        mudança de estado ela vai para o calor latente e a temperatura não sobe.
        """
        for x, y in self._brush(cx, cy, radius):
            m = self.cells[x, y]
            if m != EMPTY:
                e = self.energy[x, y] + kelvin * HEAT_CAPACITY[m, self.state[x, y]]
                self.energy[x, y] = max(0.0, e)
        self._refresh_thermal()

    def count(self) -> int:
        return int(np.count_nonzero(self.cells))

    # ---- simulação ----------------------------------------------------
    def step(self):
        self._compute_fields()
        self.exchange_heat()
        self.update_states()
        self.move()

    def _compute_fields(self):
        mass = DENSITY[self.cells, self.state]
        mass[self.cells == EMPTY] = 0.0
        self._fields = self.gravity.compute(mass)

    def exchange_heat(self):
        """Difusão entre vizinhos, irradiação para o espaço e aquecimento por compressão."""
        occ = self.cells != EMPTY
        if not occ.any():
            return
        t = self.temp
        cap = HEAT_CAPACITY[self.cells, self.state]
        # "Condutância" de cada célula: fração da diferença trocada × capacidade térmica.
        g = np.where(occ, DIFFUSIVITY[self.cells, self.state] * cap, 0.0)
        delta = np.zeros_like(t)
        exposed = np.zeros_like(t)
        for axis in (0, 1):
            a = [slice(None)] * 2
            b = [slice(None)] * 2
            a[axis], b[axis] = slice(0, -1), slice(1, None)
            a, b = tuple(a), tuple(b)
            # Fluxo em cada par vizinho, limitado pelo pior condutor do par.
            flux = np.minimum(g[a], g[b]) * (t[b] - t[a])
            delta[a] += flux
            delta[b] -= flux
            exposed[a] += occ[a] & ~occ[b]
            exposed[b] += occ[b] & ~occ[a]
        # As bordas do mundo contam como paredes, não como vácuo.

        # Irradiação: Stefan-Boltzmann, limitada a 20% da diferença por tick
        # para não "passar do ponto" numa célula muito quente.
        ts = self.space_temp
        rad = RADIATION * exposed * (t ** 4 - ts ** 4)
        limit = 0.2 * cap * np.abs(t - ts)
        delta -= np.clip(rad, -limit, limit)

        # Compressão: proporcional ao quadrado da fração de massa em volta.
        if self._fields is None:
            self._compute_fields()
        local = self._fields[3]
        pressure = np.clip(local / (self.gravity.disk_area * 3.0), 0.0, 2.0)
        delta += COMPRESSION_HEAT * pressure ** 2

        delta[~occ] = 0.0
        self.energy += delta
        np.maximum(self.energy, 0.0, out=self.energy)
        self.energy[~occ] = 0.0
        self.temp = np.minimum(temperature_from_energy(self.cells, self.energy), MAX_TEMP)

    def update_states(self):
        """Atualiza o estado pela energia (com calor latente).

        Um líquido que solidifica pode virar outro material (areia derretida
        que esfria vira vidro).
        """
        occ = self.cells != EMPTY
        new_state = state_from_energy(self.cells, self.energy, self.state)
        freezing = occ & (self.state == LIQUID) & (new_state == SOLID)
        self.cells[freezing] = FREEZES_INTO[self.cells[freezing]]
        self.state[occ] = new_state[occ]
        self.state[~occ] = SOLID

    def _refresh_thermal(self):
        self.update_states()
        self.temp = temperature_from_energy(self.cells, self.energy)
        self.temp[self.cells == EMPTY] = 0.0

    def move(self):
        xs, ys = np.nonzero(self.cells)
        n = len(xs)
        if n < 2:
            self.field = None
            return
        if self._fields is None:
            self._compute_fields()
        fx, fy, pot, _ = self._fields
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
            speed = speed_for(material, state, float(self.temp[x, y]))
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
        self._fields = None

    def _try_move(self, x, y, material, state, d, moved):
        side = [1, -1] if self.rng.random() < 0.5 else [-1, 1]
        candidates = [d]
        if (state != SOLID or MATERIALS[material].powder
                or self.rng.random() < RIGID_SLIDE):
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
        for a in (self.cells, self.state, self.energy, self.temp):
            a[x, y], a[nx, ny] = a[nx, ny], a[x, y]
