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
- decaimento radioativo: rochas geram um pouco de calor o tempo todo;
- queda: a energia potencial de quem cai vira calor (e quem sobe esfria).
  Planetas recém-formados nascem quentes e esfriam com o tempo.

A pressão (aproximada pela profundidade: quantas camadas de matéria há até o
vácuo) sobe os pontos de fusão e ebulição. Por isso o fundo de um planeta
quente pode continuar sólido, como o núcleo interno da Terra.
"""
import math
import random
from array import array

import numpy as np

from particles import (
    BOIL, DENSITY, DIFFUSIVITY, EMPTY, FREEZES_INTO, GAS, HEAT_CAPACITY, LIQUID, MATERIALS, QUENCH_INTO,
    MELT, PRESSURE_BOIL, PRESSURE_MELT, RADIOGENIC, ROOM_TEMP, SOLID, energy_for,
    state_for, state_from_energy, temperature_from_energy,
)

FALLOFF = 1.0              # força ∝ 1 / r^FALLOFF
SPACE_TEMP = 3.0           # K; o espaço real fica perto de 3 K. Ajustável no jogo.
RADIATION = 2e-9           # constante de irradiação (J por tick por lado exposto por K⁴)
RADIOGENIC_SCALE = 1.0     # multiplica o calor radioativo de cada material
FALL_HEAT = 0.05           # fração da energia potencial que vira calor ao cair
QUENCH_RATE = 90.0         # J perdidos num tick acima dos quais a solidificação é "rápida"
SKIP_STUCK = True          # pula partículas que não têm para onde ir (ver World.mobile_mask)
# Folga (células) em volta das partículas onde gravidade e movimento são
# calculados. Precisa ser maior que o máximo de passos de uma partícula num
# tick (gás muito quente: 1,5 × 3 = 4,5).
MOVE_MARGIN = 6
GAS_RANDOMNESS = 0.6       # chance de um gás andar numa direção aleatória (agitação)
RIGID_SLIDE = 0.15         # chance de um sólido rígido escorregar pela diagonal (tombar)
MAX_TEMP = 6000.0

# As 8 vizinhanças, em ordem de ângulo (0°, 45°, 90°, ...).
DIRECTIONS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
EIGHTH = math.pi / 4
# Maior ângulo entre a gravidade e uma direção que a partícula pode tentar:
# a direção escolhida fica a até 45° da força; sólidos tentam até ±45° a mais
# (diagonais) e líquidos até ±90° (escorrer para o lado). Em oitavos de volta.
MAX_ANGLE_EIGHTHS = {SOLID: 2.0 + 1e-9, LIQUID: 3.0 + 1e-9}


# ---- tabelas para o laço de movimento --------------------------------------
# Listas Python indexadas por material (ou material * 3 + estado): bem mais
# rápidas que acessar arrays NumPy elemento a elemento dentro de um laço.
WALL = 255  # material fictício da borda da grade: nunca vazio, nunca mais leve
_DENS_TAB = [-1.0] * (256 * 3)
_SPEED_TAB = [0.0] * (256 * 3)
_POWDER = [False] * 256
_MELT_L = [0.0] * 256
_BOIL_L = [0.0] * 256
for _id, _m in MATERIALS.items():
    _POWDER[_id], _MELT_L[_id], _BOIL_L[_id] = _m.powder, float(_m.melt), float(_m.boil)
    for _s in (SOLID, LIQUID, GAS):
        _DENS_TAB[_id * 3 + _s] = float(DENSITY[_id, _s])
        _SPEED_TAB[_id * 3 + _s] = _m.phase(_s).speed
for _s in (SOLID, LIQUID, GAS):
    _DENS_TAB[WALL * 3 + _s] = math.inf

# Direções que uma partícula tenta, em ordem, dada a direção d da gravidade e
# o lado sorteado: rígidos só tentam d; quem escorrega tenta também as
# diagonais (d ± 1); fluidos tentam ainda os lados (d ± 2).
# Indexadas por [lado][d], com lado False (-1) ou True (+1).
_RIGID_CANDS = [(d,) for d in range(8)]
_SLIDE_CANDS = [[(d, (d + s) & 7, (d - s) & 7) for d in range(8)] for s in (-1, 1)]
_FLUID_CANDS = [[(d, (d + s) & 7, (d - s) & 7, (d + 2 * s) & 7, (d - 2 * s) & 7)
                 for d in range(8)] for s in (-1, 1)]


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


class GravityField:
    """Campo gravitacional e potencial via FFT, calculados só onde há partículas.

    A FFT roda sobre o retângulo que contém as partículas (mais uma margem),
    não sobre a grade inteira: o vácuo em volta não contribui com massa. Os
    núcleos da convolução dependem do tamanho do retângulo; para reaproveitá-los,
    o tamanho é arredondado para múltiplos de KERNEL_STEP e os núcleos ficam
    em cache.
    """

    KERNEL_STEP = 16

    def __init__(self, width: int, height: int, falloff: float = FALLOFF):
        self.width, self.height = width, height
        self.falloff = falloff
        self._kernels = {}

    def _kernel(self, bw: int, bh: int):
        key = (bw, bh)
        if key not in self._kernels:
            shape = (2 * bw, 2 * bh)  # preenchimento com zeros: sem "dar a volta"
            ox = np.fft.fftfreq(shape[0], 1 / shape[0])[:, None]  # deslocamentos em x
            oy = np.fft.fftfreq(shape[1], 1 / shape[1])[None, :]
            r = np.hypot(ox, oy)
            r[0, 0] = 1.0
            w = r ** -(self.falloff + 1)
            w[0, 0] = 0.0
            # Potencial φ(r) com F = -∇φ: log r para FALLOFF = 1, r^(1-a)/(1-a) nos demais.
            a = self.falloff
            phi = np.log(r) if a == 1 else r ** (1 - a) / (1 - a)
            phi[0, 0] = 0.0
            # Campo em p = soma_q m_q (q - p) w(q - p) = -(m * K)(p), com K(d) = d w(d).
            # x e y vão juntos num núcleo complexo (x + iy): uma FFT inversa em vez de duas.
            # Tudo em precisão simples: metade do tempo da FFT, e a precisão sobra
            # (o campo só define direções; o potencial só ordena e aquece quedas).
            kfield = np.fft.fft2(-(ox + 1j * oy) * w).astype(np.complex64)
            kphi = np.fft.rfft2(phi).astype(np.complex64)
            self._kernels[key] = (shape, kfield, kphi)
        return self._kernels[key]

    def compute(self, mass: np.ndarray, box=None):
        """Devolve (campo x, campo y, potencial) do tamanho de `mass`.

        Com `box` (um par de slices), só a massa dentro dele é considerada e os
        resultados fora dele ficam zerados.
        """
        if box is None:
            box = (slice(0, mass.shape[0]), slice(0, mass.shape[1]))
        sub = mass[box].astype(np.float32, copy=False)
        bw, bh = sub.shape
        step = self.KERNEL_STEP
        shape, kfield, kphi = self._kernel(-(-bw // step) * step, -(-bh // step) * step)
        m = np.fft.fft2(sub, s=shape)
        field = np.fft.ifft2(m * kfield)[:bw, :bh]
        # O espectro de um sinal real é simétrico: a metade dele basta para a rfft.
        pot = np.fft.irfft2(m[:, : shape[1] // 2 + 1] * kphi, s=shape)[:bw, :bh]
        fx = np.zeros(mass.shape, dtype=np.float32)
        fy = np.zeros(mass.shape, dtype=np.float32)
        p = np.zeros(mass.shape, dtype=np.float32)
        fx[box], fy[box], p[box] = field.real, field.imag, pot
        return fx, fy, p


def depth_map(filled: np.ndarray) -> np.ndarray:
    """Profundidade de cada célula: 0 na superfície, +1 a cada camada para dentro.

    Calculada por erosões sucessivas (remove a camada exposta ao vácuo, conta,
    repete). As bordas do mundo contam como parede, não como vácuo.
    """
    depth = np.zeros(filled.shape, dtype=np.int32)
    cur = filled.copy()
    padded = np.ones((filled.shape[0] + 2, filled.shape[1] + 2), dtype=bool)
    inner = padded[1:-1, 1:-1]
    while True:
        inner[...] = cur
        cur &= padded[:-2, 1:-1]
        cur &= padded[2:, 1:-1]
        cur &= padded[1:-1, :-2]
        cur &= padded[1:-1, 2:]
        if not cur.any():
            return depth
        depth += cur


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
        self._pot = None
        # Pontos de fusão/ebulição de cada célula, subidos pela pressão.
        self.depth = np.zeros((width, height), dtype=np.int32)
        self.melt = np.zeros((width, height))
        self.boil = np.zeros((width, height))
        self.cooling = np.zeros((width, height))  # J perdidos no último tick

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
                self.melt[x, y] = MELT[material]  # pressão recalculada no próximo tick
                self.boil[x, y] = BOIL[material]

    def erase(self, cx: int, cy: int, radius: int = 0):
        for x, y in self._brush(cx, cy, radius):
            self.cells[x, y] = EMPTY
            self.state[x, y] = SOLID
            self.energy[x, y] = 0.0
            self.temp[x, y] = 0.0

    def heat(self, cx: int, cy: int, kelvin: float, radius: int = 0):
        """Esquenta (ou esfria, se negativo) como se somasse `kelvin` graus.

        A energia somada é kelvin × capacidade térmica do estado atual; numa
        mudança de estado ela vai para o calor latente e a temperatura não sobe.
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
        return int(np.count_nonzero(self.cells))

    # ---- simulação ----------------------------------------------------
    def step(self):
        self._compute_fields()
        self.update_pressure()
        self.exchange_heat()
        self.update_states()
        self.move()

    def _box(self, margin: int = 1):
        """Retângulo (com `margin` células de folga) que contém todas as partículas.

        Fora dele só há vácuo, então gravidade, pressão, calor, estados e
        movimento só fazem conta dentro dele.
        """
        xs = np.flatnonzero(self.cells.any(axis=1))
        if len(xs) == 0:
            return None
        ys = np.flatnonzero(self.cells.any(axis=0))
        return (slice(max(xs[0] - margin, 0), min(xs[-1] + 1 + margin, self.width)),
                slice(max(ys[0] - margin, 0), min(ys[-1] + 1 + margin, self.height)))

    def _compute_fields(self):
        mass = DENSITY[self.cells, self.state]
        mass[self.cells == EMPTY] = 0.0
        # A margem cobre as células para onde alguém pode andar neste tick.
        self._fields = self.gravity.compute(mass, self._box(MOVE_MARGIN))

    def update_pressure(self):
        """Profundidade de cada célula e pontos de fusão/ebulição subidos pela pressão.

        Gases não fazem pressão: só sólidos e líquidos contam como camadas.
        """
        self.depth.fill(0)
        box = self._box()
        if box is None:
            return
        c = self.cells[box]
        depth = depth_map((c != EMPTY) & (self.state[box] != GAS))
        self.depth[box] = depth
        self.melt[box] = MELT[c] * (1.0 + PRESSURE_MELT[c] * depth)
        self.boil[box] = BOIL[c] * (1.0 + PRESSURE_BOIL[c] * depth)

    def _temperature(self, box=None):
        """Temperatura de toda a grade (0 no vácuo), calculada só dentro do retângulo."""
        t = np.zeros(self.cells.shape)
        box = box or self._box()
        if box is not None:
            c = self.cells[box]
            tb = temperature_from_energy(c, self.energy[box], self.melt[box], self.boil[box])
            tb[c == EMPTY] = 0.0
            t[box] = np.minimum(tb, MAX_TEMP)
        return t

    def exchange_heat(self):
        """Difusão entre vizinhos, irradiação para o espaço e calor radioativo."""
        box = self._box()
        self.cooling.fill(0.0)
        if box is None:
            return
        self.temp = self._temperature(box)  # o movimento pode ter mudado a energia
        cells, state, t = self.cells[box], self.state[box], self.temp[box]
        occ = cells != EMPTY
        cap = HEAT_CAPACITY[cells, state]
        # "Condutância" de cada célula: fração da diferença trocada × capacidade térmica.
        g = np.where(occ, DIFFUSIVITY[cells, state] * cap, 0.0)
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

        delta += RADIOGENIC_SCALE * RADIOGENIC[cells]

        delta[~occ] = 0.0
        self.cooling[box] = -delta
        energy = self.energy[box]  # visão: as mudanças vão direto para self.energy
        energy += delta
        np.maximum(energy, 0.0, out=energy)
        energy[~occ] = 0.0
        self.temp = self._temperature(box)

    def update_states(self):
        """Atualiza o estado pela energia (com calor latente).

        Um líquido que solidifica pode virar outro material: areia derretida
        vira vidro, e lava vira basalto se esfriar devagar ou obsidiana se
        esfriar rápido (perdendo mais de QUENCH_RATE J no tick, como ao tocar
        água, o vácuo ou a ferramenta de esfriar).
        """
        box = self._box()
        if box is None:
            return
        cells, state = self.cells[box], self.state[box]  # visões: alteram a grade
        occ = cells != EMPTY
        new_state = state_from_energy(cells, self.energy[box], state,
                                      self.melt[box], self.boil[box])
        freezing = occ & (state == LIQUID) & (new_state == SOLID)
        if freezing.any():
            quenched = self.cooling[box][freezing] > QUENCH_RATE
            cells[freezing] = np.where(quenched, QUENCH_INTO[cells[freezing]],
                                       FREEZES_INTO[cells[freezing]])
        state[...] = np.where(occ, new_state, SOLID)

    def _refresh_thermal(self):
        self.update_pressure()
        self.update_states()
        self.temp = self._temperature()

    def move(self):
        """Move as partículas, das mais fundas no poço gravitacional para as de cima.

        O laço é a única parte da simulação feita partícula por partícula, em
        Python puro. Para ele ser rápido:

        - a grade ganha uma borda de "parede" (WALL) e é achatada: cada célula
          é um índice inteiro, os vizinhos são somas de deslocamentos fixos e
          não é preciso checar se saiu da grade;
        - material e estado ficam em ``bytearray`` (acesso rápido e conversão
          de volta para NumPy sem cópia);
        - energia, temperatura e pontos de fusão/ebulição não são trocados a
          cada passo: o laço só registra de onde veio cada célula (``src``) e
          no fim os arrays são reordenados de uma vez com NumPy;
        - direção da gravidade, velocidades e densidades vêm de tabelas
          calculadas antes do laço.
        """
        if np.count_nonzero(self.cells) < 2:
            self.field = None
            return
        if self._fields is None:
            self._compute_fields()
        self._pot = self._fields[2]
        self.field = self._fields[:2]
        # Tudo é feito dentro do retângulo das partículas, com folga para quem
        # anda (MOVE_MARGIN): a borda de parede do recorte nunca é alcançada
        # num tick, a não ser onde coincide com a borda real do mundo.
        box = self._box(MOVE_MARGIN)
        fx, fy, pot = (f[box] for f in self._fields)
        cells, state_grid = self.cells[box], self.state[box]
        w, h = cells.shape
        hp = h + 2
        size = (w + 2) * hp

        cb = bytearray(np.pad(cells, 1, constant_values=WALL).tobytes())
        sb = bytearray(np.pad(state_grid, 1).tobytes())

        # Direção da gravidade em cada célula, em oitavos de volta: entre as
        # duas vizinhanças mais próximas do ângulo real, a partícula sorteia
        # com peso pela proximidade. Assim, na média, ela segue a direção exata
        # e os aglomerados ficam redondos em vez de octogonais. lo = -1 marca
        # campo nulo.
        # array.array montado dos bytes do NumPy: sem criar um objeto Python
        # por célula, como faria .tolist().
        angle = np.arctan2(fy, fx) / EIGHTH
        lo = np.floor(angle)
        frac_l = array("d", np.pad(angle - lo, 1).astype(np.float64).tobytes())
        lo = lo.astype(np.int8) % 8
        lo[(fx == 0) & (fy == 0)] = -1
        lo_l = array("b", np.pad(lo, 1, constant_values=-1).tobytes())
        pot_l = array("d", np.pad(pot, 1).astype(np.float64).tobytes())
        temp_l = array("d", np.pad(self.temp[box], 1).astype(np.float64).tobytes())

        # Ordem: quem está no fundo do poço gravitacional se move primeiro,
        # abrindo espaço para quem vem de cima (como o Falling Sand processa
        # de baixo para cima).
        xs, ys = np.nonzero(cells)
        order = np.argsort(pot[xs, ys])
        xs, ys = xs[order], ys[order]
        flat = (xs + 1) * hp + (ys + 1)
        order_l = flat.tolist()
        if SKIP_STUCK:
            mobile_l = self._mobile(cells, state_grid, flat, angle[xs, ys],
                                    state_grid[xs, ys]).tolist()
        else:
            mobile_l = [True] * len(order_l)

        # src: de qual célula veio o conteúdo de cada célula.
        src = array("q", np.arange(size, dtype=np.int64).tobytes())
        gains = array("d", bytes(8 * size))  # calor de queda, por célula de origem
        moved = bytearray(size)
        woken = bytearray(size)              # vizinhos de quem saiu do lugar neste tick
        ones3 = b"\x01\x01\x01"

        offs = [dx * hp + dy for dx, dy in DIRECTIONS]
        fluid_c, slide_c, rigid_c = _FLUID_CANDS, _SLIDE_CANDS, _RIGID_CANDS
        dens_tab, speed_tab = _DENS_TAB, _SPEED_TAB
        powder_l, melt_l, boil_l = _POWDER, _MELT_L, _BOIL_L
        rand, randrange = self.rng.random, self.rng.randrange
        fall_heat, gas_rand, rigid_slide = FALL_HEAT, GAS_RANDOMNESS, RIGID_SLIDE
        skip = SKIP_STUCK
        any_move = False

        for i, can_move in zip(order_l, mobile_l):
            if not can_move and not woken[i]:
                continue
            if moved[i]:
                continue
            m = cb[i]
            if m == EMPTY:
                continue
            st = sb[i]
            key = m * 3 + st
            # Velocidade (células por tick): sólidos andam na velocidade base;
            # líquidos ficam mais fluidos ao esquentar (de 1x na fusão a 2x na
            # ebulição) e gases mais agitados (+1x a cada 500 K, até 3x).
            speed = speed_tab[key]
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
            start = i
            for _ in range(steps):
                if st == GAS and rand() < gas_rand:
                    d = randrange(8)
                else:
                    d = lo_l[i]
                    if d < 0:
                        break
                    if rand() < frac_l[i]:
                        d = (d + 1) & 7
                side = rand() < 0.5
                if st != SOLID:
                    cands = fluid_c[side][d]
                elif powder_l[m] or rand() < rigid_slide:
                    cands = slide_c[side][d]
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
                    # Afunda no que é menos denso (só na direção da força, não de lado).
                    if k < 3 and not moved[j]:
                        ts = sb[j]
                        od = dens_tab[t * 3 + ts]
                        if od < my_d:
                            cb[j], sb[j], cb[i], sb[i] = m, st, t, ts
                            src[i], src[j] = src[j], src[i]
                            gains[src[j]] += fall_heat * my_d * (pot_l[i] - pot_l[j])
                            gains[src[i]] += fall_heat * od * (pot_l[j] - pot_l[i])  # quem subiu esfria
                            moved[i] = 1  # a partícula deslocada já "andou" neste tick
                            nxt = j
                            break
                    k += 1
                if nxt < 0:
                    break
                any_move = True
                if skip:
                    # Só a vizinhança de onde a partícula saiu pode ganhar opções
                    # (uma célula vazia, ou alguém mais leve que trocou de lugar);
                    # ocupar a célula de destino só tira opções dos vizinhos dela.
                    woken[i - hp - 1:i - hp + 2] = ones3
                    woken[i - 1:i + 2] = ones3
                    woken[i + hp - 1:i + hp + 2] = ones3
                i = nxt
            # Só marca quem realmente andou: uma partícula parada ainda pode
            # ser deslocada por outra mais densa neste mesmo tick.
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
            for arr in (self.temp, self.melt, self.boil):
                arr[box] = np.pad(arr[box], 1).ravel()[perm].reshape(w + 2, hp)[inner]
        self._fields = None

    def mobile_mask(self, fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
        """Grade com True nas partículas que têm alguma chance de se mover."""
        xs, ys = np.nonzero(self.cells)
        angle = np.arctan2(fy, fx) / EIGHTH
        flat = (xs + 1) * (self.height + 2) + (ys + 1)
        mask = np.zeros(self.cells.shape, dtype=bool)
        mask[xs, ys] = self._mobile(self.cells, self.state, flat, angle[xs, ys],
                                    self.state[xs, ys])
        return mask

    @staticmethod
    def _mobile(cells: np.ndarray, state_grid: np.ndarray, flat: np.ndarray,
                angle: np.ndarray, state: np.ndarray) -> np.ndarray:
        """Quais das partículas dadas têm alguma chance de se mover neste tick.

        Uma partícula só anda para um vizinho vazio ou troca com um vizinho
        menos denso, e só tenta direções a até MAX_ANGLE_EIGHTHS da gravidade.
        Se nenhum dos 8 vizinhos serve, ela está presa: no interior de um
        planeta, isso vale para quase todas, e o laço de movimento (a parte
        cara, em Python) pula essas partículas. Gases se agitam em qualquer
        direção e nunca são pulados.

        `cells` e `state_grid` são a grade (ou um recorte dela), `flat` os
        índices das partículas nessa grade com uma borda de 1 célula, `angle` a
        direção da gravidade em oitavos de volta e `state` o estado de cada uma.
        """
        hp = cells.shape[1] + 2
        occ = cells != EMPTY
        dens = np.where(occ, DENSITY[cells, state_grid], -1.0)  # vazio: mais leve que tudo
        dens_p = np.pad(dens, 1, constant_values=np.inf).ravel()     # bordas do mundo são parede
        mine = dens_p[flat]
        limit = np.where(state == SOLID, MAX_ANGLE_EIGHTHS[SOLID], MAX_ANGLE_EIGHTHS[LIQUID])
        mobile = state == GAS
        for k, (dx, dy) in enumerate(DIRECTIONS):
            # Distância angular entre a direção k e a gravidade, em oitavos (0 a 4).
            dist = np.abs((k - angle + 4.0) % 8.0 - 4.0)
            mobile |= (dens_p[flat + dx * hp + dy] < mine) & (dist <= limit)
        return mobile
