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
    BOIL, BRINE, BURN_PRODUCTS, CO2, COAL, DENSITY, DIAMOND, DIFFUSIVITY, DIRT, EMISSIVITY,
    EMPTY, FREEZES_INTO, GAS, GRAPHITE, HEAT_CAPACITY, IGNITION, LIQUID, MATERIALS, MELT, OIL,
    OXYGEN, PLANT, PRESSURE_BOIL, PRESSURE_MELT, QUENCH_INTO, RADIOGENIC, RIGID, ROOM_TEMP, SALT,
    SAND, SEED, SOLID, SPEED, WATER, energies_for, energy_for, natural_states, state_for,
    state_from_energy, temperature_from_energy,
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
# Distância (células) até uma partícula móvel para que uma partícula presa entre
# no laço de movimento: só elas podem ser acordadas neste tick. Um bloco caindo
# de até ~WAKE_RADIUS camadas de espessura cai inteiro de uma vez.
WAKE_RADIUS = 4
# Folga em volta da matéria densa onde calor e estados são calculados: cobre a
# atmosfera próxima. O gás mais longe que isso é rarefeito e mantém a
# temperatura que tinha.
HEAT_MARGIN = 12
PRESSURE_EVERY = 4         # a cada quantos ticks a profundidade (pressão) é recalculada
GRAVITY_EVERY = 3          # a cada quantos ticks o campo gravitacional é recalculado
# Agitação térmica dos gases contra a gravidade: a cada passo, um gás anda numa
# direção aleatória com chance A·T / (A·T + |g|), e senão desce. Onde a
# gravidade é fraca (planetas pequenos) ele se espalha e escapa pela borda do
# mundo; num planeta grande, a atmosfera fica presa. Como a fuga de Jeans.
GAS_AGITATION = 40.0
GAS_STEP_FRACTION = 0.35   # fração das partículas de gás que se movem a cada tick
# Turbulência: na agitação, um gás troca de lugar com outro gás com esta chance,
# e gases só se separam por densidade se a diferença passar de GAS_STRATIFY.
# Assim nitrogênio e oxigênio (14% de diferença) ficam misturados, como no ar
# real, enquanto o gás carbônico (~50% mais denso) tende a se acumular embaixo.
GAS_MIX = 0.5
GAS_STRATIFY = 0.2
RIGID_SLIDE = 0.15         # chance de um sólido rígido escorregar pela diagonal (tombar)
MAX_TEMP = 6000.0

# ---- química e biologia (World.react) -----------------------------------------
# Chances por tick: as transformações levam alguns segundos, não um instante.
DISSOLVE_CHANCE = 0.05     # sal encostado em água doce: os dois viram água salgada
GERMINATE_CHANCE = 0.02    # semente pousada na terra, com céu livre acima
GERMINATE_TEMP = (275.0, 320.0)
LAND_PLANT_SIZE = (6, 14)  # células que uma planta na terra pode crescer
SAND_PLANT_SIZE = (2, 4)   # ... e uma planta na areia (pequena)
LOOSE_PLANT_SPEED = 1.0    # velocidade de uma planta que perdeu o apoio e está caindo
GROW_CHANCE = 0.03
GROW_TEMP = (260.0, 330.0)
BRANCH_CHANCE = 0.15       # chance de a ponta continuar crescendo e abrir um galho
CHAR_TEMP = 600.0          # acima disso, planta e semente viram carvão (pirólise)
BURIAL_DEPTH = 3           # camadas acima de uma planta para ela contar como enterrada
FOSSIL_CHANCE = 0.003
OIL_WINDOW = (320.0, 450.0)  # planta enterrada nessa faixa vira petróleo; acima, carvão
GRAPHITE_TEMP = 1000.0     # carvão enterrado acima disso vira grafite
DIAMOND_DEPTH = 15         # carvão ou grafite tão fundo e quente vira diamante...
DIAMOND_TEMP = 1200.0
DIAMOND_BREAKDOWN_TEMP = 1900.0  # ... e diamante raso e quente demais volta a ser grafite

# ---- combustão (World._burn) ----------------------------------------------------
BURN_CHANCE = 0.6          # chance por tick de um combustível quente, encostado em ar, queimar
FLAME_TEMP = 1700.0        # temperatura dos gases da queima (uma chama)
BURN_HEAT = 600.0          # J que cada queima passa a cada vizinho (8): é assim que o fogo se espalha
OXYGEN_REACH = 3           # oxigênio a até essa distância (células) alimenta o fogo
OXYGEN_USE = 0.3           # chance de cada queima gastar a partícula de oxigênio (cada uma alimenta ~3)

# ---- fotossíntese (World._photosynthesis) ---------------------------------------
PHOTOSYNTHESIS_CHANCE = 0.05  # por tick, gás carbônico encostado numa planta vira oxigênio
MAX_PLANT_GROWTH = 14      # o carbono vira planta: a planta ganha crescimento até esse limite
_IGNITION = np.full(256, np.inf)
for _m, _t in IGNITION.items():
    _IGNITION[_m] = _t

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
    _RIGID_TAB[WALL * 3 + _s] = True  # a borda do mundo apoia camadas de rocha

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


def _smooth(n: int) -> int:
    """Menor número >= n cujos únicos fatores primos são 2, 3 e 5."""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


class GravityField:
    """Campo gravitacional e potencial via FFT, calculados só onde há partículas.

    A FFT roda sobre o retângulo que contém as partículas (mais uma margem),
    não sobre a grade inteira: o vácuo em volta não contribui com massa. Os
    núcleos da convolução dependem do tamanho da FFT; para reaproveitá-los, o
    tamanho é arredondado para o próximo número só com fatores 2, 3 e 5 (que a
    FFT calcula rápido) e os últimos núcleos usados ficam em cache.
    """

    MAX_KERNELS = 12

    def __init__(self, width: int, height: int, falloff: float = FALLOFF):
        self.width, self.height = width, height
        self.falloff = falloff
        self._kernels = {}

    def _kernel(self, shape: tuple[int, int]):
        if shape in self._kernels:
            self._kernels[shape] = self._kernels.pop(shape)  # mais recente por último
        else:
            if len(self._kernels) >= self.MAX_KERNELS:
                self._kernels.pop(next(iter(self._kernels)))  # descarta o mais antigo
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
            self._kernels[shape] = (kfield, kphi)
        return self._kernels[shape]

    def compute(self, mass: np.ndarray, box=None, far_field: bool = False):
        """Devolve (campo x, campo y, potencial) do tamanho de `mass`.

        Com `box` (um par de slices), só a massa dentro dele é considerada. Fora
        dele os resultados ficam zerados, ou, com `far_field`, vêm da
        aproximação de monopolo: toda a massa do recorte concentrada no seu
        centro de massa. É assim que um planeta atrai algo distante, e serve
        para o gás rarefeito longe da superfície.
        """
        if box is None:
            box = (slice(0, mass.shape[0]), slice(0, mass.shape[1]))
        sub = mass[box].astype(np.float32, copy=False)
        bw, bh = sub.shape
        # Preenchimento com zeros até pelo menos o dobro: a convolução não "dá a volta".
        shape = (_smooth(2 * bw), _smooth(2 * bh))
        kfield, kphi = self._kernel(shape)
        m = np.fft.fft2(sub, s=shape)
        field = np.fft.ifft2(m * kfield)[:bw, :bh]
        # O espectro de um sinal real é simétrico: a metade dele basta para a rfft.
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
            if a == 1:  # o caso padrão, sem raiz nem potência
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
    """Expande a máscara `radius` células em todas as direções (vizinhança de 8)."""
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
    """Profundidade de cada célula: 0 na superfície, +1 a cada camada para dentro.

    Calculada por erosões sucessivas (remove a camada exposta ao vácuo, conta,
    repete). As erosões alternam a vizinhança de 4 (lados) e a de 8 (com as
    diagonais): só com uma delas as camadas sairiam em losangos ou quadrados;
    alternando, saem octógonos, bem mais perto de círculos. As bordas do mundo
    contam como parede, não como vácuo.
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
        self.np_rng = np.random.default_rng(seed)
        self.ticks = 0
        self.gravity = GravityField(width, height, falloff)
        self.field = None
        self._fields = None
        self._pot = None
        # Pontos de fusão/ebulição de cada célula, subidos pela pressão.
        self.depth = np.zeros((width, height), dtype=np.int32)
        self.melt = np.zeros((width, height))
        self.boil = np.zeros((width, height))
        self.cooling = np.zeros((width, height))  # J perdidos no último tick
        self.life = np.zeros((width, height), dtype=np.uint8)  # quanto uma planta ainda cresce
        # Plantas que perderam a ligação com o chão e estão caindo (ver update_support).
        self.loose = np.zeros((width, height), dtype=bool)
        # Onde cada partícula estava (índice x * altura + y) quando o campo
        # gravitacional foi calculado: o campo inclui a atração dela naquele
        # lugar, que o movimento desconta depois que ela sai de lá.
        self.field_origin = np.arange(width * height, dtype=np.int64).reshape(width, height)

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
                self.life[x, y] = 0

    def erase(self, cx: int, cy: int, radius: int = 0):
        for x, y in self._brush(cx, cy, radius):
            self.cells[x, y] = EMPTY
            self.state[x, y] = SOLID
            self.energy[x, y] = 0.0
            self.temp[x, y] = 0.0
            self.life[x, y] = 0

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
        self.ticks += 1
        # O campo gravitacional muda devagar: recalculá-lo a cada GRAVITY_EVERY
        # ticks não muda nada visível e economiza a FFT.
        if self._fields is None or (self.ticks - 1) % GRAVITY_EVERY == 0:
            self._compute_fields()
        # A profundidade muda devagar; entre um cálculo e outro, os pontos de
        # fusão e ebulição acompanham as partículas que se movem.
        if (self.ticks - 1) % PRESSURE_EVERY == 0:
            self.update_pressure()
        self.exchange_heat()
        self.update_states()
        self.react()
        self.move()

    def _box(self, margin: int = 1, dense: bool = False):
        """Retângulo (com `margin` células de folga) que contém as partículas.

        Com `dense`, só sólidos e líquidos contam: o gás rarefeito que se
        espalha para longe dos planetas não aumenta o recorte. Fora do
        retângulo só há vácuo (ou esse gás), então gravidade, pressão, calor,
        estados e movimento fazem conta só dentro dele.
        """
        occ = (self.cells != EMPTY) & (self.state != GAS) if dense else self.cells
        xs = np.flatnonzero(occ.any(axis=1))
        if len(xs) == 0:
            return None
        ys = np.flatnonzero(occ.any(axis=0))
        return (slice(max(xs[0] - margin, 0), min(xs[-1] + 1 + margin, self.width)),
                slice(max(ys[0] - margin, 0), min(ys[-1] + 1 + margin, self.height)))

    def _dense_box(self):
        """Recorte para pressão, calor, estados e química: a matéria densa e a
        atmosfera próxima (HEAT_MARGIN)."""
        return self._box(HEAT_MARGIN, dense=True) or self._box()

    def _compute_fields(self):
        mass = DENSITY[self.cells, self.state]
        mass[self.cells == EMPTY] = 0.0
        # FFT exata em volta da matéria densa (a margem cobre quem anda neste
        # tick); o gás distante usa a aproximação de monopolo.
        box = self._box(MOVE_MARGIN, dense=True) or self._box(MOVE_MARGIN)
        self._fields = self.gravity.compute(mass, box, far_field=True)
        self.field_origin = np.arange(self.width * self.height,
                                      dtype=np.int64).reshape(self.width, self.height)

    def update_pressure(self):
        """Profundidade de cada célula e pontos de fusão/ebulição subidos pela pressão.

        Gases não fazem pressão: só sólidos e líquidos contam como camadas.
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
        """Marca as plantas que perderam a ligação com o chão.

        Uma planta está presa se encosta (8 vizinhos) num sólido que não é
        planta, ou numa planta presa: a árvore se sustenta pelo pé do tronco e
        o galho pela árvore. As outras ficam soltas e caem como sólidos.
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
        """Temperatura de toda a grade (0 no vácuo), calculada só dentro do retângulo."""
        t = self.temp.copy()  # fora do recorte (gás distante), a temperatura não muda
        box = box or self._dense_box()
        if box is not None:
            c = self.cells[box]
            tb = temperature_from_energy(c, self.energy[box], self.melt[box], self.boil[box])
            tb[c == EMPTY] = 0.0
            t[box] = np.minimum(tb, MAX_TEMP)
        return t

    def exchange_heat(self):
        """Difusão entre vizinhos, irradiação para o espaço e calor radioativo."""
        box = self._dense_box()
        self.cooling.fill(0.0)
        if box is None:
            return
        # self.temp vem do fim do tick anterior (o movimento só a reordenou):
        # o calor de queda entra na conta no fim deste tick.
        cells, state, t = self.cells[box], self.state[box], self.temp[box]
        key = cells.astype(np.intp) * 3 + state  # um índice só para as tabelas [material, estado]
        occ = cells != EMPTY
        gas = occ & (state == GAS)
        # Por onde o calor irradia: vácuo, ou um gás para quem não é gás (a
        # atmosfera é transparente para a superfície; o próprio gás só irradia
        # para o vácuo).
        empty = ~occ
        cap = _HEAT_CAPACITY_FLAT[key]
        # "Condutância" de cada célula: fração da diferença trocada × capacidade térmica.
        g = _DIFFUSIVITY_FLAT[key] * cap  # o vácuo tem difusividade 0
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
            exposed[a] += occ[a] & (empty[b] | (gas[b] & ~gas[a]))
            exposed[b] += occ[b] & (empty[a] | (gas[a] & ~gas[b]))
        # As bordas do mundo contam como paredes, não como vácuo.

        # Irradiação: Stefan-Boltzmann, limitada a 20% da diferença por tick
        # para não "passar do ponto" numa célula muito quente.
        ts = self.space_temp
        t2 = t * t
        rad = RADIATION * _EMISSIVITY_FLAT[key] * exposed * (t2 * t2 - ts ** 4)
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
        box = self._dense_box()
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

    # ---- química e biologia --------------------------------------------
    def react(self):
        """Transformações que não são só mudanças de estado.

        Gás escapando pela borda do mundo, sal dissolvendo, água salgada
        fervendo, sementes germinando, plantas crescendo e matéria orgânica
        virando petróleo, carvão, grafite e diamante.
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
        """Troca o material das células dadas, mantendo a temperatura.

        Sem `state`, cada célula fica no estado natural do material novo
        naquela temperatura. A energia é recalculada para o material novo.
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
        """Gás que chega à borda do mundo escapa para o espaço."""
        edge = np.zeros(self.cells.shape, dtype=bool)
        edge[[0, -1], :] = True
        edge[:, [0, -1]] = True
        xs, ys = np.nonzero(edge & (self.cells != EMPTY) & (self.state == GAS))
        self._clear(xs, ys)

    def _dissolve_salt(self, box):
        """Sal encostado em água doce: os dois viram água salgada."""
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
            pairs = (inside & (self.cells[nx, ny] == WATER) & (self.state[nx, ny] == LIQUID)
                     & (self.cells[xs, ys] == SALT)
                     & (self.np_rng.random(len(xs)) < DISSOLVE_CHANCE))
            # Cada água dissolve um grão só por vez.
            _, first = np.unique(nx[pairs] * self.height + ny[pairs], return_index=True)
            ax, ay = xs[pairs][first], ys[pairs][first]
            self._convert(ax, ay, BRINE)
            self._convert(nx[pairs][first], ny[pairs][first], BRINE)

    def _separate_brine(self, box):
        """Água salgada que ferveu se separa em vapor e cristais de sal."""
        boiled = (self.cells[box] == BRINE) & (self.state[box] == GAS)
        xs, ys = np.nonzero(boiled)
        if len(xs) == 0:
            return
        xs, ys = xs + box[0].start, ys + box[1].start
        to_salt = self.np_rng.random(len(xs)) < 0.5
        self._convert(xs[to_salt], ys[to_salt], SALT)
        self._convert(xs[~to_salt], ys[~to_salt], WATER, GAS)

    def _burn(self, box):
        """Combustão: combustível acima da temperatura de ignição e encostado em ar.

        A célula vira gás quente (gás carbônico ou vapor d'água, na temperatura
        de uma chama), gasta uma célula de ar vizinha (o oxigênio) e aquece os
        vizinhos, que podem pegar fogo também. Sem ar não há fogo: num espaço
        fechado, ele se apaga quando o ar acaba.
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
            if self.rng.random() < OXYGEN_USE:                    # o oxigênio é gasto
                ax, ay = air[self.rng.randrange(len(air))]
                self._clear(np.array([ax]), np.array([ay]))
            for n in neighbours:
                if self.cells[n] != EMPTY:
                    self.energy[n] += BURN_HEAT
            self.temp[x, y] = FLAME_TEMP
            product = self.rng.choice(BURN_PRODUCTS[fuel])
            self._convert(np.array([x]), np.array([y]), product, GAS)

    def _photosynthesis(self, box):
        """Gás carbônico encostado numa planta viva vira oxigênio.

        O carbono não sai separado: como na fotossíntese real, ele vira o corpo
        da planta, que ganha crescimento. Fecha o ciclo do fogo: a queima gasta
        planta e oxigênio e produz gás carbônico; as plantas devolvem o oxigênio.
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
            alive = ((self.cells[px, py] == PLANT) & (self.cells[xs, ys] == CO2)
                     & (temp >= GROW_TEMP[0]) & (temp <= GROW_TEMP[1])
                     & (self.np_rng.random(len(xs)) < PHOTOSYNTHESIS_CHANCE))
            if not alive.any():
                continue
            self._convert(xs[alive], ys[alive], OXYGEN, GAS)
            growth = self.life[px[alive], py[alive]].astype(np.int32) + 1
            self.life[px[alive], py[alive]] = np.minimum(growth, MAX_PLANT_GROWTH)

    def _air_near(self, x, y):
        """Células de oxigênio (gás) a até OXYGEN_REACH células de (x, y).

        A atmosfera é feita de partículas espalhadas, com vácuo entre elas: cada
        partícula representa a região de gás em volta dela.
        """
        r = OXYGEN_REACH
        x0, x1 = max(x - r, 0), min(x + r + 1, self.width)
        y0, y1 = max(y - r, 0), min(y + r + 1, self.height)
        ax, ay = np.nonzero((self.cells[x0:x1, y0:y1] == OXYGEN)
                            & (self.state[x0:x1, y0:y1] == GAS))
        return list(zip((ax + x0).tolist(), (ay + y0).tolist()))

    def _touches_air(self, xs, ys):
        """Quais das células dadas têm oxigênio (gás) a até OXYGEN_REACH células."""
        air = _dilate((self.cells == OXYGEN) & (self.state == GAS), OXYGEN_REACH)
        return air[xs, ys]

    def _gravity_dir(self, x, y):
        """Índice (0 a 7) da vizinhança mais próxima da direção da gravidade."""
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
        """Célula livre para uma planta: vazia ou com gás."""
        if nx_ny is None:
            return False
        return self.cells[nx_ny] == EMPTY or self.state[nx_ny] == GAS

    def _grow_plants(self, box):
        """Sementes germinam e plantas crescem para cima (contra a gravidade)."""
        if self._fields is None:
            self._compute_fields()
        x0, y0 = box[0].start, box[1].start

        # Germinação: semente pousada na terra, com céu livre acima (vácuo ou
        # gás) e temperatura amena. Debaixo d'água ela fica dormente.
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

        # Crescimento: a ponta da planta (life > 0) cresce para cima, às vezes
        # torta, e às vezes abre um galho.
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
                self._clear(np.array([tx]), np.array([ty]))  # a planta ocupa o lugar do gás
            self.temp[tx, ty] = self.temp[x, y]
            self._convert(np.array([tx]), np.array([ty]), PLANT, SOLID)
            self.life[tx, ty] = self.life[x, y] - 1
            if self.rng.random() >= BRANCH_CHANCE:
                self.life[x, y] = 0

    def _lucky(self, box, mask, chance):
        """Posições (no recorte) de `mask` sorteadas com a chance dada."""
        xs, ys = np.nonzero(mask)
        keep = self.np_rng.random(len(xs)) < chance
        return zip(xs[keep].tolist(), ys[keep].tolist())

    def _fossilize(self, box):
        """Matéria orgânica e carbono mudando com calor e pressão."""
        cells = self.cells[box]
        relevant = (cells == PLANT) | (cells == SEED) | (cells == COAL) | (cells == GRAPHITE) \
            | (cells == DIAMOND)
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
            # Planta ou semente muito quente, coberta e sem ar vira carvão
            # (pirólise). Na superfície ela continua planta e pega fogo quando
            # houver ar (ver _burn).
            (organic & (temp >= CHAR_TEMP) & (depth >= 1) & ~self._touches_air(xs, ys), COAL),
            # Planta enterrada: morna vira petróleo; mais quente, carvão.
            (buried & (temp >= OIL_WINDOW[0]) & (temp < OIL_WINDOW[1]), OIL),
            (buried & (temp >= OIL_WINDOW[1]), COAL),
            # Carvão enterrado e muito quente vira grafite.
            ((mat == COAL) & (depth >= BURIAL_DEPTH) & (temp >= GRAPHITE_TEMP) & chance,
             GRAPHITE),
            # Carvão ou grafite muito fundo e quente vira diamante.
            (carbon & (depth >= DIAMOND_DEPTH) & (temp >= DIAMOND_TEMP) & chance, DIAMOND),
            # Diamante raso e quente demais volta a ser grafite.
            ((mat == DIAMOND) & (depth < DIAMOND_DEPTH) & (temp >= DIAMOND_BREAKDOWN_TEMP)
             & chance, GRAPHITE),
        ]
        for mask, material in rules:
            self._convert(xs[mask], ys[mask], material)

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
        loose_l = bytearray(np.pad(self.loose[box], 1).tobytes())
        gmag_l = array("d", np.pad(np.hypot(fx, fy), 1).astype(np.float64).tobytes())
        fx_l = array("d", np.pad(fx, 1).astype(np.float64).tobytes())
        fy_l = array("d", np.pad(fy, 1).astype(np.float64).tobytes())
        # Índice na grade inteira de cada célula do recorte com borda, e onde
        # estava cada partícula quando o campo foi calculado.
        gx0, gy0 = box[0].start - 1, box[1].start - 1
        full = (np.arange(gx0, gx0 + w + 2)[:, None] * self.height
                + np.arange(gy0, gy0 + h + 2)[None, :])
        full_l = array("q", full.astype(np.int64).tobytes())
        origin_l = array("q", np.pad(self.field_origin[box], 1).tobytes())
        H = self.height
        self_exp = (FALLOFF + 1) / 2

        # Ordem: quem está no fundo do poço gravitacional se move primeiro,
        # abrindo espaço para quem vem de cima (como o Falling Sand processa
        # de baixo para cima).
        xs, ys = np.nonzero(cells)
        st_p = state_grid[xs, ys]
        if SKIP_STUCK:
            mobile = self._mobile(cells, state_grid, self.loose[box], (xs + 1) * hp + (ys + 1),
                                  angle[xs, ys], st_p)
            # Só uma fração do gás se move a cada tick (o gás é a maior parte do
            # trabalho numa atmosfera, e a forma dela não depende da velocidade).
            gas = st_p == GAS
            mobile[gas] &= self.np_rng.random(int(gas.sum())) < GAS_STEP_FRACTION
            # Entram no laço as partículas móveis e as que estão perto delas
            # (WAKE_RADIUS): só essas podem ser acordadas neste tick por alguém
            # que saiu do lugar. As demais ficam de fora sem nem ser visitadas.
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

        # src: de qual célula veio o conteúdo de cada célula.
        src = array("q", np.arange(size, dtype=np.int64).tobytes())
        gains = array("d", bytes(8 * size))  # calor de queda, por célula de origem
        moved = bytearray(size)
        woken = bytearray(size)              # vizinhos de quem saiu do lugar neste tick
        ones3 = b"\x01\x01\x01"

        offs = [dx * hp + dy for dx, dy in DIRECTIONS]
        fluid_c, slide_c, rigid_c = _FLUID_CANDS, _SLIDE_CANDS, _RIGID_CANDS
        dens_tab, speed_tab, rigid_tab = _DENS_TAB, _SPEED_TAB, _RIGID_TAB
        powder_l, melt_l, boil_l = _POWDER, _MELT_L, _BOIL_L
        rand = self.rng.random
        atan2, floor, eighth = math.atan2, math.floor, EIGHTH
        east, west, south, north = offs[0], offs[4], offs[2], offs[6]

        def supported(i, d):
            """Sólido rígido apoiado dos lados por outros sólidos rígidos (ou
            pela borda do mundo), em relação à gravidade d: com gravidade
            vertical, os lados são leste e oeste; horizontal, norte e sul;
            diagonal, vale qualquer um dos pares."""
            if d & 2 == 0 or d & 1:  # d = 0, 4 (horizontal) ou diagonal
                if (rigid_tab[cb[i + north] * 3 + sb[i + north]]
                        and rigid_tab[cb[i + south] * 3 + sb[i + south]]):
                    return True
            if d & 2 or d & 1:       # d = 2, 6 (vertical) ou diagonal
                if (rigid_tab[cb[i + east] * 3 + sb[i + east]]
                        and rigid_tab[cb[i + west] * 3 + sb[i + west]]):
                    return True
            return False
        fall_heat, agitation, rigid_slide = FALL_HEAT, GAS_AGITATION, RIGID_SLIDE
        gas_mix, gas_stratify = GAS_MIX, 1.0 - GAS_STRATIFY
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
            if m == PLANT and loose_l[src[i]]:
                speed = LOOSE_PLANT_SPEED  # perdeu o apoio: cai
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
                    # Agitação térmica: um passo numa direção aleatória.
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
                        # A partícula saiu de onde estava quando o campo foi
                        # calculado: desconta a atração dela mesma naquele lugar.
                        ox, oy = divmod(origin, H)
                        cx, cy = divmod(here, H)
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
                    # Afunda no que é menos denso (só na direção da força, não de
                    # lado). Sólidos rígidos só são atravessados por líquidos:
                    # terra não passa por uma planta enterrada, mas a água faz
                    # o gelo boiar. Um sólido rígido apoiado dos dois lados por
                    # outros sólidos rígidos (uma camada de rocha) se sustenta
                    # como um arco: não afunda no que está embaixo. E um sólido
                    # rígido assentado sobre rocha não tomba de lado para dentro
                    # de um líquido ou pó (a parede de um bolsão fica de pé).
                    if k < 3 and not moved[j]:
                        ts = sb[j]
                        tkey = t * 3 + ts
                        od = dens_tab[tkey]
                        mixing = False
                        if st == GAS and ts == GAS:
                            # Turbulência: na agitação, gases se misturam; e só
                            # separam por densidade se a diferença for grande.
                            if agitated and t != m and rand() < gas_mix:
                                mixing = True
                            elif od >= my_d * gas_stratify:
                                k += 1
                                continue
                        if (mixing or od < my_d) and (st == LIQUID or not rigid_tab[tkey]) and not (
                                my_rigid and (supported(i, d) or (
                                    c != d and rigid_tab[cb[i + offs[d]] * 3
                                                         + sb[i + offs[d]]]))):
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
            for arr in (self.temp, self.melt, self.boil, self.life, self.loose):
                arr[box] = np.pad(arr[box], 1).ravel()[perm].reshape(w + 2, hp)[inner]
            origin = np.frombuffer(origin_l, dtype=np.int64)[perm]
            self.field_origin[box] = origin.reshape(w + 2, hp)[inner]

    def mobile_mask(self, fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
        """Grade com True nas partículas que têm alguma chance de se mover."""
        xs, ys = np.nonzero(self.cells)
        angle = np.arctan2(fy, fx) / EIGHTH
        flat = (xs + 1) * (self.height + 2) + (ys + 1)
        mask = np.zeros(self.cells.shape, dtype=bool)
        mask[xs, ys] = self._mobile(self.cells, self.state, self.loose, flat, angle[xs, ys],
                                    self.state[xs, ys])
        return mask

    @staticmethod
    def _mobile(cells: np.ndarray, state_grid: np.ndarray, loose: np.ndarray, flat: np.ndarray,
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
        rigid_p = np.pad(RIGID[cells, state_grid] & occ, 1).ravel()
        mine = dens_p[flat]
        liquid = state == LIQUID  # só líquidos atravessam sólidos rígidos
        offsets = [dx * hp + dy for dx, dy in DIRECTIONS]
        mobile = state == GAS

        # 1ª etapa, barata: algum vizinho vazio ou mais leve e atravessável, em
        # qualquer direção? No interior de um corpo quase ninguém passa daqui.
        candidate = np.zeros(len(flat), dtype=bool)
        for off in offsets:
            nb = flat + off
            candidate |= (dens_p[nb] < mine) & (liquid | ~rigid_p[nb])
        idx = np.flatnonzero(candidate & ~mobile)

        # 2ª etapa, só para quem passou: esse vizinho fica numa direção que a
        # partícula tenta (até MAX_ANGLE_EIGHTHS da gravidade)?
        if len(idx):
            f, a, mi, liq = flat[idx], angle[idx], mine[idx], liquid[idx]
            limit = np.where(state[idx] == SOLID, MAX_ANGLE_EIGHTHS[SOLID],
                             MAX_ANGLE_EIGHTHS[LIQUID])
            ok = np.zeros(len(idx), dtype=bool)
            for k, off in enumerate(offsets):
                # Distância angular entre a direção k e a gravidade, em oitavos (0 a 4).
                dist = np.abs((k - a + 4.0) % 8.0 - 4.0)
                nb = f + off
                ok |= (dens_p[nb] < mi) & (liq | ~rigid_p[nb]) & (dist <= limit)
            mobile[idx] = ok

        # Quem não anda sozinho (plantas presas, velocidade 0) nunca entra no
        # laço: só se move quando outro o empurra.
        px, py = flat // hp - 1, flat % hp - 1
        still = (SPEED[cells[px, py], state] == 0) & ~loose[px, py]
        return mobile & ~still
