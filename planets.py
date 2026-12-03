"""Planetas prontos: o de exemplo, parecido com as camadas da Terra, e outros mais simples.

Cada construtor recebe um World vazio e o preenche. O jogo usa `build` com a
tecla P; os scripts de captura e de benchmark também.
"""
import math

import numpy as np

from particles import (
    BASALT, BRINE, CO2, COAL, DIAMOND, DIRT, EMPTY, GLASS, GRAPHITE, IRON, OBSIDIAN, OIL,
    NITROGEN, OXYGEN, PLANT, SALT, SAND, SEED, SOLID, WATER, energies_for, natural_states,
)
from simulation import World

# Células onde árvores e sementes podem ser colocadas: vácuo ou atmosfera.
GAS_CELLS = (EMPTY, NITROGEN, OXYGEN, CO2)


# ---- ferramentas ---------------------------------------------------------------

def fill(world: World, xs, ys, material: int, temp):
    """Põe `material` nas células dadas (substituindo o que houver), na temperatura dada.

    O estado e a energia são acertados depois, em `settle`, já com a pressão.
    """
    xs, ys = np.asarray(xs), np.asarray(ys)
    world.cells[xs, ys] = material
    world.temp[xs, ys] = temp
    world.state[xs, ys] = SOLID
    world.life[xs, ys] = 0


def settle(world: World):
    """Acerta estado e energia de cada célula para a temperatura que ela tem,
    considerando os pontos de fusão e ebulição subidos pela pressão.

    Sem isso, o ferro do núcleo, pintado com os pontos de fusão da superfície,
    nasceria todo líquido e mudaria de estado (e de temperatura) no primeiro tick.
    """
    world.update_pressure()
    occ = world.cells != EMPTY
    mat, temp = world.cells[occ], world.temp[occ]
    melt, boil = world.melt[occ], world.boil[occ]
    state = natural_states(mat, temp, melt, boil)
    world.state[occ] = state
    world.energy[occ] = energies_for(mat, temp, state, melt, boil)
    world.energy[~occ] = 0.0
    world.temp[~occ] = 0.0
    world._fields = None


def _harmonics(rng, amplitude, ks=range(2, 7)):
    """Ondulação suave em volta do planeta: soma de ondas com fases aleatórias."""
    ks = np.array(list(ks))
    amps = rng.normal(0, 1, ks.size) / ks
    amps *= amplitude / np.abs(amps).sum()
    phases = rng.uniform(0, 2 * np.pi, ks.size)
    return lambda theta: np.sum(amps[:, None] * np.cos(ks[:, None] * np.atleast_1d(theta)
                                                        + phases[:, None]), axis=0)


def _land_arcs(angles, land):
    """Trechos contínuos de terra (ângulo central, meia largura), do maior ao menor."""
    n = len(angles)
    if land.all() or not land.any():
        return [(0.0, np.pi)]
    start = int(np.argmin(land))             # começa num trecho de mar
    runs, length = [], 0
    for k in range(1, n + 1):
        i = (start + k) % n
        if land[i]:
            length += 1
        elif length:
            runs.append((i - length, length))
            length = 0
    if length:
        runs.append(((start + n + 1 - length) % n, length))
    step = 2 * np.pi / n
    arcs = [(angles[(s0 + ln // 2) % n], ln * step / 2) for s0, ln in runs]
    return sorted(arcs, key=lambda a: -a[1])


def _angle_in(theta, center, half_width):
    """Se o ângulo está dentro do arco centrado em `center` (radianos)."""
    return np.abs((theta - center + np.pi) % (2 * np.pi) - np.pi) <= half_width


# ---- planeta de exemplo: as camadas da Terra ---------------------------------------

# Raio da superfície sólida, como fração da altura da grade. O custo da
# simulação cresce com o tamanho do planeta (~30 mil partículas em 0,34).
EARTH_SIZE = 0.34


def earth(world: World, seed: int = 1):
    """Planeta parecido com os diagramas das camadas da Terra, com todos os elementos.

    De dentro para fora: núcleo interno de ferro sólido e núcleo externo de
    ferro líquido (a pressão decide qual parte fica sólida), manto de basalto
    com diamantes no fundo, crosta continental (solo, areia e embasamento de
    basalto, com carvão, grafite e um bolsão de petróleo preso), crosta
    oceânica sob um oceano de água salgada, uma ilha vulcânica com lava, um
    lago de água doce, um deserto com vidro, uma salina, uma geleira no pico
    mais alto, florestas e uma atmosfera.
    """
    rng = np.random.default_rng(seed)
    w, h = world.width, world.height
    cx, cy = w / 2, h / 2
    R = EARTH_SIZE * h               # raio médio da superfície sólida
    outer_core_r = 0.55 * R         # o núcleo interno sai da pressão (ver settle)
    crust = 7.0                      # espessura da crosta (células)
    sea = R + 1.0                    # nível do mar
    atmosphere = R + 0.09 * h

    xs, ys = np.meshgrid(np.arange(w), np.arange(h), indexing="ij")
    dx, dy = xs + 0.5 - cx, ys + 0.5 - cy
    r = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx)

    # Relevo: continentes onde a superfície passa do nível do mar.
    waves = _harmonics(rng, 6.0)
    relief = waves(theta.ravel()).reshape(r.shape)
    angles = np.linspace(-np.pi, np.pi, 720, endpoint=False)
    profile = waves(angles)
    arcs = _land_arcs(angles, profile > sea - R + 0.5)
    (main_at, main_half), (other_at, other_half) = arcs[0], arcs[min(1, len(arcs) - 1)]
    # Ilha vulcânica: um cone estreito no meio do oceano mais fundo.
    volcano_at = angles[np.argmin(profile)]
    cone = np.clip(1 - np.abs((theta - volcano_at + np.pi) % (2 * np.pi) - np.pi) / 0.09, 0, 1)
    relief = np.maximum(relief, -6 + 9.5 * cone)
    # No maior continente: deserto de um lado, floresta e um lago do outro, e a
    # geleira no ponto mais alto. No segundo: salina e petróleo.
    desert_at, desert_half = main_at - main_half * 0.6, main_half * 0.3
    lake_at = main_at + main_half * 0.55
    lake = _angle_in(theta, lake_at, min(0.07, main_half * 0.2))
    relief = np.where(lake, relief - 3.5, relief)
    in_main = np.abs((angles - main_at + np.pi) % (2 * np.pi) - np.pi) <= main_half
    peak_at = angles[np.argmax(np.where(in_main, profile, -np.inf))]
    surface = R + relief

    continent = surface > sea
    depth = surface - r              # profundidade abaixo da superfície local

    # Temperatura: núcleo a uma temperatura só, manto esfriando até a base da
    # crosta e a crosta esfriando até a superfície.
    mantle_top = R - crust - 3
    # A base do manto é um pouco mais fria que o núcleo (como a camada limite
    # entre os dois na Terra): fica abaixo da fusão do basalto naquela pressão.
    core_temp, mantle_base, mantle_temp, surface_temp = 3150.0, 2950.0, 1500.0, 290.0
    temp = np.where(
        r < outer_core_r, core_temp,
        np.where(r < mantle_top,
                 mantle_temp + (mantle_base - mantle_temp)
                 * np.clip((mantle_top - r) / (mantle_top - outer_core_r), 0, 1) ** 0.8,
                 # Na crosta a temperatura sobe devagar perto da superfície e
                 # rápido perto da base, como na crosta real.
                 surface_temp + (mantle_temp - surface_temp)
                 * np.clip(depth / (crust + 3), 0, 1) ** 3))

    solid = r <= surface
    layer = np.full(r.shape, EMPTY, dtype=np.uint8)
    layer[solid & (r < outer_core_r)] = IRON
    layer[solid & (r >= outer_core_r)] = BASALT          # manto e base da crosta

    # Crosta continental: solo por cima, areia, embasamento de basalto.
    land = continent & solid
    desert = land & _angle_in(theta, desert_at, desert_half)
    forest = land & ~desert
    layer[land & (depth < 5)] = SAND
    layer[forest & (depth < 2)] = DIRT
    # Crosta oceânica: basalto com uma camada fina de sedimento.
    layer[solid & ~continent & (depth < 1)] = SAND

    # Ilha vulcânica: rocha vulcânica por cima e lava no conduto.
    island = cone > 0.3
    layer[solid & island & (depth < 2)] = OBSIDIAN
    vent = island & (cone > 0.85) & (depth >= 1.5) & (depth < 9) & solid
    layer[vent] = BASALT
    temp = np.where(vent, 2100.0, temp)          # acima da fusão, mesmo sob pressão

    # Depósitos na crosta continental.
    coal = forest & _angle_in(theta, main_at + main_half * 0.1, main_half * 0.3) \
        & (depth >= 5) & (depth < 6.5)
    layer[coal] = COAL                                    # floresta antiga soterrada
    # Petróleo num domo do embasamento: o basalto sobe até perto da superfície
    # e o bolsão fica dentro dele, coberto e cercado por rocha firme.
    dome = land & _angle_in(theta, other_at - other_half * 0.3, other_half * 0.45) \
        & (depth >= 2) & (depth < crust + 2)
    layer[dome] = BASALT
    # O bolsão é um retângulo alinhado à grade: assim o teto e as paredes têm
    # rocha dos dois lados em qualquer direção da gravidade (ver "arco" em
    # simulation.py) e o petróleo fica preso.
    oil_at = other_at - other_half * 0.3
    oil_r = R + float(waves(np.array([oil_at]))[0]) - 5.5
    ox, oy = int(cx + oil_r * math.cos(oil_at)), int(cy + oil_r * math.sin(oil_at))
    oil = np.zeros(r.shape, dtype=bool)
    oil[ox - 2:ox + 3, oy - 1:oy + 2] = True
    oil &= dome
    layer[oil] = OIL
    graphite = land & _angle_in(theta, main_at - main_half * 0.2, 0.06) \
        & (depth >= 9) & (depth < 11)
    layer[graphite] = GRAPHITE
    glass = desert & (depth < 1) & (rng.random(r.shape) < 0.08)
    layer[glass] = GLASS                                  # areia fundida por raios
    salt_flat = land & _angle_in(theta, other_at + other_half * 0.45, other_half * 0.25) \
        & (depth < 1.2) & ~_angle_in(theta, lake_at, 0.3)
    layer[salt_flat] = SALT
    # Diamantes no fundo do manto.
    diamond_at = rng.uniform(-np.pi, np.pi)
    diamonds = (_angle_in(theta, diamond_at, 0.08) & (r > outer_core_r + 4)
                & (r < outer_core_r + 9) & (rng.random(r.shape) < 0.35))
    layer[diamonds] = DIAMOND

    # Água: oceano salgado nas bacias, lago de água doce no continente.
    lake_water = lake & ~solid & (r <= R + relief + 3.5)
    ocean = ~solid & ~continent & (r <= sea) & ~lake
    layer[ocean] = BRINE
    layer[lake_water] = WATER
    temp = np.where(ocean | lake_water, 284.0, temp)

    # Geleira no pico mais alto.
    peak = _angle_in(theta, peak_at, 0.05)
    glacier = peak & ~solid & (r <= surface + 2.5)
    layer[glacier] = WATER
    temp = np.where(glacier, 250.0, temp)

    filled = layer != EMPTY
    for material in np.unique(layer[filled]):
        mask = layer == material
        fill(world, xs[mask], ys[mask], int(material), temp[mask])

    # Atmosfera: mais densa embaixo, rarefeita em cima. Como o ar real, ~78%
    # nitrogênio e ~21% oxigênio, com um pouco de gás carbônico e vapor.
    top = np.maximum(surface, sea)
    above = (world.cells == EMPTY) & (r > top) & (r < atmosphere)
    height = r - top
    air = above & (rng.random(r.shape) < 0.5 * np.exp(-height / 8.0))
    air_temp = 270.0 - 1.5 * height
    oxygen = air & (rng.random(r.shape) < 0.21 / 0.99)
    fill(world, xs[air & ~oxygen], ys[air & ~oxygen], NITROGEN, air_temp[air & ~oxygen])
    fill(world, xs[oxygen], ys[oxygen], OXYGEN, air_temp[oxygen])
    # Um pouco de gás carbônico misturado ao ar perto da superfície.
    co2 = air & (height < 8) & (rng.random(r.shape) < 0.04)
    fill(world, xs[co2], ys[co2], CO2, 280.0)
    vapor = (world.cells == EMPTY) & (r > top) & (height < 6) & (rng.random(r.shape) < 0.03)
    fill(world, xs[vapor], ys[vapor], WATER, 380.0)

    settle(world)
    _plant_forests(world, rng, forest & (depth >= 0) & (depth < 1), cx, cy)
    return world


def _plant_forests(world: World, rng, soil, cx, cy):
    """Capim, árvores (troncos para cima, contra a gravidade) e sementes sobre o solo.

    O capim cobre quase todo o solo e as copas das árvores se encostam: a
    floresta é contínua, então um incêndio consegue correr por ela.
    """
    xs, ys = np.nonzero(soil & (world.cells == DIRT))
    grass = []
    for x, y in zip(xs.tolist(), ys.tolist()):
        ux, uy = x + 0.5 - cx, y + 0.5 - cy
        norm = math.hypot(ux, uy)
        px, py = int(round(x + ux / norm)), int(round(y + uy / norm))
        if world.cells[px, py] in GAS_CELLS and rng.random() < 0.8:
            grass.append((px, py))
    order = rng.permutation(len(xs))
    for k in order[: len(xs) // 3]:
        x, y = int(xs[k]), int(ys[k])
        ux, uy = x + 0.5 - cx, y + 0.5 - cy
        norm = math.hypot(ux, uy)
        ux, uy = ux / norm, uy / norm
        height = int(rng.integers(3, 9))
        trunk = []
        for step in range(1, height + 1):
            px, py = int(round(x + ux * step)), int(round(y + uy * step))
            if not (0 <= px < world.width and 0 <= py < world.height):
                break
            if world.cells[px, py] not in GAS_CELLS:
                break
            trunk.append((px, py))
        if not trunk:
            continue
        # Copa: alguns galhos em volta da ponta do tronco.
        tx, ty = trunk[-1]
        crown = [(tx + ox, ty + oy) for ox in range(-2, 3) for oy in range(-2, 3)
                 if ox * ox + oy * oy <= 5 and rng.random() < 0.6]
        cells = [(px, py) for px, py in trunk + crown
                 if 0 <= px < world.width and 0 <= py < world.height
                 and world.cells[px, py] in GAS_CELLS]
        if cells:
            px, py = zip(*cells)
            fill(world, px, py, PLANT, 290.0)
    grass = [(px, py) for px, py in grass if world.cells[px, py] in GAS_CELLS]
    if grass:
        px, py = zip(*grass)
        fill(world, px, py, PLANT, 290.0)
    # Sementes logo acima do capim (o solo já está quase todo coberto).
    seeds = soil & (rng.random(soil.shape) < 0.05)
    sx, sy = np.nonzero(seeds)
    for x, y in zip(sx.tolist(), sy.tolist()):
        ux, uy = x + 0.5 - cx, y + 0.5 - cy
        norm = math.hypot(ux, uy)
        for step in (1, 2):
            px, py = int(round(x + ux * step / norm)), int(round(y + uy * step / norm))
            if world.cells[px, py] in GAS_CELLS:
                fill(world, [px], [py], SEED, 290.0)
                break
    settle(world)


# ---- planetas simples em camadas ------------------------------------------------------

def layered(world: World, layers, r_solid, seed: int = 1, core_temp=2900.0,
            temp_noise=0.12, mixing=1.8, surface_temp=290.0):
    """Camadas concêntricas onduladas: (material, raio externo, densidade, ondulação)."""
    rng = np.random.default_rng(seed)
    cx, cy = world.width // 2, world.height // 2
    shapes = [_harmonics(rng, b, range(2, 8)) for *_, b in layers]
    r_max = int(max(r * (1 + b) for _, r, _, b in layers)) + 2
    for x in range(cx - r_max, cx + r_max + 1):
        for y in range(cy - r_max, cy + r_max + 1):
            if not (0 <= x < world.width and 0 <= y < world.height):
                continue
            r = float(np.hypot(x - cx, y - cy))
            theta = float(np.arctan2(y - cy, x - cx))
            jitter = rng.normal(0, mixing)
            for (material, outer, density, _), shape in zip(layers, shapes):
                if r + jitter <= outer * (1 + shape(theta)[0]):
                    if r >= r_solid:
                        t = surface_temp
                    else:
                        t = surface_temp + (core_temp - surface_temp) * (1 - (r / r_solid) ** 2)
                        t *= 1 + rng.normal(0, temp_noise)
                    world.paint(x, y, material, temp=t, density=density)
                    break
    return world


def _scaled(world, radii):
    """Raios pensados para uma grade de 150 células de altura, escalados para esta."""
    return world.height / 150 * np.asarray(radii, dtype=float)


def normal(world: World, seed: int = 1):
    r = _scaled(world, [21, 26, 31, 35, 47])
    return layered(world, [(IRON, r[0], 1.0, 0.09), (BASALT, r[1], 1.0, 0.09),
                           (SAND, r[2], 1.0, 0.09), (DIRT, r[3], 1.0, 0.09),
                           (WATER, r[4], 0.9, 0.09)], r[3], seed)


def big(world: World, seed: int = 1):
    r = _scaled(world, [28, 40, 48, 54, 66])
    return layered(world, [(IRON, r[0], 1.0, 0.09), (BASALT, r[1], 1.0, 0.09),
                           (SAND, r[2], 1.0, 0.09), (DIRT, r[3], 1.0, 0.09),
                           (WATER, r[4], 0.9, 0.09)], r[3], seed)


# Nome -> (construtor, temperatura do espaço em K). A temperatura do espaço faz o
# papel do Sol: com 3 K a superfície congela.
PLANETS = {
    "terra": (earth, 260.0),
    "normal": (normal, 3.0),
    "grande": (big, 3.0),
}


def build(name: str, width: int, height: int, seed: int = 1) -> World:
    """Cria um World com o planeta pedido, já com a temperatura do espaço certa."""
    builder, space = PLANETS[name]
    world = World(width, height, seed=seed, space_temp=space)
    builder(world, seed)
    return world
