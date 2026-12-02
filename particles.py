"""Materiais, seus três estados (sólido, líquido, gasoso) e propriedades térmicas.

Temperaturas em kelvin. A energia térmica de uma célula é medida em J/cm³
(cada célula vale 1 cm³ de material) e a temperatura é derivada dela:

    E = 0                            no zero absoluto
    sólido:   T = E / c_s            até a fusão
    fusão:    T = T_fusão            enquanto absorve o calor latente L_f
    líquido:  T sobe com c_l         até a ebulição
    ebulição: T = T_ebulição         enquanto absorve o calor latente L_v
    gás:      T sobe com c_g

Os valores de fusão, ebulição, capacidade térmica e calor latente da água são
os reais. Os das rochas e metais têm a ordem de grandeza real, com o calor
latente de vaporização reduzido para dar para ferver no jogo.
"""
from dataclasses import dataclass

import numpy as np

EMPTY = 0
SAND = 1
WATER = 2
BASALT = 3
IRON = 4
GLASS = 5
DIRT = 6
OBSIDIAN = 7

SOLID = 0
LIQUID = 1
GAS = 2
STATE_NAMES = ("sólido", "líquido", "gasoso")

ROOM_TEMP = 293  # 20 °C: temperatura padrão das partículas novas


@dataclass(frozen=True)
class Phase:
    name: str
    color: tuple[int, int, int]
    density: float        # g/cm³; também é a massa usada na gravidade
    speed: float          # células por tick (base)
    heat_capacity: float  # J/(cm³·K)
    diffusivity: float    # fração da diferença de temperatura trocada por tick com um vizinho


@dataclass(frozen=True)
class Material:
    name: str
    melt: int             # K, sólido -> líquido
    boil: int             # K, líquido -> gás
    latent_fusion: float  # J/cm³
    latent_vapor: float   # J/cm³
    solid: Phase
    liquid: Phase
    gas: Phase
    powder: bool = False  # sólido em pó escorrega pelas diagonais; senão é rígido
    freezes_into: int | None = None  # material em que o líquido vira ao solidificar devagar
    quench_into: int | None = None   # ... e ao solidificar rápido (padrão: o mesmo de cima)
    # Quanto a fusão e a ebulição sobem por célula de profundidade (fração do
    # valor na superfície). A pressão dificulta derreter e ferver.
    pressure_melt: float = 0.0
    pressure_boil: float = 0.0
    radiogenic: float = 0.0  # J por tick gerados por decaimento radioativo

    def phase(self, state: int) -> Phase:
        return (self.solid, self.liquid, self.gas)[state]


def _gas(name, color, density):
    # Gás real guarda pouquíssimo calor por volume; aqui ele é "denso" o bastante
    # para não oscilar numericamente.
    return Phase(name, color, density, 1.5, heat_capacity=0.5, diffusivity=0.05)


# Vidro aqui é sílica fundida: mesma fusão e ebulição da areia (quartzo).
_SILICA = dict(melt=1986, boil=2503, latent_fusion=380.0, latent_vapor=8000.0,
               pressure_melt=0.015, pressure_boil=0.015, radiogenic=1.9)

# Rochas compartilham fusão e ebulição (basalto) e o mesmo líquido (lava),
# para que a lava possa solidificar em qualquer uma delas sem saltos de energia.
_ROCK = dict(melt=1473, boil=2773, latent_fusion=1100.0, latent_vapor=8000.0,
             pressure_melt=0.015, pressure_boil=0.015)
_LAVA = Phase("Lava", (230, 80, 20), 2.7, 0.6, 2.6, 0.05)
_ROCK_VAPOR = _gas("Vapor de rocha", (180, 140, 130), 0.25)

MATERIALS: dict[int, Material] = {
    SAND: Material(
        "Areia", **_SILICA, powder=True, freezes_into=GLASS,
        # Densidade do monte de areia (grãos + ar entre eles), não do grão de quartzo (2,65).
        solid=Phase("Areia", (220, 190, 110), 1.6, 1.0, 1.9, 0.08),
        liquid=Phase("Areia derretida", (255, 140, 40), 2.3, 0.5, 2.3, 0.1),
        gas=_gas("Vapor de sílica", (250, 220, 180), 0.2),
    ),
    WATER: Material(
        "Água", melt=273, boil=373, latent_fusion=334.0, latent_vapor=2260.0,
        # A pressão quase não muda a fusão do gelo, mas sobe muito a ebulição:
        # no fundo do oceano a água segue líquida acima de 373 K.
        pressure_melt=0.0, pressure_boil=0.05,
        solid=Phase("Gelo", (180, 220, 255), 0.92, 0.6, 1.9, 0.1),   # gelo boia na água
        liquid=Phase("Água", (60, 120, 230), 1.0, 1.5, 4.2, 0.1),
        gas=_gas("Vapor", (200, 210, 230), 0.05),
    ),
    BASALT: Material(
        "Basalto", **_ROCK, radiogenic=3.2,  # urânio, tório, potássio
        freezes_into=BASALT, quench_into=OBSIDIAN,
        solid=Phase("Basalto", (120, 120, 130), 3.0, 0.6, 2.4, 0.05),
        liquid=_LAVA,
        gas=_ROCK_VAPOR,
    ),
    # Vidro vulcânico: lava que esfriou rápido demais para cristalizar.
    OBSIDIAN: Material(
        "Obsidiana", **_ROCK, radiogenic=1.5,
        freezes_into=BASALT, quench_into=OBSIDIAN,
        solid=Phase("Obsidiana", (45, 35, 60), 2.4, 0.6, 2.4, 0.05),
        liquid=_LAVA,
        gas=_ROCK_VAPOR,
    ),
    # Solo: pó de rocha e minerais. Derretida vira lava, que esfria em basalto
    # ou obsidiana.
    DIRT: Material(
        "Terra", **_ROCK, powder=True, radiogenic=1.0,
        freezes_into=BASALT, quench_into=OBSIDIAN,
        solid=Phase("Terra", (120, 85, 55), 1.5, 0.8, 1.6, 0.04),
        liquid=_LAVA,
        gas=_ROCK_VAPOR,
    ),
    IRON: Material(
        "Ferro", melt=1811, boil=3134, latent_fusion=1930.0, latent_vapor=12000.0,
        pressure_melt=0.015, pressure_boil=0.015, radiogenic=0.3,
        solid=Phase("Ferro", (170, 175, 185), 7.8, 0.5, 3.5, 0.2),
        liquid=Phase("Ferro derretido", (255, 170, 60), 7.0, 1.0, 3.0, 0.15),
        gas=_gas("Vapor de ferro", (210, 200, 190), 0.4),
    ),
    GLASS: Material(
        "Vidro", **_SILICA,
        solid=Phase("Vidro", (170, 230, 220), 2.5, 0.6, 1.9, 0.08),
        liquid=Phase("Vidro derretido", (255, 190, 90), 2.3, 0.5, 2.3, 0.1),
        gas=_gas("Vapor de vidro", (230, 230, 220), 0.2),
    ),
}

# ---- tabelas indexadas por [material] ou [material, estado] ------------------
N_MATERIALS = max(MATERIALS) + 1
DENSITY = np.zeros((N_MATERIALS, 3))
COLOR = np.zeros((N_MATERIALS, 3, 3), dtype=np.uint8)
HEAT_CAPACITY = np.ones((N_MATERIALS, 3))
DIFFUSIVITY = np.zeros((N_MATERIALS, 3))
MELT = np.zeros(N_MATERIALS)
BOIL = np.zeros(N_MATERIALS)
PRESSURE_MELT = np.zeros(N_MATERIALS)
PRESSURE_BOIL = np.zeros(N_MATERIALS)
RADIOGENIC = np.zeros(N_MATERIALS)
LATENT_FUSION = np.zeros(N_MATERIALS)
LATENT_VAPOR = np.zeros(N_MATERIALS)
FREEZES_INTO = np.arange(N_MATERIALS, dtype=np.uint8)
QUENCH_INTO = np.arange(N_MATERIALS, dtype=np.uint8)
# Energias (J/cm³) em que começam e terminam a fusão e a ebulição.
E_MELT_START = np.zeros(N_MATERIALS)
E_MELT_END = np.zeros(N_MATERIALS)
E_BOIL_START = np.zeros(N_MATERIALS)
E_BOIL_END = np.zeros(N_MATERIALS)

for _id, _m in MATERIALS.items():
    MELT[_id], BOIL[_id] = _m.melt, _m.boil
    PRESSURE_MELT[_id], PRESSURE_BOIL[_id] = _m.pressure_melt, _m.pressure_boil
    RADIOGENIC[_id] = _m.radiogenic
    LATENT_FUSION[_id], LATENT_VAPOR[_id] = _m.latent_fusion, _m.latent_vapor
    if _m.freezes_into is not None:
        FREEZES_INTO[_id] = QUENCH_INTO[_id] = _m.freezes_into
    if _m.quench_into is not None:
        QUENCH_INTO[_id] = _m.quench_into
    for _s in (SOLID, LIQUID, GAS):
        _p = _m.phase(_s)
        DENSITY[_id, _s] = _p.density
        COLOR[_id, _s] = _p.color
        HEAT_CAPACITY[_id, _s] = _p.heat_capacity
        DIFFUSIVITY[_id, _s] = _p.diffusivity
    E_MELT_START[_id] = _m.solid.heat_capacity * _m.melt
    E_MELT_END[_id] = E_MELT_START[_id] + _m.latent_fusion
    E_BOIL_START[_id] = E_MELT_END[_id] + _m.liquid.heat_capacity * (_m.boil - _m.melt)
    E_BOIL_END[_id] = E_BOIL_START[_id] + _m.latent_vapor


def state_for(material: int, temp: float) -> int:
    """Estado "natural" de um material numa temperatura (fora das transições)."""
    m = MATERIALS[material]
    if temp < m.melt:
        return SOLID
    return LIQUID if temp < m.boil else GAS


def energy_for(material: int, temp: float, state: int | None = None) -> float:
    """Energia térmica de uma célula com essa temperatura e estado."""
    m = MATERIALS[material]
    if state is None:
        state = state_for(material, temp)
    if state == SOLID:
        return m.solid.heat_capacity * min(temp, m.melt)
    if state == LIQUID:
        return E_MELT_END[material] + m.liquid.heat_capacity * min(max(temp, m.melt) - m.melt,
                                                                 m.boil - m.melt)
    return E_BOIL_END[material] + m.gas.heat_capacity * max(temp - m.boil, 0)


def _thresholds(mat, melt=None, boil=None):
    """Energias de início e fim da fusão e da ebulição de cada célula.

    `melt` e `boil` permitem pontos de fusão/ebulição por célula (subidos pela
    pressão); sem eles valem os da superfície.
    """
    tm = MELT[mat] if melt is None else melt
    tb = BOIL[mat] if boil is None else boil
    ems = HEAT_CAPACITY[mat, SOLID] * tm
    eme = ems + LATENT_FUSION[mat]
    ebs = eme + HEAT_CAPACITY[mat, LIQUID] * (tb - tm)
    ebe = ebs + LATENT_VAPOR[mat]
    return tm, tb, ems, eme, ebs, ebe


def temperature_from_energy(mat, energy, melt=None, boil=None):
    """Temperatura (K) de cada célula a partir da energia; vetorizado."""
    tm, tb, ems, eme, ebs, ebe = _thresholds(mat, melt, boil)
    return np.select(
        [energy < ems, energy < eme, energy < ebs, energy < ebe],
        [energy / HEAT_CAPACITY[mat, SOLID], tm,
         tm + (energy - eme) / HEAT_CAPACITY[mat, LIQUID], tb],
        tb + (energy - ebe) / HEAT_CAPACITY[mat, GAS],
    )


def state_from_energy(mat, energy, previous, melt=None, boil=None):
    """Estado de cada célula a partir da energia; vetorizado.

    Durante uma transição (energia entre o início e o fim do calor latente) a
    célula mantém o estado anterior: o gelo só vira água depois de absorver
    todo o calor de fusão, e a água só congela depois de perdê-lo inteiro.
    """
    _, _, ems, eme, ebs, ebe = _thresholds(mat, melt, boil)
    melting = (energy >= ems) & (energy < eme)
    boiling = (energy >= ebs) & (energy < ebe)
    new = np.select([energy < ems, energy < ebs, energy < ebe], [SOLID, LIQUID, LIQUID], GAS)
    new = np.where(melting, np.where(previous == SOLID, SOLID, LIQUID), new)
    new = np.where(boiling, np.where(previous == GAS, GAS, LIQUID), new)
    return new.astype(np.uint8)


def speed_for(material: int, state: int, temp: float) -> float:
    """Velocidade (células/tick) conforme material, estado e temperatura.

    Sólidos andam na velocidade base. Líquidos ficam mais fluidos ao esquentar
    (de 1x na fusão até 2x na ebulição) e gases ficam mais agitados (+1x a
    cada 500 K acima da ebulição, até 3x).
    """
    m = MATERIALS[material]
    base = m.phase(state).speed
    if state == LIQUID:
        frac = (temp - m.melt) / max(1, m.boil - m.melt)
        return base * (1.0 + min(max(frac, 0.0), 1.0))
    if state == GAS:
        return base * min(3.0, 1.0 + max(temp - m.boil, 0) / 500.0)
    return base
