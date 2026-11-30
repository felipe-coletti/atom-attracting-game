"""Materiais, seus três estados (sólido, líquido, gasoso) e propriedades."""
from dataclasses import dataclass

import numpy as np

EMPTY = 0
SAND = 1
WATER = 2
STONE = 3
IRON = 4
GLASS = 5

SOLID = 0
LIQUID = 1
GAS = 2
STATE_NAMES = ("sólido", "líquido", "gasoso")

# Temperatura "ambiente": partículas novas nascem com ela e a superfície dos
# planetas irradia calor para o espaço tendendo a ela.
AMBIENT_TEMP = 20


@dataclass(frozen=True)
class Phase:
    name: str
    color: tuple[int, int, int]
    density: float   # também é a massa usada na gravidade
    speed: float     # células por tick (base)


@dataclass(frozen=True)
class Material:
    name: str
    melt: int                 # sólido -> líquido
    boil: int                 # líquido -> gás
    solid: Phase
    liquid: Phase
    gas: Phase
    powder: bool = False      # sólido em pó escorrega pelas diagonais; senão é rígido
    conductivity: float = 0.15  # fração da diferença de temperatura trocada por tick
    freezes_into: int | None = None  # material em que o líquido vira ao solidificar

    def phase(self, state: int) -> Phase:
        return (self.solid, self.liquid, self.gas)[state]


MATERIALS: dict[int, Material] = {
    SAND: Material(
        "Areia", melt=1700, boil=2230, powder=True, freezes_into=GLASS,
        solid=Phase("Areia", (220, 190, 110), 2.6, 1.0),
        liquid=Phase("Areia derretida", (255, 140, 40), 2.3, 0.5),
        gas=Phase("Vapor de sílica", (250, 220, 180), 0.2, 1.5),
    ),
    WATER: Material(
        "Água", melt=0, boil=100,
        solid=Phase("Gelo", (180, 220, 255), 0.9, 0.6),   # gelo boia na água
        liquid=Phase("Água", (60, 120, 230), 1.0, 1.5),
        gas=Phase("Vapor", (200, 210, 230), 0.05, 1.5),
    ),
    STONE: Material(
        "Pedra", melt=1200, boil=2500,
        solid=Phase("Pedra", (120, 120, 130), 3.0, 0.6),
        liquid=Phase("Lava", (230, 80, 20), 2.7, 0.6),
        gas=Phase("Vapor de rocha", (180, 140, 130), 0.25, 1.5),
    ),
    IRON: Material(
        "Ferro", melt=1538, boil=2862, conductivity=0.24,
        solid=Phase("Ferro", (170, 175, 185), 7.8, 0.5),
        liquid=Phase("Ferro derretido", (255, 170, 60), 7.0, 1.0),
        gas=Phase("Vapor de ferro", (210, 200, 190), 0.4, 1.5),
    ),
    GLASS: Material(
        "Vidro", melt=1400, boil=2230, conductivity=0.1,
        solid=Phase("Vidro", (170, 230, 220), 2.5, 0.6),
        liquid=Phase("Vidro derretido", (255, 190, 90), 2.3, 0.5),
        gas=Phase("Vapor de vidro", (230, 230, 220), 0.2, 1.5),
    ),
}

# Tabelas indexadas por [material, estado] para as contas vetorizadas.
N_MATERIALS = max(MATERIALS) + 1
DENSITY = np.zeros((N_MATERIALS, 3), dtype=np.float32)
COLOR = np.zeros((N_MATERIALS, 3, 3), dtype=np.uint8)
MELT = np.zeros(N_MATERIALS, dtype=np.int32)
BOIL = np.zeros(N_MATERIALS, dtype=np.int32)
CONDUCTIVITY = np.zeros(N_MATERIALS, dtype=np.float32)
FREEZES_INTO = np.arange(N_MATERIALS, dtype=np.uint8)
for _id, _m in MATERIALS.items():
    MELT[_id], BOIL[_id], CONDUCTIVITY[_id] = _m.melt, _m.boil, _m.conductivity
    if _m.freezes_into is not None:
        FREEZES_INTO[_id] = _m.freezes_into
    for _s in (SOLID, LIQUID, GAS):
        DENSITY[_id, _s] = _m.phase(_s).density
        COLOR[_id, _s] = _m.phase(_s).color


def state_for(material: int, temp: int) -> int:
    m = MATERIALS[material]
    if temp < m.melt:
        return SOLID
    if temp < m.boil:
        return LIQUID
    return GAS


def speed_for(material: int, state: int, temp: int) -> float:
    """Velocidade (células/tick) conforme material, estado e temperatura.

    Sólidos andam na velocidade base. Líquidos ficam mais fluidos ao esquentar
    (de 1x no ponto de fusão até 2x no de ebulição) e gases ficam mais
    agitados (+1x a cada 500 graus acima da ebulição, até 3x).
    """
    m = MATERIALS[material]
    base = m.phase(state).speed
    if state == LIQUID:
        return base * (1.0 + (temp - m.melt) / max(1, m.boil - m.melt))
    if state == GAS:
        return base * min(3.0, 1.0 + (temp - m.boil) / 500.0)
    return base
