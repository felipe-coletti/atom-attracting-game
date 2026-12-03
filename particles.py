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
SALT = 8
BRINE = 9
NITROGEN = 10
SEED = 11
PLANT = 12
OIL = 13
COAL = 14
GRAPHITE = 15
DIAMOND = 16
CO2 = 17
OXYGEN = 18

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
    emissivity: float = 1.0  # fração da irradiação de um corpo negro (gases são quase transparentes)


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
    # para não oscilar numericamente. Gases quase não irradiam: sem isso, uma
    # atmosfera exposta ao espaço congelaria.
    return Phase(name, color, density, 1.0, heat_capacity=0.5, diffusivity=0.05,
                 emissivity=0.05)


# Vidro aqui é sílica fundida: mesma fusão e ebulição da areia (quartzo).
_SILICA = dict(melt=1986, boil=2503, latent_fusion=380.0, latent_vapor=8000.0,
               pressure_melt=0.015, pressure_boil=0.015, radiogenic=0.0375)

# Rochas compartilham fusão e ebulição (basalto) e o mesmo líquido (lava),
# para que a lava possa solidificar em qualquer uma delas sem saltos de energia.
# Como no manto da Terra, o ponto de fusão da rocha sobe com a pressão mais
# rápido que o do ferro: assim o núcleo externo pode ficar líquido sob um manto
# sólido.
_ROCK = dict(melt=1473, boil=2773, latent_fusion=1100.0, latent_vapor=8000.0,
             pressure_melt=0.03, pressure_boil=0.03)
# Rocha sólida é um ótimo isolante (o ferro conduz ~16x melhor no jogo; ~40x na
# vida real), e o calor radioativo é pequeno: como na Terra, o decaimento repõe
# menos da metade do calor que o planeta perde, e o interior esfria devagar.
# A lava conduz muito mais que a rocha sólida: imita a convecção da rocha
# derretida, que faz o interior se regular perto do ponto de fusão.
_LAVA = Phase("Lava", (230, 80, 20), 2.7, 0.6, 2.6, 0.2)
_ROCK_VAPOR = _gas("Vapor de rocha", (180, 140, 130), 0.25)

# Carbono: só derrete perto de 3.900 K (na prática, nunca no jogo). As
# transformações entre carvão, grafite e diamante são feitas por World.react.
_CARBON = dict(melt=3800, boil=3900, latent_fusion=1000.0, latent_vapor=8000.0,
               pressure_melt=0.005, pressure_boil=0.005)
_CARBON_LIQUID = Phase("Carbono líquido", (255, 210, 140), 1.8, 0.6, 2.0, 0.1)
_CARBON_VAPOR = _gas("Vapor de carbono", (220, 200, 170), 0.1)

MATERIALS: dict[int, Material] = {
    SAND: Material(
        "Areia", **_SILICA, powder=True, freezes_into=GLASS,
        # Densidade do monte de areia (grãos + ar entre eles), não do grão de quartzo (2,65).
        solid=Phase("Areia", (220, 190, 110), 1.6, 1.0, 1.9, 0.02),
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
        gas=_gas("Vapor", (200, 210, 230), 0.04),  # vapor d'água é mais leve que o ar
    ),
    # Salmoura: congela abaixo da água doce e ferve um pouco acima. Ao ferver,
    # se separa em vapor e cristais de sal (ver World.react).
    BRINE: Material(
        "Água salgada", melt=252, boil=375, latent_fusion=300.0, latent_vapor=2260.0,
        pressure_melt=0.0, pressure_boil=0.05,
        solid=Phase("Gelo salgado", (200, 225, 240), 0.92, 0.6, 1.9, 0.1),
        liquid=Phase("Água salgada", (40, 95, 185), 1.03, 1.5, 4.0, 0.1),
        gas=_gas("Vapor", (200, 210, 230), 0.04),
    ),
    SALT: Material(
        "Sal", melt=1074, boil=1738, latent_fusion=500.0, latent_vapor=5000.0,
        pressure_melt=0.015, pressure_boil=0.015, powder=True,
        solid=Phase("Sal", (240, 240, 232), 1.2, 1.0, 1.0, 0.06),  # monte de grãos
        liquid=Phase("Sal derretido", (255, 215, 170), 1.55, 0.8, 1.4, 0.08),
        gas=_gas("Vapor de sal", (235, 230, 220), 0.1),
    ),
    # O ar é uma mistura: ~78% nitrogênio e ~21% oxigênio. O oxigênio é ~14%
    # mais denso que o nitrogênio, mas a turbulência mantém os dois misturados
    # (ver GAS_STRATIFY e GAS_MIX em simulation.py). Só o oxigênio alimenta o fogo.
    NITROGEN: Material(
        "Nitrogênio", melt=63, boil=77, latent_fusion=21.0, latent_vapor=160.0,
        powder=True,
        solid=Phase("Nitrogênio sólido", (220, 225, 235), 1.03, 0.6, 1.0, 0.05),
        liquid=Phase("Nitrogênio líquido", (180, 200, 235), 0.81, 1.5, 1.7, 0.05),
        gas=_gas("Nitrogênio", (55, 72, 120), 0.056),
    ),
    OXYGEN: Material(
        "Oxigênio", melt=54, boil=90, latent_fusion=19.0, latent_vapor=240.0,
        powder=True,
        solid=Phase("Oxigênio sólido", (190, 215, 245), 1.43, 0.6, 1.0, 0.05),
        liquid=Phase("Oxigênio líquido", (140, 190, 245), 1.14, 1.5, 1.7, 0.05),  # azul-claro, como o real
        gas=_gas("Oxigênio", (75, 105, 160), 0.064),
    ),
    BASALT: Material(
        "Basalto", **_ROCK, radiogenic=0.0625,  # urânio, tório, potássio
        freezes_into=BASALT, quench_into=OBSIDIAN,
        solid=Phase("Basalto", (120, 120, 130), 3.0, 0.6, 2.4, 0.0125),
        liquid=_LAVA,
        gas=_ROCK_VAPOR,
    ),
    # Vidro vulcânico: lava que esfriou rápido demais para cristalizar.
    OBSIDIAN: Material(
        "Obsidiana", **_ROCK, radiogenic=0.03,
        freezes_into=BASALT, quench_into=OBSIDIAN,
        solid=Phase("Obsidiana", (45, 35, 60), 2.4, 0.6, 2.4, 0.0125),
        liquid=_LAVA,
        gas=_ROCK_VAPOR,
    ),
    # Solo: pó de rocha e minerais. Derretida vira lava, que esfria em basalto
    # ou obsidiana.
    DIRT: Material(
        "Terra", **_ROCK, powder=True, radiogenic=0.02,
        freezes_into=BASALT, quench_into=OBSIDIAN,
        solid=Phase("Terra", (120, 85, 55), 1.5, 0.8, 1.6, 0.01),
        liquid=_LAVA,
        gas=_ROCK_VAPOR,
    ),
    IRON: Material(
        "Ferro", melt=1811, boil=3134, latent_fusion=1930.0, latent_vapor=12000.0,
        pressure_melt=0.012, pressure_boil=0.012, radiogenic=0.005,
        solid=Phase("Ferro", (170, 175, 185), 7.8, 0.5, 3.5, 0.2),
        liquid=Phase("Ferro derretido", (255, 170, 60), 7.0, 1.0, 3.0, 0.2),
        gas=_gas("Vapor de ferro", (210, 200, 190), 0.4),
    ),
    GLASS: Material(
        "Vidro", **_SILICA,
        solid=Phase("Vidro", (170, 230, 220), 2.5, 0.6, 1.9, 0.02),
        liquid=Phase("Vidro derretido", (255, 190, 90), 2.3, 0.5, 2.3, 0.1),
        gas=_gas("Vapor de vidro", (230, 230, 220), 0.2),
    ),
    # ---- matéria orgânica e carbono -------------------------------------
    # Sementes e plantas não derretem: acima de ~600 K viram carvão (ver
    # World.react). Sementes afundam na água (e ficam dormentes); plantas não
    # se movem sozinhas (velocidade 0) e são mais densas que a água, então
    # continuam no lugar se forem alagadas.
    SEED: Material(
        "Semente", **_CARBON, powder=True,
        solid=Phase("Semente", (165, 130, 70), 1.2, 1.0, 1.5, 0.04),
        liquid=_CARBON_LIQUID,
        gas=_CARBON_VAPOR,
    ),
    PLANT: Material(
        "Planta", **_CARBON,
        solid=Phase("Planta", (70, 175, 65), 1.1, 0.0, 1.5, 0.04),
        liquid=_CARBON_LIQUID,
        gas=_CARBON_VAPOR,
    ),
    OIL: Material(
        "Petróleo", melt=230, boil=620, latent_fusion=150.0, latent_vapor=300.0,
        pressure_boil=0.03,
        solid=Phase("Petróleo congelado", (70, 55, 35), 0.9, 0.6, 1.6, 0.04),
        liquid=Phase("Petróleo", (30, 24, 18), 0.85, 0.8, 1.8, 0.05),  # boia na água
        gas=_gas("Vapor de petróleo", (115, 105, 85), 0.05),
    ),
    COAL: Material(
        "Carvão", **_CARBON,
        solid=Phase("Carvão", (38, 38, 40), 1.35, 0.6, 1.3, 0.04),
        liquid=_CARBON_LIQUID,
        gas=_CARBON_VAPOR,
    ),
    GRAPHITE: Material(
        "Grafite", **_CARBON,
        solid=Phase("Grafite", (85, 88, 100), 2.2, 0.6, 1.6, 0.2),  # bom condutor
        liquid=_CARBON_LIQUID,
        gas=_CARBON_VAPOR,
    ),
    DIAMOND: Material(
        "Diamante", **_CARBON,
        solid=Phase("Diamante", (190, 240, 255), 3.5, 0.6, 1.8, 0.24),  # ótimo condutor
        liquid=_CARBON_LIQUID,
        gas=_CARBON_VAPOR,
    ),
    # Produto da combustão. Na pressão da superfície o gelo seco passa direto a
    # gás (sublima) a ~195 K; aqui há uma faixa líquida mínima. Mais pesado que
    # o ar, ele se acumula embaixo, e não alimenta o fogo.
    CO2: Material(
        "Gás carbônico", melt=194, boil=195, latent_fusion=200.0, latent_vapor=370.0,
        powder=True,
        solid=Phase("Gelo seco", (230, 235, 240), 1.56, 0.8, 1.2, 0.05),
        liquid=Phase("CO₂ líquido", (215, 220, 230), 1.1, 1.5, 1.6, 0.05),
        gas=_gas("Gás carbônico", (80, 74, 72), 0.09),
    ),
}

# ---- combustão ------------------------------------------------------------------
# Combustíveis: temperatura de ignição (K) e o que a queima produz. Só queimam
# com oxigênio por perto (ver World._burn).
IGNITION = {
    PLANT: 520.0, SEED: 520.0,      # madeira: ~250 °C
    OIL: 480.0,                     # petróleo e seu vapor
    COAL: 700.0,
    GRAPHITE: 1000.0, DIAMOND: 1000.0,  # carbono puro só queima bem quente
}
BURN_PRODUCTS = {
    PLANT: (CO2, WATER), SEED: (CO2, WATER), OIL: (CO2, WATER),
    COAL: (CO2,), GRAPHITE: (CO2,), DIAMOND: (CO2,),
}

# ---- tabelas indexadas por [material] ou [material, estado] ------------------
N_MATERIALS = max(MATERIALS) + 1
DENSITY = np.zeros((N_MATERIALS, 3))
COLOR = np.zeros((N_MATERIALS, 3, 3), dtype=np.uint8)
HEAT_CAPACITY = np.ones((N_MATERIALS, 3))
DIFFUSIVITY = np.zeros((N_MATERIALS, 3))
SPEED = np.zeros((N_MATERIALS, 3))
EMISSIVITY = np.ones((N_MATERIALS, 3))
# Sólido rígido: não escorre e não é atravessado por pós (só por líquidos).
RIGID = np.zeros((N_MATERIALS, 3), dtype=bool)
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
        SPEED[_id, _s] = _p.speed
        EMISSIVITY[_id, _s] = _p.emissivity
    RIGID[_id, SOLID] = not _m.powder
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
    cl = HEAT_CAPACITY[mat, LIQUID]
    # Soma de trechos, sem ramificações (mais rápido que np.select):
    #   sólido até a fusão + líquido até a ebulição + gás acima dela.
    # Nos patamares de fusão e ebulição os trechos ficam parados.
    solid = np.minimum(energy / HEAT_CAPACITY[mat, SOLID], tm)
    liquid = np.clip(energy - eme, 0.0, ebs - eme) / cl
    gas = np.maximum(energy - ebe, 0.0) / HEAT_CAPACITY[mat, GAS]
    return solid + liquid + gas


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


def natural_states(mat, temp, melt=None, boil=None):
    """Estado "natural" de cada célula na sua temperatura (vetorizado).

    `melt` e `boil` permitem pontos de fusão/ebulição por célula (subidos pela
    pressão); sem eles valem os da superfície.
    """
    tm = MELT[mat] if melt is None else melt
    tb = BOIL[mat] if boil is None else boil
    return np.where(temp < tm, SOLID, np.where(temp < tb, LIQUID, GAS)).astype(np.uint8)


def energies_for(mat, temp, state, melt=None, boil=None):
    """Energia térmica de cada célula com essa temperatura e estado (vetorizado)."""
    tm, tb, _, eme, _, ebe = _thresholds(mat, melt, boil)
    solid = HEAT_CAPACITY[mat, SOLID] * np.minimum(temp, tm)
    liquid = eme + HEAT_CAPACITY[mat, LIQUID] * np.clip(temp - tm, 0.0, tb - tm)
    gas = ebe + HEAT_CAPACITY[mat, GAS] * np.maximum(temp - tb, 0.0)
    return np.where(state == SOLID, solid, np.where(state == LIQUID, liquid, gas))
