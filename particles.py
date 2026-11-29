"""Tipos de partícula e suas propriedades."""
from dataclasses import dataclass

EMPTY = 0
SAND = 1
WATER = 2
STONE = 3

# Temperatura em que a partícula anda na velocidade base do tipo.
REFERENCE_TEMP = 20


@dataclass(frozen=True)
class ParticleType:
    name: str
    color: tuple[int, int, int]
    speed: float      # células por tick na temperatura de referência
    density: int      # mais denso afunda (troca de lugar) no menos denso
    liquid: bool      # líquidos também escorrem para os lados
    heat_factor: float  # quanto a temperatura altera a velocidade


TYPES: dict[int, ParticleType] = {
    SAND: ParticleType("Areia", (220, 190, 110), speed=1.0, density=3, liquid=False, heat_factor=0.5),
    WATER: ParticleType("Água", (60, 120, 230), speed=1.5, density=2, liquid=True, heat_factor=1.0),
    STONE: ParticleType("Pedra", (120, 120, 130), speed=0.4, density=5, liquid=False, heat_factor=0.2),
}


def speed_for(kind: int, temp: int) -> float:
    """Velocidade (células/tick) de uma partícula conforme o tipo e a temperatura.

    Cada 100 graus acima da referência somam `heat_factor` vezes a velocidade
    base; abaixo dela a partícula fica mais lenta (até 10% da base).
    """
    pt = TYPES[kind]
    scale = 1.0 + pt.heat_factor * (temp - REFERENCE_TEMP) / 100.0
    return pt.speed * max(0.1, min(scale, 4.0))
