# atom-attracting-game
It's like the Falling Sand Game, but the earth isn't flat.

Uma simulação em grade 2D, no estilo Falling Sand, em que **cada partícula atrai todas as outras**. Em vez de cair "para baixo", a matéria se junta em planetas redondos: o que é mais denso vai para o núcleo, e líquidos e gases formam oceanos e atmosferas. Todo material tem três estados (sólido, líquido e gasoso), definidos pela temperatura, e o calor se espalha entre partículas vizinhas.

## Como rodar

```bash
pip install -r requirements.txt
python main.py
```

## Controles

| Tecla / mouse | Ação |
|---|---|
| `1` – `7` | Areia, Água, Gelo, Pedra, Lava, Ferro, Vidro |
| `8` / `9` | Esquentar / esfriar partículas (`Shift` = 5x mais rápido) |
| Botão esquerdo | Usa a ferramenta selecionada |
| Botão direito | Apaga |
| Roda do mouse | Tamanho do pincel |
| `T` | Alterna a visão de temperatura |
| `Espaço` | Pausa |
| `C` | Limpa a tela |

A barra inferior mostra o material, o estado e a temperatura da célula sob o cursor.

## Materiais

| Material | Fusão | Ebulição | Observações |
|---|---|---|---|
| Areia | 1700 °C | 2230 °C | Sólido em pó (escorrega). **Areia derretida que esfria vira vidro.** |
| Água | 0 °C | 100 °C | O gelo é menos denso que a água e boia. |
| Pedra | 1200 °C | 2500 °C | A pedra líquida é a lava. |
| Ferro | 1538 °C | 2862 °C | Muito denso (vai para o núcleo) e bom condutor de calor. |
| Vidro | 1400 °C | 2230 °C | |

Sólidos rígidos só andam na direção da força. Sólidos em pó também escorregam pelas diagonais. Líquidos escorrem para os lados. Gases se agitam em direções aleatórias. O mais denso afunda no menos denso, trocando de lugar com ele.

## Como funciona

### Gravidade

A força sobre a partícula `i` é a soma da atração de todas as outras, mais fraca com a distância:

```
F_i = Σ_{j≠i} m_j · (p_j − p_i) / |p_j − p_i|^(FALLOFF+1)
```

Ou seja, a intensidade é `m_j / r^FALLOFF`, na direção de `j`. A massa é a densidade do material no estado atual.

- `FALLOFF = 1` (padrão) é a gravidade de um mundo 2D. Aglomerados distantes viram planetas separados.
- `FALLOFF = -1` reproduz a soma simples `Σ (p_j − p_i)` do primeiro protótipo. Ela puxa tudo para o centro de massa e forma um único planeta.

Calcular par a par custaria O(n²). Como a soma é uma convolução da grade de massas com um núcleo fixo, ela é feita com **FFT**. O resultado é exatamente igual à soma direta (há um teste que confere isso). A FFT também dá o potencial gravitacional, usado para mover primeiro quem está mais "no fundo".

A força define só a **direção**. A **velocidade** vem do material e do estado. Líquidos ficam mais fluidos quando esquentam e gases ficam mais agitados.

### Temperatura

- Cada partícula tem uma temperatura inteira.
- **Difusão:** vizinhas trocam calor de acordo com a condutividade do material. O vácuo não conduz.
- **Irradiação:** partículas expostas ao vácuo perdem calor lentamente, tendendo a 20 °C. Por isso a lava forma crosta e o vapor condensa.

Os parâmetros ficam no topo de `simulation.py` (`FALLOFF`, `RADIATION`, `GAS_RANDOMNESS`) e em `particles.py` (materiais).

## Testes

```bash
python -m pytest tests
```
