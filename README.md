# Atom Attracting Game

Uma simulação em grade 2D, no estilo Falling Sand, em que **cada partícula atrai todas as outras**. Em vez de cair "para baixo", a matéria se junta em planetas redondos: o que é mais denso vai para o núcleo, e líquidos e gases formam oceanos e atmosferas. Todo material tem três estados (sólido, líquido e gasoso), com temperaturas em kelvin baseadas nos valores reais, calor latente e um balanço de calor que deixa planetas grandes com núcleo quente e superfície fria.

| Materiais | Temperatura (`T`) |
| --------- | ----------------- |
| ![Planeta com núcleo de ferro, anel de lava, camadas de areia e terra e oceano com gelo e vapor](screenshots/planet.png) | ![O mesmo planeta na visão de temperatura: interior a milhares de kelvin e superfície fria](screenshots/planet-temperature.png) |

Um planeta quente: núcleo de ferro sólido no centro (a pressão sobe o ponto de fusão) e derretido na borda, anel de lava, uma camada de areia quente e outra de terra por cima (mais leve) e um oceano com água nos três estados: gelo e vapor na superfície gelada, líquida por baixo.

## Como rodar

```bash
pip install -r requirements.txt
python main.py
```

## Controles

| Tecla / mouse | Ação |
|---|---|
| `1` – `7` | Elementos: Areia, Terra, Água, Basalto, Obsidiana, Vidro, Ferro |
| `Q` / `E` | Ferramentas de esfriar / esquentar partículas (`Shift` = 5x mais rápido) |
| `↑` / `↓` | Temperatura do pincel: em quantos K os elementos são pintados (50 K por toque, `Shift` = 500 K) |
| `R` | Volta a temperatura do pincel para 293 K (20 °C) |
| `[` / `]` | Diminui / aumenta a temperatura do espaço (10 K por toque) |
| Botão esquerdo | Usa a ferramenta selecionada |
| Botão direito | Apaga |
| Roda do mouse | Tamanho do pincel |
| `T` | Alterna a visão de temperatura |
| `Espaço` | Pausa |
| `C` | Limpa a tela |

A temperatura do pincel define o estado em que o elemento nasce: água a 250 K vira gelo, basalto a 1600 K vira lava, e assim por diante. A barra inferior mostra a temperatura do pincel e o estado resultante. Ela também mostra, para a célula sob o cursor, o material, o estado, a temperatura (K e °C), o ponto de fusão já ajustado pela pressão e a profundidade, além da temperatura do espaço.

## Materiais

Todas as temperaturas estão em **kelvin** e seguem os valores reais.

| Material | Fusão | Ebulição | Observações |
|---|---|---|---|
| Areia (quartzo) | 1986 K | 2503 K | Sólido em pó (escorrega). **Areia derretida que esfria vira vidro.** |
| Água | 273 K | 373 K | O gelo é menos denso que a água e boia. |
| Terra | 1473 K | 2773 K | Sólido em pó, leve. Derretida vira lava. |
| Basalto | 1473 K | 2773 K | A rocha dos planetas. O basalto líquido é a lava. |
| Obsidiana | 1473 K | 2773 K | Vidro vulcânico, menos denso que o basalto. Derretida vira lava. |
| Ferro | 1811 K | 3134 K | Muito denso (vai para o núcleo) e ótimo condutor de calor. |
| Vidro (sílica) | 1986 K | 2503 K | |

**Lava que esfria devagar vira basalto; lava que esfria rápido vira obsidiana.** É o que acontece na natureza: a obsidiana se forma quando a lava esfria rápido demais para cristalizar. No jogo, "rápido" é perder mais de `QUENCH_RATE` J num tick, o que acontece quando a lava toca água, fica exposta ao vácuo ou recebe a ferramenta de esfriar. A lava que esfria aos poucos no fundo do planeta vira basalto. Vale para qualquer lava, venha ela de basalto, obsidiana ou terra derretidos.

A capacidade térmica e o calor latente da água são os reais. Os das rochas e metais têm a ordem de grandeza real, mas o calor latente de vaporização deles foi reduzido para dar para fervê-los no jogo.

Sólidos rígidos andam na direção da força e só às vezes tombam pelas diagonais. Sólidos em pó escorregam sempre. Líquidos escorrem para os lados. Gases se agitam em direções aleatórias. O mais denso afunda no menos denso, trocando de lugar com ele.

## Como funciona

### Gravidade

A força sobre a partícula `i` é a soma da atração de todas as outras, mais fraca com a distância:

```
F_i = Σ_{j≠i} m_j · (p_j − p_i) / |p_j − p_i|^(FALLOFF+1)
```

Ou seja, a intensidade é `m_j / r^FALLOFF`, na direção de `j`. A massa é a densidade do material no estado atual.

- `FALLOFF = 1` (padrão) é a gravidade de um mundo 2D. Aglomerados distantes viram planetas separados.
- `FALLOFF = -1` reproduz a soma simples `Σ (p_j − p_i)` do primeiro protótipo. Ela puxa tudo para o centro de massa e forma um único planeta.

Calcular par a par custaria O(n²). Como a soma é uma convolução da grade de massas com um núcleo fixo, ela é feita com **FFT**. O resultado é exatamente igual à soma direta (há um teste que confere isso). A FFT também dá o potencial gravitacional, usado para mover primeiro quem está mais "no fundo" e para calcular o calor da queda.

A força define só a **direção**. A **velocidade** vem do material e do estado. Líquidos ficam mais fluidos quando esquentam e gases ficam mais agitados.

### Calor

Cada célula guarda sua **energia térmica**. A temperatura e o estado saem dela:

```
sólido ── fusão (T parada, absorve L_f) ── líquido ── ebulição (T parada, absorve L_v) ── gás
```

- **Calor latente:** o gelo fica a 273 K enquanto derrete e só vira água depois de absorver todo o calor de fusão. O congelamento faz o caminho inverso. Por isso gelo e água, ou água e vapor, convivem.
- **Capacidade térmica por material:** a água esquenta devagar e o ferro esquenta rápido.
- **Difusão:** vizinhas trocam calor. O vácuo não conduz.
- **Irradiação:** quem toca o vácuo troca calor com o espaço pela lei de Stefan–Boltzmann (∝ T⁴ − T_espaço⁴). Lava forma crosta rápido e gelo quase não perde calor.
- **Calor radioativo:** rochas geram um pouco de calor o tempo todo, como o urânio, o tório e o potássio da crosta terrestre.
- **Calor da queda:** a energia potencial de quem cai vira calor, e quem sobe esfria. Uma nuvem de poeira que desaba forma um planeta quente.
- **Pressão:** quanto mais fundo (camadas de matéria até o vácuo), mais altos os pontos de fusão e ebulição. Por isso o núcleo de um planeta quente pode continuar sólido, como o núcleo interno da Terra, e a água do fundo do oceano ferve acima de 373 K.

Num planeta grande, o resultado é um equilíbrio: núcleo de ferro quente mas sólido, manto com um pouco de lava aparecendo e sumindo, e oceano com **água nos três estados ao mesmo tempo** (vapor perto das rochas quentes, oceano líquido e gelo por cima). A lava, menos densa, sobe como na vida real (é assim que nascem os vulcões), mas esfria e solidifica perto da superfície. Planetas pequenos viram bolas de gelo. A temperatura do espaço começa em 3 K, como no espaço real, e pode ser ajustada com `[` e `]`.

### Desempenho

A parte cara da simulação é o laço em Python que move as partículas uma a uma. Três coisas o deixam rápido:

- **Pula partículas presas.** A cada tick o jogo calcula de uma vez, com NumPy, quais partículas não têm nenhum vizinho vazio ou mais leve numa direção para onde poderiam ir. Essas partículas são puladas. No interior de um planeta isso vale para quase todas: num planeta equilibrado com ~6.600 partículas, só ~8% entram no laço. Quando uma partícula sai do lugar, as vizinhas são "acordadas" no mesmo tick, para que um bloco caindo continue caindo inteiro. Dá para desligar com `SKIP_STUCK = False` (há testes que comparam os dois modos).
- **Estruturas nativas do Python no laço.** A grade ganha uma borda de "parede" e é achatada (cada célula vira um índice), material e estado ficam em `bytearray`, e energia e temperatura não são trocadas a cada passo: o laço só registra de onde veio cada célula, e no fim os arrays são reordenados de uma vez com NumPy.
- **Menos trabalho na grade inteira.** A gravidade usa FFT em precisão simples, e pressão, calor e estados só fazem conta no retângulo que contém partículas.

Para medir, há um benchmark com três cenários (planeta equilibrado, nuvem de poeira desabando e planeta grande):

```bash
python scripts/benchmark.py
```

Os parâmetros ficam no topo de `simulation.py` (`FALLOFF`, `SPACE_TEMP`, `RADIATION`, `RADIOGENIC_SCALE`, `FALL_HEAT`, `QUENCH_RATE`, `GAS_RANDOMNESS`, `RIGID_SLIDE`, `SKIP_STUCK`) e em `particles.py` (materiais, incluindo calor radioativo e efeito da pressão de cada um).

## Testes

```bash
python -m pytest tests
```

## Capturas de tela

As imagens do topo são geradas por um script, sem abrir janela:

```bash
python scripts/screenshot.py
```
