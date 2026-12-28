# Atom Attracting Game

Uma simulação em grade 2D, no estilo Falling Sand, em que **cada partícula atrai todas as outras**. Em vez de cair "para baixo", a matéria se junta em planetas redondos: o que é mais denso vai para o núcleo, e líquidos e gases formam oceanos e atmosferas. Todo material tem três estados (sólido, líquido e gasoso), com temperaturas em kelvin baseadas nos valores reais, calor latente e um balanço de calor que deixa planetas grandes com núcleo quente e superfície fria. Só planetas grandes o bastante seguram uma atmosfera, sementes viram plantas, plantas enterradas viram petróleo, carvão, grafite e diamante, e combustíveis pegam fogo quando há ar.

| Materiais | Temperatura (`T`) |
| --------- | ----------------- |
| ![Planeta de exemplo em camadas: núcleo interno sólido, núcleo externo líquido, manto, crosta com continentes e florestas, oceano e atmosfera](screenshots/planet.png) | ![O mesmo planeta na visão de temperatura: núcleo a milhares de kelvin, superfície e atmosfera frias](screenshots/planet-temperature.png) |

O planeta de exemplo (tecla `P` no jogo), parecido com os diagramas das camadas da Terra: núcleo interno de ferro sólido, núcleo externo de ferro líquido, manto de basalto, crosta com continentes, florestas, deserto e lago, oceano de água salgada, uma ilha vulcânica e a atmosfera de nitrogênio e oxigênio, com um pouco de gás carbônico. Lá dentro há carvão, grafite, um bolsão de petróleo e diamantes no fundo do manto. O espaço está a 260 K, fazendo o papel de um Sol.

## Como rodar

```bash
pip install -r requirements.txt
python main.py
```

## Controles

| Tecla / mouse | Ação |
|---|---|
| Clique na paleta | Escolhe o elemento (a paleta fica na barra inferior) |
| `1` – `9`, `0` | Os 10 primeiros elementos: Areia, Terra, Água, Água salgada, Sal, Basalto, Obsidiana, Vidro, Ferro, Ar |
| `Tab` / `Shift+Tab` | Próximo / anterior elemento (inclui Nitrogênio, Oxigênio, Gás carbônico, Semente, Planta, Petróleo, Carvão, Grafite e Diamante) |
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
| `P` | Carrega o planeta de exemplo |

O **Ar** da paleta não é um material: é um pincel que pinta a mistura real de nitrogênio (78%) e oxigênio (21%).

A temperatura do pincel define o estado em que o elemento nasce: água a 250 K vira gelo, basalto a 1600 K vira lava, e assim por diante. A cor de cada elemento na paleta é a do estado em que ele vai nascer. A barra inferior também mostra, para a célula sob o cursor, o material, o estado, a temperatura (K e °C), o ponto de fusão já ajustado pela pressão e a profundidade, além da temperatura do espaço.

A grade tem 360 × 270 células, desenhadas com 3 px cada. Em telas onde a janela não caberia, ela abre menor e o jogo se ajusta a ela.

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
| Sal | 1074 K | 1738 K | Pó. **Dissolve em água doce**: os dois viram água salgada. |
| Água salgada | 252 K | 375 K | Congela abaixo da água doce. **Ao ferver, se separa em vapor e sal.** |
| Nitrogênio | 63 K | 77 K | ~78% do ar. Inerte: não queima nem alimenta o fogo. |
| Oxigênio | 54 K | 90 K | ~21% do ar. É o que o fogo consome. Líquido, é azul-claro, como o real. |
| Semente | — | — | Pó. Germina na terra ou na areia (ver abaixo); na água afunda e fica dormente. |
| Planta | — | — | Presa ao chão, não se move; solta, cai. Mais densa que a água: alagada, fica no lugar. |
| Petróleo | 230 K | 620 K | Líquido leve: boia na água e sobe por areia e terra. |
| Carvão, Grafite, Diamante | — | — | Carbono: só derrete perto de 3.900 K. O grafite e o diamante conduzem muito bem o calor. |
| Gás carbônico | 194 K | 195 K | Produto da combustão. Mais pesado que o ar, se acumula embaixo, e não alimenta o fogo. Abaixo de ~195 K vira gelo seco. |

Matéria orgânica não derrete: coberta e sem ar, acima de 600 K, planta e semente viram carvão (pirólise); com ar, pegam fogo.

**Lava que esfria devagar vira basalto; lava que esfria rápido vira obsidiana.** É o que acontece na natureza: a obsidiana se forma quando a lava esfria rápido demais para cristalizar. No jogo, "rápido" é perder mais de `QUENCH_RATE` J num tick, o que acontece quando a lava toca água, fica exposta ao vácuo ou recebe a ferramenta de esfriar. A lava que esfria aos poucos no fundo do planeta vira basalto. Vale para qualquer lava, venha ela de basalto, obsidiana ou terra derretidos.

A capacidade térmica e o calor latente da água são os reais. Os das rochas e metais têm a ordem de grandeza real, mas o calor latente de vaporização deles foi reduzido para dar para fervê-los no jogo.

Sólidos rígidos andam na direção da força e só às vezes tombam pelas diagonais. Sólidos em pó escorregam sempre. Líquidos escorrem para os lados. Gases se agitam em direções aleatórias. O mais denso afunda no menos denso, trocando de lugar com ele, com duas exceções para sólidos rígidos:

- **Só líquidos atravessam sólidos rígidos.** Terra jogada sobre uma planta a enterra, em vez de afundar através dela; a água continua fazendo o gelo boiar, e rochas continuam afundando em areia e terra.
- **Camadas de rocha se sustentam como um arco.** Um sólido rígido apoiado dos dois lados por outros sólidos rígidos (ou pela borda do mundo) não afunda no que está embaixo, e um sólido rígido assentado sobre rocha não tomba de lado. Assim uma rocha de capeamento prende um bolsão de petróleo. Uma pedra ou um bloco solto continua afundando: as células da beirada não têm apoio, descem, e o bloco se desfaz pelas bordas.

### Vida e fósseis

- **Sementes** pousadas na terra ou na areia germinam se tiverem céu livre acima (vácuo ou ar) e temperatura amena (275–320 K). Na terra viram plantas de até 14 células, que crescem para cima, às vezes tortas e com galhos; na areia, plantas pequenas, de 2 a 4. Debaixo d'água ficam dormentes.
- **Plantas se apoiam no chão.** Uma planta fica presa se encosta num sólido que não é planta, ou numa planta presa: a árvore se sustenta pelo pé do tronco, e o galho pela árvore. Se perder essa ligação (por exemplo, se a terra embaixo for apagada), ela cai como um sólido.
- **Planta enterrada** (com pelo menos 3 camadas por cima) vira **petróleo** se estiver morna (320–450 K) e **carvão** se estiver mais quente.
- **Carvão** enterrado acima de 1.000 K vira **grafite**.
- **Carvão ou grafite** muito fundo (15 camadas) e quente (1.200 K) vira **diamante**. Diamante raso e quente demais (1.900 K) volta a ser grafite, como na natureza.

As transformações levam alguns segundos: cada uma tem uma chance pequena por tick.

### Fogo

O fogo não é um elemento: é a **combustão** de materiais inflamáveis quando passam da temperatura de ignição e há **oxigênio** por perto (a até 3 células: a atmosfera é feita de partículas espalhadas, cada uma representando o gás em volta dela). Nitrogênio e gás carbônico não alimentam o fogo.

| Combustível | Ignição | Vira |
|---|---|---|
| Planta, Semente | 520 K | gás carbônico ou vapor d'água |
| Petróleo (líquido ou vapor) | 480 K | gás carbônico ou vapor d'água |
| Carvão | 700 K | gás carbônico |
| Grafite, Diamante | 1.000 K | gás carbônico |

O combustível vira gás na temperatura de uma chama (~1.700 K), que brilha em laranja e amarelo, e **aquece os vizinhos**, que podem pegar fogo também. É assim que o incêndio corre por uma floresta contínua (o capim e as copas encostadas ligam as árvores), mas não pula vãos. Cada queima pode gastar uma partícula de oxigênio: num espaço fechado, o fogo se apaga quando o oxigênio acaba.

**Fotossíntese:** gás carbônico encostado numa planta viva vira oxigênio. O carbono não sai separado: como na fotossíntese real, vira o corpo da planta, que ganha crescimento. Isso fecha o ciclo: o fogo gasta planta e oxigênio e produz gás carbônico, e as plantas devolvem o oxigênio e crescem de novo. Para acender, use a ferramenta de esquentar (`E`) ou encoste lava.

### Atmosfera

O gás se agita com a temperatura e é puxado pela gravidade. Num planeta pequeno, a agitação vence, o gás se espalha e escapa pela borda do mundo; num planeta grande, a gravidade vence e a atmosfera fica. É a mesma ideia da fuga de Jeans, que explica por que a Lua não tem atmosfera e a Terra tem. O vapor d'água segue a mesma regra, então planetas pequenos também perdem a água que evapora.

Gases quase não irradiam calor, e a superfície irradia através deles: a atmosfera não congela exposta ao espaço.

O ar é uma mistura de **nitrogênio** (~78%) e **oxigênio** (~21%). O oxigênio é ~14% mais denso, mas, como na atmosfera real, a turbulência mantém os dois misturados: na agitação, um gás pode trocar de lugar com outro (`GAS_MIX`), e gases só se separam por densidade se a diferença passar de 20% (`GAS_STRATIFY`). O gás carbônico, ~50% mais denso, tende a descer quando o ar está parado, mas a agitação também o mistura.

### Ilhas

O manto de basalto pode ter relevo (os sólidos rígidos não escorrem até ficar planos, só tombam até ~45°). Se o oceano não cobre tudo, as partes altas viram continentes e ilhas.

### O planeta de exemplo

`planets.py` monta o planeta da imagem do topo. O núcleo começa a uma temperatura só, e é a pressão que decide onde o ferro fica sólido: o resultado é um núcleo interno sólido e um externo líquido. A temperatura inicial de cada célula leva em conta a pressão, então o planeta já nasce em equilíbrio: ele não derrete nem congela de repente no primeiro tick.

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
- **Calor radioativo:** rochas geram um pouco de calor o tempo todo, como o urânio, o tório e o potássio da crosta terrestre. Como na Terra, ele repõe menos da metade do calor que o planeta perde: os planetas esfriam devagar, e os pequenos esfriam primeiro. No planeta de exemplo, o núcleo externo leva ~45 minutos de jogo para solidificar.
- **Rocha é isolante:** a rocha sólida conduz muito pouco calor (no jogo, o ferro conduz ~16x melhor; na vida real, ~40x). Areia seca e terra também são isolantes.
- **Convecção:** a lava conduz calor muito mais rápido que a rocha sólida, imitando a circulação da rocha derretida. Isso regula o interior perto do ponto de fusão: quando ele derrete, o calor sobe mais rápido e a lava volta a solidificar.
- **Calor da queda:** a energia potencial de quem cai vira calor, e quem sobe esfria. Uma nuvem de poeira que desaba forma um planeta quente.
- **Pressão:** quanto mais fundo (camadas de matéria até o vácuo), mais altos os pontos de fusão e ebulição. Como na Terra, a fusão da rocha sobe mais rápido com a pressão (3% por camada) que a do ferro (1,2%). Por isso um núcleo de ferro quente fica líquido por fora e sólido no centro, sob um manto sólido, como o núcleo interno e o externo da Terra. A água do fundo do oceano ferve acima de 373 K.

Num planeta grande, o resultado é um equilíbrio: núcleo de ferro quente mas sólido e manto quente que só derrete onde há calor de sobra. A lava, menos densa, sobe como na vida real (é assim que nascem os vulcões), mas esfria e solidifica perto da superfície.

A temperatura do espaço começa em 3 K, como no espaço real, e pode ser ajustada com `[` e `]`. Ela faz o papel de um Sol: com 3 K a superfície dos planetas congela; com ~260 K (perto da temperatura de equilíbrio da Terra iluminada pelo Sol) os oceanos ficam líquidos e as plantas crescem.

### Desempenho

A parte cara da simulação é o laço em Python que move as partículas uma a uma. O que o deixa rápido:

- **Pula partículas presas.** A cada tick o jogo calcula de uma vez, com NumPy, quais partículas não têm nenhum vizinho vazio ou atravessável numa direção para onde poderiam ir. Essas partículas são puladas: no interior de um planeta, isso vale para quase todas. Quando uma partícula sai do lugar, as vizinhas são "acordadas" no mesmo tick, para que um bloco caindo continue caindo inteiro. Dá para desligar com `SKIP_STUCK = False` (há testes que comparam os dois modos).
- **Estruturas nativas do Python no laço.** A grade ganha uma borda de "parede" e é achatada (cada célula vira um índice), material e estado ficam em `bytearray`, e energia e temperatura não são trocadas a cada passo: o laço só registra de onde veio cada célula, e no fim os arrays são reordenados de uma vez com NumPy.
- **Só onde há matéria.** Gravidade, pressão, calor e estados só fazem conta no retângulo que contém a matéria densa. O gás rarefeito longe dos planetas sente a gravidade pela aproximação de monopolo (o planeta inteiro como um ponto no centro de massa) e mantém a temperatura que tinha. Com isso, o custo acompanha o tamanho dos planetas, não o da grade.
- **O que muda devagar não é recalculado todo tick.** A gravidade é recalculada a cada 3 ticks e a pressão a cada 4. Cada partícula lembra onde estava quando o campo foi calculado e desconta a própria atração daquele lugar, para não ser puxada de volta pela própria "sombra".
- **Parte do gás por tick.** A cada tick, só 35% das partículas de gás (sorteadas) se movem. A forma da atmosfera não depende da velocidade, só da disputa entre agitação e gravidade.

Para medir, há um benchmark com quatro cenários (planeta equilibrado, nuvem de poeira desabando, planeta grande e o planeta de exemplo):

```bash
python scripts/benchmark.py
```

O custo cresce com o número de partículas. Os casos mais pesados são o planeta de exemplo (~30 mil partículas; o tamanho dele é `EARTH_SIZE` em `planets.py`) e uma nuvem de poeira espalhada pela tela inteira, com milhares de partículas caindo ao mesmo tempo.

Os parâmetros ficam no topo de `simulation.py` (gravidade, calor, gás, química e biologia) e em `particles.py` (materiais, incluindo calor radioativo e efeito da pressão de cada um).

## Testes

```bash
python -m pytest tests
```

## Capturas de tela

As imagens do topo são geradas por um script, sem abrir janela:

```bash
python scripts/screenshot.py screenshots 300 1 terra
```

Os planetas disponíveis estão em `planets.py`: `terra` (o de exemplo), `normal` e `grande`.
