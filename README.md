# atom-attracting-game
It's like the Falling Sand Game, but the earth isn't flat.

Uma simulação em grade 2D, no estilo Falling Sand, em que **cada partícula atrai todas as outras**. Em vez de cair "para baixo", a matéria se junta em planetas redondos, com os materiais mais densos indo para o núcleo.

## Como rodar

```bash
pip install -r requirements.txt
python main.py
```

## Controles

| Tecla / mouse | Ação |
|---|---|
| `1` `2` `3` | Areia, Água, Pedra |
| `4` `5` | Esquentar / esfriar partículas |
| Botão esquerdo | Usa a ferramenta selecionada |
| Botão direito | Apaga |
| Roda do mouse | Tamanho do pincel |
| `T` | Alterna a visão de temperatura |
| `Espaço` | Pausa |
| `C` | Limpa a tela |

O círculo vermelho marca o centro de massa.

## Como funciona

A força sobre a partícula `i` é a soma dos vetores que apontam dela para todas as outras:

```
F_i = Σ_{j≠i} (p_j - p_i) = (S - p_i) - (n - 1)·p_i
```

`S` é a soma das posições de todas as partículas. Exemplo: partículas em (0,0), (2,3), (1,4) e (-5,-4); a força na primeira é `(2+1-5, 3+4-4) = (-2, 3)`.

- Como `S` é calculado uma vez por tick, o custo é **O(n)** em vez de O(n²).
- A força define só a **direção**. A **velocidade** (células por tick) vem do tipo da partícula e muda com a **temperatura** (um `int` por partícula).
- A direção é convertida para uma das 8 vizinhanças da grade por sorteio ponderado entre as duas mais próximas. Assim os aglomerados ficam redondos, e não octogonais.
- Se o caminho está bloqueado, a partícula tenta as diagonais. Líquidos também escorrem para os lados. Partículas mais densas trocam de lugar com as menos densas e afundam.

## Testes

```bash
python -m pytest tests
```
