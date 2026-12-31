# Atom Attracting Game

A 2D grid simulation, in the Falling Sand style, where **every particle attracts all the others**. Instead of falling "down", matter gathers into round planets: denser stuff goes to the core, and liquids and gases form oceans and atmospheres. Every material has three states (solid, liquid and gas), with temperatures in kelvin based on real values, latent heat and a heat balance that leaves large planets with a hot core and a cold surface. Only planets that are large enough hold an atmosphere, seeds grow into plants, buried plants turn into oil, coal, graphite and diamond, and fuels catch fire when there is air.

| Materials | Temperature (`T`) |
| --------- | ----------------- |
| ![Sample planet in layers: solid inner core, liquid outer core, mantle, crust with continents and forests, ocean and atmosphere](screenshots/planet.png) | ![The same planet in the temperature view: core at thousands of kelvin, cold surface and atmosphere](screenshots/planet-temperature.png) |

The sample planet (`P` key in the game), resembling the diagrams of Earth's layers: solid iron inner core, liquid iron outer core, basalt mantle, crust with continents, forests, a desert and a lake, a saltwater ocean, a volcanic island and the nitrogen and oxygen atmosphere, with a little carbon dioxide. Inside there are coal, graphite, an oil pocket and diamonds at the bottom of the mantle. Space is at 260 K, playing the role of a Sun.

## Running

```bash
pip install -r requirements.txt
python main.py
```

`python main.py <seed>` opens the game of a seed; the window's title shows it. The seed draws every random choice of the simulation, so the same seed and the same strokes give the same world. The strokes themselves are not recorded.

## Releases

Publishing a release on GitHub builds the game for Windows, macOS and Linux and attaches a zip for each to it (`.github/workflows/release.yml`). Each zip holds the whole game in a single executable, made by PyInstaller, which builds only for the system it runs on; zipped, it keeps its permission to run on Linux and the links inside the app on macOS. The executables are not signed: Windows and macOS warn the first time one is opened. Only the Linux build has been run so far; the Windows and macOS builds and uploading the zips to itch.io or Steam have not been tried. To build one for the system you are on:

```bash
pip install -r requirements.txt -r requirements-build.txt
python scripts/build.py <version>
```

## Controls

| Key / mouse | Action |
|---|---|
| Click on the palette | Picks the element (the palette is in the bottom bar) |
| `1` – `9`, `0` | The first 10 elements: Sand, Dirt, Water, Salt water, Salt, Basalt, Obsidian, Glass, Iron, Air |
| `Tab` / `Shift+Tab` | Next / previous element (includes Nitrogen, Oxygen, Carbon dioxide, Seed, Plant, Oil, Coal, Graphite and Diamond) |
| `Q` / `E` | Tools to cool / heat particles (`Shift` = 5x faster) |
| `↑` / `↓` | Brush temperature: how many K elements are painted at (50 K per press, `Shift` = 500 K) |
| `R` | Resets the brush temperature to 293 K (20 °C) |
| `[` / `]` | Lowers / raises the temperature of space (10 K per press) |
| Left button | Uses the selected tool |
| Right button | Erases |
| Mouse wheel | Brush size |
| `T` | Toggles the temperature view |
| `Space` | Pauses |
| `C` | Clears the screen |
| `P` | Loads the sample planet |

The palette's **Air** is not a material: it is a brush that paints the real mixture of nitrogen (78%) and oxygen (21%).

The brush temperature sets the state the element is created in: water at 250 K becomes ice, basalt at 1600 K becomes lava, and so on. The color of each element in the palette is that of the state it will be created in. The bottom bar also shows, for the cell under the cursor, the material, the state, the temperature (K and °C), the melting point already adjusted for pressure and the depth, as well as the temperature of space.

The grid has 360 × 270 cells, drawn at 3 px each. On screens where the window would not fit, it opens smaller and the game scales to it.

## Materials

All temperatures are in **kelvin** and follow the real values.

| Material | Melting | Boiling | Notes |
|---|---|---|---|
| Sand (quartz) | 1986 K | 2503 K | Powdery solid (it slides). **Molten sand that cools becomes glass.** |
| Water | 273 K | 373 K | Ice is less dense than water and floats. |
| Dirt | 1473 K | 2773 K | Powdery solid, light. Becomes lava when molten. |
| Basalt | 1473 K | 2773 K | The rock of the planets. Liquid basalt is lava. |
| Obsidian | 1473 K | 2773 K | Volcanic glass, less dense than basalt. Becomes lava when molten. |
| Iron | 1811 K | 3134 K | Very dense (goes to the core) and a great heat conductor. |
| Glass (silica) | 1986 K | 2503 K | |
| Salt | 1074 K | 1738 K | Powder. **Dissolves in fresh water**: both become salt water. |
| Salt water | 252 K | 375 K | Freezes below fresh water. **When it boils, it separates into steam and salt.** |
| Nitrogen | 63 K | 77 K | ~78% of the air. Inert: it neither burns nor feeds fire. |
| Oxygen | 54 K | 90 K | ~21% of the air. It is what fire consumes. When liquid, it is light blue, like the real one. |
| Seed | — | — | Powder. Germinates on dirt or sand (see below); in water it sinks and stays dormant. |
| Plant | — | — | Attached to the ground, it does not move; when loose, it falls. Denser than water: when flooded, it stays in place. |
| Oil | 230 K | 620 K | Light liquid: floats on water and rises through sand and dirt. |
| Coal, Graphite, Diamond | — | — | Carbon: only melts near 3,900 K. Graphite and diamond conduct heat very well. |
| Carbon dioxide | 194 K | 195 K | Product of combustion. Heavier than air, it accumulates at the bottom, and does not feed fire. Below ~195 K it becomes dry ice. |

Organic matter does not melt: covered and without air, above 600 K, plants and seeds turn into coal (pyrolysis); with air, they catch fire.

**Lava that cools slowly becomes basalt; lava that cools fast becomes obsidian.** This is what happens in nature: obsidian forms when lava cools too fast to crystallize. In the game, "fast" means losing more than `QUENCH_RATE` J in one tick, which happens when lava touches water, is exposed to the vacuum or gets the cooling tool. Lava that cools gradually deep inside the planet becomes basalt. This applies to any lava, whether it comes from molten basalt, obsidian or dirt.

The heat capacity and latent heat of water are the real ones. Those of rocks and metals have the real order of magnitude, but their latent heat of vaporization was reduced so that they can be boiled in the game.

Rigid solids move in the direction of the force and only sometimes topple diagonally. Powdery solids always slide. Liquids flow sideways. Gases are agitated in random directions. Denser matter sinks into less dense matter, swapping places with it, with two exceptions for rigid solids:

- **Only liquids pass through rigid solids.** Dirt thrown on a plant buries it instead of sinking through it; water still makes ice float, and rocks still sink in sand and dirt.
- **Rock layers hold themselves up like an arch.** A rigid solid supported on both sides by other rigid solids (or by the edge of the world) does not sink into what is below it, and a rigid solid resting on rock does not topple sideways. This is how a caprock traps an oil pocket. A loose rock or block still sinks: the cells at its edge have no support, go down, and the block crumbles from the edges.

### Life and fossils

- **Seeds** resting on dirt or sand germinate if they have open sky above (vacuum or air) and a mild temperature (275–320 K). On dirt they become plants of up to 14 cells, which grow upwards, sometimes crooked and with branches; on sand, small plants, 2 to 4 cells. Underwater they stay dormant.
- **Plants are held up by the ground.** A plant is anchored if it touches a solid that is not a plant, or an anchored plant: the tree is held up by the foot of its trunk, and the branch by the tree. If it loses that connection (for example, if the dirt below is erased), it falls like a solid.
- **A buried plant** (with at least 3 layers above it) turns into **oil** if it is warm (320–450 K) and into **coal** if it is hotter.
- **Coal** buried above 1,000 K turns into **graphite**.
- **Coal or graphite** that is very deep (15 layers) and hot (1,200 K) turns into **diamond**. Shallow, overheated diamond (1,900 K) goes back to graphite, as in nature.

The transformations take a few seconds: each one has a small chance per tick.

### Fire

Fire is not an element: it is the **combustion** of flammable materials when they go above their ignition temperature and there is **oxygen** nearby (within 3 cells: the atmosphere is made of scattered particles, each representing the gas around it). Nitrogen and carbon dioxide do not feed fire.

| Fuel | Ignition | Becomes |
|---|---|---|
| Plant, Seed | 520 K | carbon dioxide or water vapor |
| Oil (liquid or vapor) | 480 K | carbon dioxide or water vapor |
| Coal | 700 K | carbon dioxide |
| Graphite, Diamond | 1,000 K | carbon dioxide |

The fuel becomes gas at the temperature of a flame (~1,700 K), which glows orange and yellow, and **heats its neighbors**, which may catch fire too. This is how a fire runs through a continuous forest (the grass and touching crowns connect the trees), but does not jump gaps. Each burn may use up one oxygen particle: in a closed space, the fire goes out when the oxygen runs out.

**Photosynthesis:** carbon dioxide touching a living plant turns into oxygen. The carbon does not come out separately: as in real photosynthesis, it becomes the body of the plant, which gains growth. This closes the cycle: fire uses up plants and oxygen and produces carbon dioxide, and plants give the oxygen back and grow again. To start a fire, use the heating tool (`E`) or bring lava into contact.

### Atmosphere

Gas is agitated by temperature and pulled by gravity. On a small planet, agitation wins, and the gas spreads out and escapes through the edge of the world; on a large planet, gravity wins and the atmosphere stays. It is the same idea as Jeans escape, which explains why the Moon has no atmosphere and Earth does. Water vapor follows the same rule, so small planets also lose the water that evaporates.

Gases barely radiate heat, and the surface radiates through them: the atmosphere does not freeze when exposed to space.

Air is a mixture of **nitrogen** (~78%) and **oxygen** (~21%). Oxygen is ~14% denser but, as in the real atmosphere, turbulence keeps the two mixed: when agitated, a gas can swap places with another (`GAS_MIX`), and gases only separate by density if the difference exceeds 20% (`GAS_STRATIFY`). Carbon dioxide, ~50% denser, tends to descend when the air is still, but agitation mixes it too.

### Islands

The basalt mantle can have relief (rigid solids do not flow until flat, they only topple down to ~45°). If the ocean does not cover everything, the high parts become continents and islands.

### The sample planet

`src/planets.py` builds the planet in the image at the top. The core starts at a single temperature, and pressure decides where the iron is solid: the result is a solid inner core and a liquid outer one. The initial temperature of each cell takes pressure into account, so the planet is born in equilibrium: it does not suddenly melt or freeze on the first tick.

## How it works

### Gravity

The force on particle `i` is the sum of the pull of all the others, weaker with distance:

```
F_i = Σ_{j≠i} m_j · (p_j − p_i) / |p_j − p_i|^(FALLOFF+1)
```

That is, the magnitude is `m_j / r^FALLOFF`, in the direction of `j`. The mass is the density of the material in its current state.

- `FALLOFF = 1` (default) is the gravity of a 2D world. Distant clusters become separate planets.
- `FALLOFF = -1` reproduces the plain sum `Σ (p_j − p_i)` of the first prototype. It pulls everything towards the center of mass and forms a single planet.

Computing this pair by pair would cost O(n²). Since the sum is a convolution of the mass grid with a fixed kernel, it is done with an **FFT**. The result is exactly equal to the direct sum (there is a test that checks this). The FFT also gives the gravitational potential, used to move whatever is "deepest" first and to compute the heat of falling.

The force only sets the **direction**. The **speed** comes from the material and the state. Liquids get more fluid when they heat up and gases get more agitated.

### Heat

Each cell stores its **thermal energy**. The temperature and state are derived from it:

```
solid ── melting (T constant, absorbs L_f) ── liquid ── boiling (T constant, absorbs L_v) ── gas
```

- **Latent heat:** ice stays at 273 K while it melts and only becomes water after absorbing all the heat of fusion. Freezing goes the opposite way. That is why ice and water, or water and steam, coexist.
- **Heat capacity per material:** water heats up slowly and iron heats up fast.
- **Diffusion:** neighbors exchange heat. The vacuum does not conduct.
- **Radiation:** whatever touches the vacuum exchanges heat with space by the Stefan–Boltzmann law (∝ T⁴ − T_space⁴). Lava forms a crust quickly and ice barely loses heat.
- **Radioactive heat:** rocks generate a little heat all the time, like the uranium, thorium and potassium in Earth's crust. As on Earth, it replaces less than half of the heat the planet loses: planets cool slowly, and small ones cool first. On the sample planet, the outer core takes ~45 minutes of play to solidify.
- **Rock is an insulator:** solid rock conducts very little heat (in the game, iron conducts ~16x better; in real life, ~40x). Dry sand and dirt are insulators too.
- **Convection:** lava conducts heat much faster than solid rock, mimicking the circulation of molten rock. This regulates the interior near the melting point: when it melts, heat rises faster and the lava solidifies again.
- **Heat of falling:** the potential energy of whatever falls turns into heat, and whatever rises cools down. A collapsing dust cloud forms a hot planet.
- **Pressure:** the deeper (layers of matter up to the vacuum), the higher the melting and boiling points. As on Earth, the melting point of rock rises faster with pressure (3% per layer) than that of iron (1.2%). That is why a hot iron core is liquid on the outside and solid at the center, under a solid mantle, like Earth's inner and outer cores. Water at the bottom of the ocean boils above 373 K.

On a large planet, the result is an equilibrium: a hot but solid iron core and a hot mantle that only melts where there is heat to spare. Lava, being less dense, rises as in real life (this is how volcanoes are born), but cools and solidifies near the surface.

The temperature of space starts at 3 K, as in real space, and can be adjusted with `[` and `]`. It plays the role of a Sun: at 3 K the surface of planets freezes; at ~260 K (close to the equilibrium temperature of the Earth lit by the Sun) the oceans stay liquid and plants grow.

### Performance

The expensive part of the simulation is the Python loop that moves the particles one by one. What makes it fast:

- **It skips stuck particles.** Every tick the game computes all at once, with NumPy, which particles have no empty or passable neighbor in a direction they could go. These particles are skipped: inside a planet, that is almost all of them. When a particle moves away, its neighbors are "woken up" in the same tick, so that a falling block keeps falling as a whole. It can be turned off with `SKIP_STUCK = False` (there are tests comparing the two modes).
- **Native Python structures in the loop.** The grid gets a "wall" border and is flattened (each cell becomes an index), material and state live in `bytearray`, and energy and temperature are not swapped at every step: the loop only records where each cell came from, and at the end the arrays are reordered all at once with NumPy.
- **Only where there is matter.** Gravity, pressure, heat and states are only computed in the rectangle containing the dense matter. The rarefied gas far from the planets feels gravity through the monopole approximation (the whole planet as a point at the center of mass) and keeps the temperature it had. This way, the cost follows the size of the planets, not that of the grid.
- **What changes slowly is not recomputed every tick.** Gravity is recomputed every 3 ticks and pressure every 4. Each particle remembers where it was when the field was computed and subtracts its own pull at that place, so that it is not pulled back by its own "shadow".
- **Part of the gas per tick.** Every tick, only 35% of the gas particles (picked at random) move. The shape of the atmosphere does not depend on speed, only on the contest between agitation and gravity.

To measure it, there is a benchmark with four scenarios (balanced planet, collapsing dust cloud, big planet and the sample planet):

```bash
python scripts/benchmark.py
```

The cost grows with the number of particles. The heaviest cases are the sample planet (~30 thousand particles; its size is `EARTH_SIZE` in `src/planets.py`) and a dust cloud spread over the whole screen, with thousands of particles falling at the same time.

The parameters are at the top of `src/world.py` (gravity, heat, gas, chemistry and biology) and in `src/particles.py` (materials, including the radioactive heat and pressure effect of each one).

## Structure

The project follows the basic game template of [conventions](https://github.com/felipe-coletti/conventions/tree/main/docs/folder-structure/game), with one difference: the world advances one tick per frame, not a fixed number of ticks per second. A tick of the sample planet can take longer than a frame, and catching up would only make each frame slower. Either way the world doesn't depend on the length of a frame.

| Path | Holds |
| ---- | ----- |
| `src/world.py` | The rules, without pygame: gravity, heat, states, chemistry and biology. |
| `src/particles.py` | The materials and their properties. |
| `src/planets.py` | The ready-made planets. |
| `src/game.py` | The window, the loop, the tools and the drawing. |
| `src/settings.py` | The constants of the window and the tools. |
| `src/resources.py` | Where the assets are, also inside a built executable. |

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m unittest
ruff check
ruff format --check
```

## Screenshots

The images at the top are generated by a script, without opening a window:

```bash
python scripts/screenshot.py screenshots 300 1 earth
```

The available planets are in `src/planets.py`: `earth` (the sample one), `normal` and `big`.
