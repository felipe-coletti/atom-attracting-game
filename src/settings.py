TITLE = "Atom Attracting Game"

GRID_W, GRID_H = 360, 270
CELL = 3
PALETTE_COLS = 10  # elements per row in the palette of the bar
PALETTE_ROW_H = 18
TEXT_ROW_H = 14
HUD_H = 2 * PALETTE_ROW_H + 3 * TEXT_ROW_H + 10
CANVAS_SIZE = (GRID_W * CELL, GRID_H * CELL + HUD_H)  # the game is drawn at this size
SCREEN_FRACTION = 0.9  # the initial window takes up at most this much of the screen
FPS = 60
HEAT_RATE = 40  # kelvin per frame with the heating/cooling tool
SPACE_STEP = 10  # kelvin per press of [ or ]
PAINT_STEP = 50  # kelvin per press of the arrow keys (Shift: 10x)
MAX_PAINT_TEMP = 5000
SPACE_COLOR = (4, 4, 8)  # the void where the player creates celestial bodies
