import argparse
import sys
from pathlib import Path

# Modules import each other from src/ (e.g. `from world import World`).
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

import pygame

from game import Game


def main():
    '''
    Opens the game and plays it.
    '''
    parser = argparse.ArgumentParser()
    parser.add_argument('seed', type=int, nargs='?', help='plays the game of this seed again; without it, one is drawn')
    seed = parser.parse_args().seed

    pygame.init()

    game = Game(seed)
    game.run()

    pygame.quit()


if __name__ == '__main__':
    main()
