'''
Where the game's own files are: the project folder, or, in an executable
built by scripts/build.py, the folder it unpacks them to.
'''

import sys
from pathlib import Path


ROOT = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent.parent))
ASSETS = ROOT / 'assets'
