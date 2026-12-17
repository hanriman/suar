import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HJEPA_DIR = ROOT / "h_jepa"
for p in (str(ROOT), str(HJEPA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
