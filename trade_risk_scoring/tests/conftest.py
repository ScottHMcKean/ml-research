"""Make the demo's modules importable without installing anything.

trade_risk/ (notebook package), app/ (self-contained app) and loadtest/ each run
from their own directory in production, so tests put all three on sys.path.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for sub in ("", "app", "loadtest"):
    p = str(ROOT / sub) if sub else str(ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

# app.py reads AZURE_HOST at import time.
os.environ.setdefault("AZURE_HOST", "https://example.invalid")
