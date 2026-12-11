"""Run-time settings from config.json. Not Jason.

include_metals : bool
    False hides the metals from the HTML report: all LME metals, COMEX copper,
    gold, silver, platinum and palladium.
    Their metrics are still calculated and stored in the database, but Neil dont need em.
UBS_BASIC_CTA : bool
    True runs the basic UBS replication report. False adds the Market detail
    section (price and exposure history, position ladder, forward scenarios, and other neat stuff
    cta/detail.py).
"""

import json
from pathlib import Path

from .universe import UNIVERSE

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {"include_metals": False, "UBS_BASIC_CTA": True}

# precious metals plus every industrial metal (COMEX copper and the LME markets)
METALS = tuple(i.name for i in UNIVERSE if i.sector in ("Precious", "Industrials") or i.root is None)


def load() -> dict:
    cfg = dict(DEFAULTS)
    f = ROOT / "config.json"
    if f.exists():
        cfg.update(json.loads(f.read_text(encoding="utf-8")))
    return cfg
