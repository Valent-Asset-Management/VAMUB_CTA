"""Commodity universe traded by the UBS CTA 

Names match the labels used in the UBS reports. `root` is the Bloomberg generic
root (e.g. "CL" -> "CL1 Comdty"). LME metals use the 3M rolling forward.
Markets with published=False are not in the UBS reports: their roll timing,
ADV and liquidity factor are derived (scripts/derive_params.py), not fitted.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Instrument:
    name: str
    sector: str
    root: str | None  # generic future root; None for LME 3M forwards
    lme_ticker: str | None = None  # e.g. "LMCADS03 Comdty"
    lme_vol_ticker: str | None = None  # LME 3M future generic used for volume/OI
    published: bool = True  # appears in the UBS reports


ALL_MONTHS = "FGHJKMNQUVXZ"

# Contract months held by the rolled position (liquid cycle per market).
ROLL_CYCLE = {
    "CL": ALL_MONTHS, "CO": ALL_MONTHS, "XB": ALL_MONTHS, "HO": ALL_MONTHS,
    "QS": ALL_MONTHS, "NG": ALL_MONTHS,
    "GC": "GJMQZ", "SI": "HKNUZ", "PL": "FJNV", "PA": "HMUZ", "HG": "HKNUZ",
    "C ": "HKNUZ", "W ": "HKNUZ", "KW": "HKNUZ", "S ": "FHKNX", "BO": "FHKNZ",
    "SM": "FHKNZ", "SB": "HKNV", "CT": "HKNZ", "KC": "HKNUZ", "DF": "FHKNUX",
    "CC": "HKNUZ", "LC": "GJMQVZ", "FC": "FHJKQUVX", "LH": "GJMNQVZ",
    "JO": "FHKNUX", "QC": "HKNUZ", "O ": "HKNUZ", "RR": "FHKNUX", "QW": "HKQVZ",
}

# Full listed-month cycles, tested as alternatives during calibration.
FULL_CYCLE = {
    "S ": "FHKNQUX", "BO": "FHKNQUVZ", "SM": "FHKNQUVZ", "LH": "GJKMNQVZ", "CT": "HKNVZ",
    "GC": "GJMQVZ", "SI": "FHKNUZ", "C ": "HKNUZ", "W ": "HKNUZ", "KW": "HKNUZ",
}


UNIVERSE: list[Instrument] = [
    # Energy
    Instrument("Crude", "Energy", "CL"),
    Instrument("Brent", "Energy", "CO"),
    Instrument("Gasoline", "Energy", "XB"),
    Instrument("HeatingOil", "Energy", "HO"),
    Instrument("LowSulphurGasoil", "Energy", "QS"),
    Instrument("Natgas", "Energy", "NG"),
    # Precious
    Instrument("Gold", "Precious", "GC"),
    Instrument("Silver", "Precious", "SI"),
    Instrument("Platinum", "Precious", "PL"),
    Instrument("Palladium", "Precious", "PA"),
    # Industrial metals
    Instrument("Copper", "Industrials", "HG"),
    Instrument("LmeCopper", "Industrials", None, "LMCADS03 Comdty", "LP1 Comdty"),
    Instrument("Aluminum", "Industrials", None, "LMAHDS03 Comdty", "LA1 Comdty"),
    Instrument("Zinc", "Industrials", None, "LMZSDS03 Comdty", "LX1 Comdty"),
    Instrument("LmeLead", "Industrials", None, "LMPBDS03 Comdty", "LL1 Comdty"),
    Instrument("LmeTin", "Industrials", None, "LMSNDS03 Comdty", "LT1 Comdty"),
    Instrument("LmeNickel", "Industrials", None, "LMNIDS03 Comdty", "LN1 Comdty"),
    # Ags
    Instrument("Corn", "Ags", "C "),
    Instrument("Wheat", "Ags", "W "),
    Instrument("HeardRedWheat", "Ags", "KW"),
    Instrument("Soybean", "Ags", "S "),
    Instrument("SoybeanOil", "Ags", "BO"),
    Instrument("SoybeanMeal", "Ags", "SM"),
    Instrument("Sugar", "Ags", "SB"),
    Instrument("Cotton", "Ags", "CT"),
    Instrument("Coffee", "Ags", "KC"),
    Instrument("RobustaCoffee", "Ags", "DF"),
    Instrument("Cocoa", "Ags", "CC"),
    Instrument("OrangeJuice", "Ags", "JO", published=False),
    Instrument("LondonCocoa", "Ags", "QC", published=False),
    Instrument("Oats", "Ags", "O ", published=False),
    Instrument("RoughRice", "Ags", "RR", published=False),
    Instrument("WhiteSugar", "Ags", "QW", published=False),
    # Livestock
    Instrument("LiveCattle", "Livestock", "LC"),
    Instrument("CattleFeeder", "Livestock", "FC"),
    Instrument("LeanHogs", "Livestock", "LH"),
]

BY_NAME = {i.name: i for i in UNIVERSE}
NAMES = [i.name for i in UNIVERSE]
UBS_NAMES = [i.name for i in UNIVERSE if i.published]
DERIVED_NAMES = [i.name for i in UNIVERSE if not i.published]

# Monte Carlo and scenario seeds come from the market name; markets renamed after their
# results were stored keep their original seed name so the random draws stay the same.
SEED_NAMES = {"Aluminum": "Aluminium"}


def seed_name(name: str) -> str:
    return SEED_NAMES.get(name, name)
