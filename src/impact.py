"""Greenhouse-gas impact of recycling versus landfilling, from EPA WARM emission factors.

Factors are in MTCO2E per short ton of material (negative = emissions avoided).
Conversion: 1 short ton = 907.185 kg and 1 metric ton = 1000 kg, so
kg CO2e per kg of material = (MTCO2E per short ton) * 1000 / 907.185.
"""
from pathlib import Path

import pandas as pd

FACTORS_CSV = Path(__file__).resolve().parent.parent / "data" / "impact_factors.csv"
KG_PER_SHORT_TON = 907.185


def load_factors(path: Path = FACTORS_CSV) -> pd.DataFrame:
    return pd.read_csv(path).set_index("trashnet_class")


def per_kg(factor_mtco2e_per_short_ton: float) -> float:
    return factor_mtco2e_per_short_ton * 1000.0 / KG_PER_SHORT_TON


def estimate(material: str, mass_kg: float = 1.0, factors: pd.DataFrame = None) -> dict:
    """Emissions change from recycling instead of landfilling `mass_kg` of `material`.

    Returns None for classes without a factor (for example 'trash').
    """
    factors = load_factors() if factors is None else factors
    if material not in factors.index:
        return None
    row = factors.loc[material]
    recycle = per_kg(row["recycling_mtco2e_per_short_ton"]) * mass_kg
    landfill = per_kg(row["landfill_mtco2e_per_short_ton"]) * mass_kg
    return {
        "material": material,
        "waste_material": row["waste_material"],
        "mass_kg": mass_kg,
        "recycle_kg_co2e": round(recycle, 3),
        "landfill_kg_co2e": round(landfill, 3),
        "avoided_by_recycling_kg_co2e": round(landfill - recycle, 3),
        "source": row["source"],
    }
