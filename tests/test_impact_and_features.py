import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from features import extract  # noqa: E402
from impact import estimate, per_kg  # noqa: E402


def test_unit_conversion():
    assert round(per_kg(-1.0), 4) == round(-1000 / 907.185, 4)


def test_recycling_avoids_emissions_for_metal():
    r = estimate("metal", 2.0)
    assert r["avoided_by_recycling_kg_co2e"] > 0
    assert r["mass_kg"] == 2.0


def test_trash_has_no_factor():
    assert estimate("trash") is None


def test_mass_scales_linearly():
    a, b = estimate("glass", 1.0), estimate("glass", 3.0)
    assert abs(b["avoided_by_recycling_kg_co2e"] - 3 * a["avoided_by_recycling_kg_co2e"]) < 0.01


def test_feature_vector_is_stable_size():
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (60, 80, 3), dtype="uint8"))
    v1, v2 = extract(img), extract(img)
    assert v1.shape == v2.shape and np.allclose(v1, v2)
