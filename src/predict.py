"""Classify one photo of a waste item and estimate the climate effect of recycling it.

Usage: python src/predict.py photo.jpg [--mass-kg 0.5]
"""
import argparse
import sys
from pathlib import Path

import joblib
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import extract  # noqa: E402
from impact import estimate  # noqa: E402

MODEL = Path(__file__).resolve().parent.parent / "models" / "material_classifier.joblib"
LOW_CONFIDENCE = 0.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--mass-kg", type=float, default=1.0, help="item mass in kg (default 1.0)")
    a = ap.parse_args()
    model = joblib.load(MODEL)
    probs = model.predict_proba([extract(Image.open(a.image))])[0]
    ranked = sorted(zip(model.classes_, probs), key=lambda t: -t[1])
    label, conf = ranked[0]
    print(f"Predicted material: {label} (confidence {conf:.0%})")
    print("Other candidates:", ", ".join(f"{c} {p:.0%}" for c, p in ranked[1:3]))
    if conf < LOW_CONFIDENCE:
        print("Low confidence: have a person check the material before acting on this.")
    result = estimate(label, a.mass_kg)
    if result is None:
        print(f"No emission factor for '{label}'. Not modelled.")
        return
    print(f"For {a.mass_kg} kg treated as {result['waste_material']}: recycling instead of landfilling "
          f"avoids about {result['avoided_by_recycling_kg_co2e']} kg CO2e ({result['source']}).")
    print("If the item is still usable, reuse it first. Reuse is not modelled here.")


if __name__ == "__main__":
    main()
