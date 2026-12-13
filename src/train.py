"""Train and evaluate the material classifier on TrashNet.

Split: stratified 70 / 15 / 15 (train / validation / test), fixed seed.
Models are compared on the validation set only. The test set is used once, for the chosen model.
"""
import json
import warnings
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import extract  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "trashnet"
SEED = 42
warnings.filterwarnings("ignore", category=FutureWarning)


def _one(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return extract(im)


def load() -> tuple:
    paths = sorted(DATA.rglob("*.jpg"))
    if not paths:
        sys.exit("No images found. Run: python src/download_data.py")
    labels = np.array([p.parent.name for p in paths])
    X = np.vstack(Parallel(n_jobs=-1)(delayed(_one)(p) for p in paths))
    return X, labels


def main() -> None:
    X, y = load()
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp, random_state=SEED)
    print(f"images: {len(y)}  train/val/test: {len(ytr)}/{len(yva)}/{len(yte)}")

    candidates = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)),
        "svm_rbf": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True, random_state=SEED)),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=200, random_state=SEED),
    }
    val_scores = {}
    for name, model in candidates.items():
        model.fit(Xtr, ytr)
        val_scores[name] = float(accuracy_score(yva, model.predict(Xva)))
        print(f"  validation accuracy  {name}: {val_scores[name]:.3f}")
    best = max(val_scores, key=val_scores.get)
    model = candidates[best]
    pred = model.predict(Xte)
    metrics = {
        "dataset": "TrashNet, 2,527 photos, 6 classes",
        "split": {"train": len(ytr), "validation": len(yva), "test": len(yte), "seed": SEED},
        "validation_accuracy": val_scores,
        "chosen_model": best,
        "test_accuracy": round(float(accuracy_score(yte, pred)), 3),
        "test_macro_f1": round(float(f1_score(yte, pred, average="macro")), 3),
        "per_class": classification_report(yte, pred, output_dict=True, zero_division=0),
        "majority_class_baseline_accuracy": round(float(max(np.unique(yte, return_counts=True)[1]) / len(yte)), 3),
    }
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(yte, pred, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Test set confusion matrix ({best})")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "confusion_matrix.png", dpi=150)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models" / "material_classifier.joblib")
    print(f"\nchosen: {best}\ntest accuracy: {metrics['test_accuracy']}  macro F1: {metrics['test_macro_f1']}"
          f"  (always-guess-the-biggest-class baseline: {metrics['majority_class_baseline_accuracy']})")


if __name__ == "__main__":
    main()
