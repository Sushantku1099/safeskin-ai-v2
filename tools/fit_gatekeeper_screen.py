"""Fit the upload screen to labeled development images using the frozen gatekeeper."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from image_gate import gatekeeper_input, load_gatekeeper_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("development_dir", type=Path, help="Contains dermoscopic, photo and graphics folders")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    batch = []
    targets = []
    for group in ("dermoscopic", "photo", "graphics"):
        for path in sorted((args.development_dir / group).iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            with Image.open(path) as image:
                batch.append(gatekeeper_input(image))
            targets.append(int(group == "dermoscopic"))

    features_model = load_gatekeeper_features(args.checkpoint)
    embeddings, _ = features_model.predict(np.stack(batch), batch_size=8, verbose=0)
    model = LogisticRegression(C=1, class_weight="balanced").fit(normalize(embeddings), targets)
    parameters = {"intercept": float(model.intercept_[0]), "coefficients": model.coef_[0].tolist()}
    args.output.write_text(json.dumps(parameters, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
