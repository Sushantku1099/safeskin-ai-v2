"""Reject unusable uploads before the lesion classifier runs."""

from dataclasses import dataclass
import json
from pathlib import Path

import keras
import numpy as np
from PIL import Image

GATEKEEPER_SIZE = (224, 224)
MIN_GATEKEEPER_SCORE = 0.17
MIN_DERMOSCOPY_MARGIN = -0.10


def gatekeeper_input(image: Image.Image) -> np.ndarray:
    # The bundled EfficientNetV2 model rescales pixels internally.
    return np.asarray(image.convert("RGB").resize(GATEKEEPER_SIZE), dtype=np.float32)


def load_gatekeeper_features(checkpoint: Path) -> keras.Model:
    model = keras.models.load_model(checkpoint, compile=False)
    pooled_features = model.get_layer("global_average_pooling2d").output
    return keras.Model(model.inputs[0], [pooled_features, model.output])


def image_quality_issue(image: Image.Image) -> str | None:
    """Catch flat images and pixel noise without resizing away the noise."""
    if all(low == high for low, high in image.getextrema()):
        return "uniform"

    width, height = image.size
    patch_width, patch_height = (min(dimension, 256) // 4 * 4 for dimension in (width, height))
    if not patch_width or not patch_height:
        return "too_small"

    left, top = (width - patch_width) // 2, (height - patch_height) // 2
    patch = np.asarray(
        image.crop((left, top, left + patch_width, top + patch_height)), dtype=np.float32
    )
    variance = np.var(patch, axis=(0, 1)).mean()
    if variance == 0:
        return None

    neighbor_difference = (
        np.square(np.diff(patch, axis=0)).mean() + np.square(np.diff(patch, axis=1)).mean()
    ) / 2
    block_means = patch.reshape(patch_height // 4, 4, patch_width // 4, 4, 3).mean(axis=(1, 3))
    coarse_variance = np.var(block_means, axis=(0, 1)).mean()

    # Random pixels differ strongly from neighbors and lose most variation when averaged.
    if neighbor_difference >= 0.85 * variance and coarse_variance <= 0.25 * variance:
        return "noise"
    return None


@dataclass(frozen=True)
class ImageGate:
    features_model: keras.Model
    coefficients: np.ndarray
    intercept: float

    @classmethod
    def load(cls, checkpoint: Path, parameters_path: Path) -> "ImageGate":
        model = load_gatekeeper_features(checkpoint)
        parameters = json.loads(parameters_path.read_text(encoding="utf-8"))
        coefficients = np.asarray(parameters["coefficients"], dtype=np.float32)
        intercept = float(parameters["intercept"])
        if coefficients.shape != (model.output_shape[0][-1],) or not np.isfinite(coefficients).all():
            raise ValueError("Invalid upload gate coefficients")
        if not np.isfinite(intercept):
            raise ValueError("Invalid upload gate intercept")
        return cls(model, coefficients, intercept)

    def rejection_reason(self, image: Image.Image) -> str | None:
        issue = image_quality_issue(image)
        if issue:
            return issue

        features, score = self.features_model(gatekeeper_input(image)[None, ...], training=False)
        skin_score = float(np.asarray(score).item())
        if not np.isfinite(skin_score) or skin_score < MIN_GATEKEEPER_SCORE:
            return "gatekeeper"

        embedding = np.asarray(features)[0]
        norm = np.linalg.norm(embedding)
        if not np.isfinite(norm) or norm == 0:
            return "gatekeeper"
        screen_score = float((embedding / norm) @ self.coefficients + self.intercept)
        if not np.isfinite(screen_score) or screen_score < MIN_DERMOSCOPY_MARGIN:
            return "screen"
        return None
