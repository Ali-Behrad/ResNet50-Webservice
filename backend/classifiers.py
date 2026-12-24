"""ImageNet classifiers. Each model is loaded once, on its first request."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

INPUT_SIZE = (224, 224)


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float


class Classifier(Protocol):
    def predict(self, image: Image.Image, top: int) -> list[Prediction]: ...


def to_batch(image: Image.Image) -> np.ndarray:
    """Resize an RGB image and add the batch dimension Keras expects."""
    resized = image.convert("RGB").resize(INPUT_SIZE)
    return np.expand_dims(np.asarray(resized, dtype="float32"), axis=0)


@dataclass(frozen=True)
class Weights:
    url: str
    md5: str


# The official Keras weights, downloaded from GitHub because the default host
# (storage.googleapis.com) refuses requests from some networks. The checksums
# are the ones Keras itself uses for these files.
WEIGHTS = {
    "resnet50": Weights(
        "https://github.com/keras-team/keras-applications/releases/download/resnet/"
        "resnet50_weights_tf_dim_ordering_tf_kernels.h5",
        "2cb95161c43110f7111970584f804107",
    ),
    "vgg16": Weights(
        "https://github.com/fchollet/deep-learning-models/releases/download/v0.1/"
        "vgg16_weights_tf_dim_ordering_tf_kernels.h5",
        "64373286793e3c8b2b4e3219cbf3544b",
    ),
}


def load_labels() -> list[str]:
    """Return the 1,000 ImageNet labels in the order the networks use."""
    path = Path(__file__).with_name("imagenet_class_index.json")
    index = json.loads(path.read_text())
    return [index[str(i)][1] for i in range(len(index))]


def top_predictions(scores: np.ndarray, labels: list[str], top: int) -> list[Prediction]:
    best = np.argsort(scores)[::-1][:top]
    return [Prediction(label=labels[i], confidence=float(scores[i])) for i in best]


class KerasClassifier:
    """Wraps a model from keras.applications ("resnet50" or "vgg16")."""

    def __init__(self, architecture: str) -> None:
        if architecture not in WEIGHTS:
            raise ValueError(f"Unknown architecture {architecture}")
        self._architecture = architecture
        self._labels = load_labels()
        self._lock = threading.Lock()
        self._model = None
        self._preprocess = None

    def _load(self) -> None:
        # The lock stops two simultaneous first requests loading the model twice.
        with self._lock:
            if self._model is not None:
                return
            # Imported here so tests and health checks do not need TensorFlow.
            from tensorflow.keras import applications, utils

            source = WEIGHTS[self._architecture]
            path = utils.get_file(
                origin=source.url, file_hash=source.md5, cache_subdir="models"
            )
            if self._architecture == "resnet50":
                self._preprocess = applications.resnet50.preprocess_input
                self._model = applications.ResNet50(weights=path)
            else:
                self._preprocess = applications.vgg16.preprocess_input
                self._model = applications.VGG16(weights=path)

    def predict(self, image: Image.Image, top: int) -> list[Prediction]:
        self._load()
        batch = self._preprocess(to_batch(image))
        scores = self._model.predict(batch, verbose=0)[0]
        return top_predictions(scores, self._labels, top)


def default_classifiers() -> dict[str, Classifier]:
    return {
        "resnet": KerasClassifier("resnet50"),
        "vgg": KerasClassifier("vgg16"),
    }
