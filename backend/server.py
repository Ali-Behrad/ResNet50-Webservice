"""Flask API that classifies an uploaded image with ResNet50 or VGG16."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping

from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from classifiers import Classifier, default_classifiers

MAX_UPLOAD_MB = 10
TOP_PREDICTIONS = 3
ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")

logger = logging.getLogger(__name__)


def create_app(classifiers: Mapping[str, Classifier] | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    models = classifiers if classifiers is not None else default_classifiers()

    # The frontend calls this API from its own server, so browsers only need
    # direct access when CORS_ORIGINS is set (comma separated).
    origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
    if origins:
        CORS(app, origins=origins)

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return jsonify({"error": f"Image is larger than {MAX_UPLOAD_MB} MB"}), 413

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "models": sorted(models)})

    @app.post("/api/predict")
    def predict():
        upload = request.files.get("image")
        model_name = request.form.get("model")
        if upload is None or not upload.filename or not model_name:
            return jsonify({"error": "Missing image or model parameter"}), 400

        classifier = models.get(model_name)
        if classifier is None:
            return jsonify({"error": "Unsupported model name"}), 400

        try:
            with Image.open(upload.stream, formats=ALLOWED_FORMATS) as source:
                # Phone photos store their rotation in EXIF data.
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError,
                Image.DecompressionBombError):
            return jsonify({"error": "File is not a valid JPEG, PNG or WebP image"}), 400

        try:
            predictions = classifier.predict(image, top=TOP_PREDICTIONS)
        except Exception:
            logger.exception("Prediction failed for model %s", model_name)
            return jsonify({"error": "Prediction failed"}), 500

        logger.info("model=%s label=%s", model_name, predictions[0].label)
        return jsonify({
            "model": model_name,
            "message": predictions[0].label,
            "predictions": [
                {"label": p.label, "confidence": round(p.confidence, 4)}
                for p in predictions
            ],
        })

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    create_app().run(port=int(os.getenv("PORT", "5000")))
