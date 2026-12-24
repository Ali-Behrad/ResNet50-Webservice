import io

import numpy as np
import pytest
from PIL import Image

import server
from classifiers import Prediction, load_labels, to_batch, top_predictions
from server import create_app


class FakeClassifier:
    def __init__(self):
        self.seen = None

    def predict(self, image, top):
        self.seen = image
        ranked = [("tabby", 0.71234), ("tiger_cat", 0.2), ("lynx", 0.05), ("fox", 0.01)]
        return [Prediction(*item) for item in ranked[:top]]


class BrokenClassifier:
    def predict(self, image, top):
        raise RuntimeError("secret internal detail")


@pytest.fixture
def fake():
    return FakeClassifier()


@pytest.fixture
def client(fake):
    return create_app({"resnet": fake, "broken": BrokenClassifier()}).test_client()


def picture(fmt="PNG", size=(40, 20), mode="RGB", **options):
    buffer = io.BytesIO()
    Image.new(mode, size).save(buffer, format=fmt, **options)
    return buffer.getvalue()


def post(client, content, model="resnet", name="photo.png"):
    data = {"image": (io.BytesIO(content), name)}
    if model is not None:
        data["model"] = model
    return client.post("/api/predict", data=data)


def test_health_lists_models(client):
    assert client.get("/api/health").json == {"status": "ok", "models": ["broken", "resnet"]}


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_returns_top_three(client, fmt):
    response = post(client, picture(fmt))
    assert response.status_code == 200
    assert response.json["message"] == "tabby"
    assert [p["label"] for p in response.json["predictions"]] == ["tabby", "tiger_cat", "lynx"]
    assert response.json["predictions"][0]["confidence"] == 0.7123


def test_transparent_image_becomes_rgb(client, fake):
    assert post(client, picture(mode="RGBA")).status_code == 200
    assert fake.seen.mode == "RGB"


def test_exif_rotation_is_applied(client, fake):
    exif = Image.Exif()
    exif[274] = 6  # rotated by 90 degrees
    assert post(client, picture("JPEG", exif=exif)).status_code == 200
    assert fake.seen.size == (20, 40)


def test_missing_parameters(client):
    assert client.post("/api/predict", data={"model": "resnet"}).status_code == 400
    assert post(client, picture(), model=None).status_code == 400


def test_unknown_model(client):
    response = post(client, picture(), model="alexnet")
    assert (response.status_code, response.json["error"]) == (400, "Unsupported model name")


@pytest.mark.parametrize("content", [b"not an image", picture()[:60], picture("GIF")])
def test_rejects_invalid_files(client, content):
    response = post(client, content)
    assert response.status_code == 400
    assert "valid JPEG" in response.json["error"]


def test_rejects_large_files(client):
    response = post(client, b"0" * (server.MAX_UPLOAD_MB * 1024 * 1024 + 1))
    assert response.status_code == 413


def test_model_errors_are_not_exposed(client):
    response = post(client, picture(), model="broken")
    assert (response.status_code, response.json) == (500, {"error": "Prediction failed"})


def test_batch_shape():
    assert to_batch(Image.new("RGB", (640, 480))).shape == (1, 224, 224, 3)


def test_labels_are_complete():
    labels = load_labels()
    assert len(labels) == 1000
    assert (labels[0], labels[207]) == ("tench", "golden_retriever")


def test_top_predictions_are_sorted():
    result = top_predictions(np.array([0.1, 0.6, 0.3]), ["a", "b", "c"], top=2)
    assert [p.label for p in result] == ["b", "c"]
