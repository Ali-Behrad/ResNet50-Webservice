# ResNet50 Web Service

A small web app that names what is in a photo. A Next.js page sends the image
to a Flask API, which runs ResNet50 or VGG16 and returns the three most likely
ImageNet labels with their confidence.

![The upload page](docs/screenshot.png)

## How it works

```
Browser  ->  Next.js (port 3000)  ->  Flask API (port 5000)  ->  ResNet50 or VGG16
```

- The browser only talks to Next.js, which forwards uploads to the API.
- Each model is loaded on its first request and then kept in memory.
- Both models use the pretrained ImageNet weights from Keras. They are
  downloaded from GitHub and verified by checksum, because the default Google
  host refuses requests from some networks.

## Run with Docker

```bash
docker compose up --build
```

Open http://localhost:3000. The first prediction with each model is slow,
because its weights have to be downloaded (about 100 MB for ResNet50 and
550 MB for VGG16). They are kept in a Docker volume for later runs.

## Run without Docker

You need Python 3.13 and Node.js 22.

```bash
# Terminal 1, the API
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python server.py
```

```bash
# Terminal 2, the web page
cd frontend
npm ci
npm run dev
```

## API

### `POST /api/predict`

| Field | Value |
|---|---|
| `image` | JPEG, PNG or WebP file, up to 10 MB |
| `model` | `resnet` or `vgg` |

```bash
curl -F image=@photo.jpg -F model=resnet http://localhost:5000/api/predict
```

The response has this shape. The values here are only an illustration.

```json
{
  "model": "resnet",
  "message": "golden_retriever",
  "predictions": [
    { "label": "golden_retriever", "confidence": 0.8123 },
    { "label": "Labrador_retriever", "confidence": 0.1 },
    { "label": "kuvasz", "confidence": 0.02 }
  ]
}
```

Errors return `{ "error": "..." }` with status 400, 413 or 500.

With Docker, the API is only reachable through the web app, so send the
request to `http://localhost:3000/api/predict` instead.

### `GET /api/health`

Returns the service status and the available models.

## Settings

| Variable | Used by | Default | Purpose |
|---|---|---|---|
| `BACKEND_URL` | frontend | `http://127.0.0.1:5000` | Address of the Flask API |
| `PORT` | backend, without Docker | `5000` | Port of the Flask API |
| `CORS_ORIGINS` | backend | empty | Websites allowed to call the API directly, separated by commas |

## Tests

```bash
cd backend
pip install -r requirements-dev.txt
pytest
```

The tests replace the networks with a stand-in, so they run in seconds and
download no weights.

```bash
cd frontend
npm run typecheck
npm run build
```

## License

[MIT](LICENSE)
