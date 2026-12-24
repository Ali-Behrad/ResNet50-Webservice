FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Keras stores downloaded weights here. Compose keeps it in a volume.
RUN useradd --create-home app \
    && mkdir /home/app/.keras \
    && chown app:app /home/app/.keras
USER app

COPY server.py classifiers.py imagenet_class_index.json ./

EXPOSE 5000
# One worker, because every worker would hold its own copy of the models.
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--timeout", "180", "server:create_app()"]
