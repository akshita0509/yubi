# Pinned base image: never "latest", so the build is the same next month as today.
FROM python:3.12.4-slim

# BONDENGINE_STRICT_ENV=1 turns on tests/test_reproducibility.py::test_installed_versions_match_pins
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    BONDENGINE_STRICT_ENV=1

WORKDIR /app

# Dependencies first: this layer is rebuilt only when requirements.txt changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
CMD ["python", "-m", "bondengine.cli", "data/sample_termsheets.json"]
