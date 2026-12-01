# Upload page for Hugging Face Spaces (or any Docker host). CPU only.
# Model files are not in the image; web/fetch_assets.py downloads them at
# startup from a private Hugging Face repo (HF_MODEL_REPO + HF_TOKEN).
ARG BASE=ubuntu:24.04
FROM ${BASE}

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates ffmpeg libegl1 libgles2 \
 && rm -rf /var/lib/apt/lists/*

# One environment holds both PyTorch and MediaPipe (Python 3.12).
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# Hugging Face Spaces run the container as user 1000 (ubuntu image already has uid 1000).
RUN userdel -r ubuntu 2>/dev/null; useradd -m -u 1000 user
WORKDIR /app

COPY requirements/ requirements/
RUN pip install --no-cache-dir torch --index-url ${TORCH_INDEX_URL} \
 && pip install --no-cache-dir -r requirements/video.txt -r requirements/web.txt gunicorn

COPY --chown=user pyproject.toml ./
COPY --chown=user assets/MANIFEST.json assets/MANIFEST.json
RUN mkdir -p assets/imported && chown -R user /app
COPY --chown=user configs/ configs/
COPY --chown=user ccv2/ ccv2/
COPY --chown=user tools/ tools/
COPY --chown=user web/ web/

USER user
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=7860
EXPOSE 7860

# One worker process: jobs are kept in that process's memory.
CMD ["sh", "-c", "python -m web.fetch_assets && exec gunicorn --workers 1 --threads 8 --timeout 0 --bind 0.0.0.0:${PORT} web.app:app"]
