# Upload page

A single-page site to upload a video (up to 120 seconds) and get the
scripted / non-scripted result from `ccv2.inference.predict_video`.

It uses the fixed demo configuration in `configs/demo.json` (enhanced model,
seed 1729, `native_full_frame`, threshold 0.5).

## Setup

Follow `INSTALLATION.md` first (both environments, FFmpeg, and imported model
assets in `assets/imported/`). Then add Flask to the scoring environment:

```bash
.venv-score/bin/python -m pip install -r requirements/web.txt
```

## Run

From the repository root:

```bash
CCV2_EXTRACT_PYTHON="$PWD/.venv-video/bin/python" .venv-score/bin/python -B -m web.app
```

Open http://127.0.0.1:8000. Use `--host 0.0.0.0 --port 8080` to change the address.
`CCV2_ASSET_DIR` overrides the asset folder.

## Behaviour

- Accepts MP4, MOV, WebM and MKV, up to 500 MB and 120 seconds (checked in the
  browser and again on the server with ffprobe).
- Videos are processed one at a time in a background thread; the page polls for
  the result. Analysis can take a few minutes on CPU.
- The uploaded file is deleted as soon as processing finishes. Results are kept
  in memory for one hour and never written to disk.
- The recording key passed to the model is a hash of the file contents, so the
  same file always uses the same 5-second segments and gives the same result.
- Three outcomes are shown separately: a prediction, "No result" (fewer than four
  usable segments), or a processing error. "No result" is never shown as
  non-scripted.

This is a local demo server (Flask development server). It has no login,
consent screen or HTTPS; add those before exposing it to other people.

## Tests

```bash
.venv-score/bin/python -B -m unittest tests.test_web -v
```

These stub out the model, so they run without the private assets.

## Public hosting

See `deploy/DEPLOY.md` to publish this page with a public link (free on Render,
using `render.yaml` and the `Dockerfile` in the repository root).
