# Installation

Use Linux CPU inference from a repository checkout. No HPC account, Slurm scheduler or GPU is required by `ccv2`. The historical `research/` modules retain their original execution/integrity gates and are not the inference entry point.

The archived scoring runtime used Python 3.13.5, PyTorch 2.13.0 and NumPy 2.5.1. Extraction used Python 3.11.18, MediaPipe 1.2.2, OpenCV 5.0.0, NumPy 2.4.6 and FFmpeg/ffprobe 9.0.2. Full observed package versions are in `requirements/scoring-observed.txt` and `requirements/video-observed.txt`; these are environment observations, not portable lockfiles. Hardware and versions can affect probabilities. The maintained requirements give a practical install range; only the recorded local runtimes have been smoke-tested.

Create separate environments so MediaPipe wheel support does not constrain Torch:

```bash
python3.13 -m venv .venv-score
.venv-score/bin/python -m pip install -r requirements.txt
.venv-score/bin/python -m pip install --no-deps -e .
python3.11 -m venv .venv-video
.venv-video/bin/python -m pip install -r requirements/video.txt
```

For an exact-environment attempt on compatible Linux, install the corresponding `*-observed.txt` instead. GPU-specific packages in the scoring observation need not be installed for CPU inference. Do not substitute alternate face assets or retrain when a version is unavailable; record the environment difference and recheck integration.

Install FFmpeg and ffprobe using your OS package manager. On Debian/Ubuntu, MediaPipe may also need `libegl1` and `libgles2`; on Rocky/RHEL the corresponding runtime packages are `libglvnd-egl` and `libglvnd-gles`. A headless OpenCV package alone does not supply these MediaPipe shared libraries. System package installation is the developer's environment setup step. An absent `libGLESv2.so.2` was encountered during preparation; verification supplied the library in temporary storage without altering existing environments.

```bash
ffmpeg -version
ffprobe -version
.venv-video/bin/python -c 'import mediapipe, cv2; print(mediapipe.__version__, cv2.__version__)'
.venv-score/bin/python -c 'import torch; print(torch.__version__)'
```

Paths can be overridden without source changes:

```bash
export CCV2_FFMPEG=/path/to/ffmpeg
export CCV2_FFPROBE=/path/to/ffprobe
export CCV2_EXTRACT_PYTHON="$PWD/.venv-video/bin/python"
```

Obtain the permitted runtime asset directory as described in [DATA_AND_MODEL_ASSETS.md](DATA_AND_MODEL_ASSETS.md), then:

```bash
.venv-score/bin/python -B -m tools.import_assets --from-dir /path/to/approved/runtime_assets
CCV2_TEST_ASSETS="$PWD/assets/imported" \
  .venv-score/bin/python -B -m unittest discover -s tests -v
.venv-score/bin/python -B -m ccv2.inference --help
```

Run from the repository root and use an editable installation. A standalone wheel without the repository's asset manifest/configuration has not been packaged or qualified. Windows/macOS, alternate decoder versions, and other package versions remain unverified deployment environments.
