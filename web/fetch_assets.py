"""Download model files from a private Hugging Face repo at container start.

Environment:
  HF_MODEL_REPO  repo id holding the 13 runtime files, e.g. "name/ccv2-runtime-assets"
  HF_TOKEN       read token for that repo (set as a Space secret)

Files are checked against assets/MANIFEST.json by tools.import_assets, so a
wrong or corrupted file is refused. Does nothing if assets are already present.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'assets/imported'


def main():
    manifest = json.loads((ROOT / 'assets/MANIFEST.json').read_text())['files']
    if all((TARGET / name).is_file() for name in manifest):
        print('Model assets already present.')
        return 0
    repo, token = os.environ.get('HF_MODEL_REPO'), os.environ.get('HF_TOKEN')
    if not repo:
        print('HF_MODEL_REPO not set; starting without model files.')
        return 0
    headers = {'Authorization': f'Bearer {token}'} if token else {}
    with tempfile.TemporaryDirectory() as td:
        for name in manifest:
            url = f"{os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}/{repo}/resolve/main/{name}"
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                    (Path(td) / name).write_bytes(r.read())
            except Exception as exc:  # keep serving the page; it reports missing assets
                print(f'Could not download {name}: {exc}')
                return 0
        result = subprocess.run([sys.executable, '-B', '-m', 'tools.import_assets', '--from-dir', td], cwd=ROOT)
    if result.returncode:
        print('Downloaded files failed verification; starting without model files.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
