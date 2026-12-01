"""Publish the upload page to a public Hugging Face Space.

Creates (or updates):
  <user>/<model-repo>  private model repo with the 13 runtime files
  <user>/<space>       public Docker Space running the upload page

Run from the repository root after importing assets into assets/imported:

    pip install huggingface_hub
    HF_TOKEN=hf_xxx python deploy/hf_deploy.py --user YOUR_HF_USERNAME

HF_TOKEN needs write access. Afterwards add a *read* token as the Space secret
HF_TOKEN (Space settings -> Variables and secrets) so the Space can download
the private model files. Pass --space-token to set it from here instead.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
APP_PATHS = ['Dockerfile', '.dockerignore', 'pyproject.toml', 'requirements', 'assets/MANIFEST.json',
             'configs', 'ccv2', 'tools', 'web']


def verified_assets(directory):
    manifest = json.loads((ROOT / 'assets/MANIFEST.json').read_text())['files']
    for name, item in manifest.items():
        path = directory / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise SystemExit(f'Missing or mismatched asset {name}; run tools.import_assets first.')
    return list(manifest)


def stage_app(target):
    for rel in APP_PATHS:
        src, dst = ROOT / rel, target / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        else:
            shutil.copy2(src, dst)
    shutil.copy2(ROOT / 'deploy/space_README.md', target / 'README.md')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--user', required=True, help='Hugging Face username or organization')
    p.add_argument('--space', default='speech-style-classifier')
    p.add_argument('--model-repo', default='ccv2-runtime-assets')
    p.add_argument('--asset-dir', type=Path, default=ROOT / 'assets/imported')
    p.add_argument('--space-token', help='read token to store as the Space secret HF_TOKEN')
    a = p.parse_args()

    api = HfApi(token=os.environ.get('HF_TOKEN'))
    model_id, space_id = f'{a.user}/{a.model_repo}', f'{a.user}/{a.space}'
    names = verified_assets(a.asset_dir)

    api.create_repo(model_id, repo_type='model', private=True, exist_ok=True)
    if api.model_info(model_id).private is not True:
        raise SystemExit(f'{model_id} exists and is public; refusing to upload model files to it.')
    api.upload_folder(repo_id=model_id, folder_path=a.asset_dir, allow_patterns=names,
                      commit_message='Runtime model assets')
    print('Uploaded model files to private repo', model_id)

    api.create_repo(space_id, repo_type='space', space_sdk='docker', private=False, exist_ok=True)
    api.add_space_variable(space_id, 'HF_MODEL_REPO', model_id)
    if a.space_token:
        api.add_space_secret(space_id, 'HF_TOKEN', a.space_token)
    with tempfile.TemporaryDirectory() as td:
        stage_app(Path(td))
        api.upload_folder(repo_id=space_id, repo_type='space', folder_path=td,
                          commit_message='Deploy upload page',
                          delete_patterns=[f'{x}/**' for x in ('ccv2', 'tools', 'web', 'configs', 'requirements')])
    print(f'Space: https://huggingface.co/spaces/{space_id}')
    if not a.space_token:
        print('Now add a read token as the Space secret HF_TOKEN, then restart the Space.')


if __name__ == '__main__':
    main()
