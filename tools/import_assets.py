"""Import a locally obtained, owner-approved runtime bundle; never fetch credentials."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--from-dir',dest='source',required=True,type=Path)
    p.add_argument('--to-dir',dest='target',default=ROOT/'assets/imported',type=Path);a=p.parse_args()
    manifest=json.loads((ROOT/'assets/MANIFEST.json').read_text())
    for name,item in manifest['files'].items():
        source=a.source/name
        if not source.is_file() or source.stat().st_size!=item['bytes'] or hashlib.sha256(source.read_bytes()).hexdigest()!=item['sha256']:
            raise SystemExit('Missing or mismatched asset: '+name)
    a.target.mkdir(parents=True,exist_ok=True)
    for name,item in manifest['files'].items():
        target=a.target/name
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest()!=item['sha256']:raise SystemExit('Refusing to overwrite different asset: '+name)
            continue
        with (a.source/name).open('rb') as src,target.open('xb') as dst:shutil.copyfileobj(src,dst)
        if hashlib.sha256(target.read_bytes()).hexdigest()!=item['sha256']:raise SystemExit('Copied hash mismatch: '+name)
    print('Verified and imported',len(manifest['files']),'assets. Keep this directory private and ignored.')

if __name__=='__main__':main()
