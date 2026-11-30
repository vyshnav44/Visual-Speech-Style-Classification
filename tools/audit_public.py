"""Deterministic local publication scan; never reads the ignored owner appendix."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
ROOT=Path(__file__).resolve().parents[1]
PUBLIC_DIRS={'ccv2','configs','docs','provenance','requirements','research','results','tests','tools','verification','assets'}
PUBLIC_ROOTS={'.gitignore','pyproject.toml','requirements.txt','README.md','INSTALLATION.md','MODEL_INFERENCE.md','TEAM_HANDOVER.md','REPRODUCIBILITY.md','EXPERIMENTAL_RESULTS.md','LIMITATIONS.md','DATA_AND_MODEL_ASSETS.md','PUBLICATION_READINESS.md','THIRD_PARTY_NOTICES.md'}
FORBIDDEN={'.pt','.pth','.ckpt','.task','.mp4','.mov','.webm','.mkv','.avi','.jpg','.jpeg','.npy','.npz','.zip','.gz','.pem','.key'}

def candidates():
    files=[]
    for p in ROOT.rglob('*'):
        rel=p.relative_to(ROOT)
        if any(part in {'.git','__pycache__','_private_handover','imported','private'} or part.startswith('.venv') for part in rel.parts):continue
        if p.is_symlink():raise ValueError('Public symlink: '+str(rel))
        if not p.is_file():continue
        if len(rel.parts)==1:
            if p.name not in PUBLIC_ROOTS:raise ValueError('Unreviewed root file: '+p.name)
        elif rel.parts[0] not in PUBLIC_DIRS:raise ValueError('Unreviewed public directory: '+rel.parts[0])
        files.append(p)
    return sorted(files)

def audit():
    failures=[];files=candidates()
    secret_patterns=[r'AKIA[0-9A-Z]{16}',r'ASIA[0-9A-Z]{16}',r'gh[pousr]_[A-Za-z0-9]{30,}',r'github_pat_[A-Za-z0-9_]{30,}',r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',r'(?i)(?:aws_secret_access_key|client_secret|password)\s*[=:]\s*[\"\'][^\"\']{8,}[\"\']']
    for p in files:
        rel=str(p.relative_to(ROOT))
        if p.suffix.lower() in FORBIDDEN:failures.append([rel,'forbidden payload extension'])
        if p.stat().st_size>5*2**20:failures.append([rel,'public file exceeds5MiB'])
        if p.suffix in {'.png','.pdf'}:
            if not rel.startswith('results/figures/'):failures.append([rel,'binary outside reviewed aggregate figures'])
            continue
        try:text=p.read_text()
        except UnicodeDecodeError:failures.append([rel,'unexpected binary']);continue
        if re.search(r'/(?:home|scratch)/[A-Za-z0-9_.-]+',text):failures.append([rel,'absolute private host path'])
        if re.search(r'\b\d{4}_(?:indonesian|portuguese|hindi)_(?:non)?scripted_\d+',text):failures.append([rel,'recording identifier'])
        for pattern in secret_patterns:
            if re.search(pattern,text):failures.append([rel,'potential credential'])
        if p.suffix=='.py':
            try:ast.parse(text,filename=rel)
            except SyntaxError:failures.append([rel,'Python syntax'])
    return dict(passed=not failures,public_file_count=len(files),public_bytes=sum(p.stat().st_size for p in files),failures=failures,
                scope='Allowlisted source/text and aggregate figures only; ignored private assets are intentionally excluded',
                limitations='Pattern scan plus manual artifact review, not a legal clearance or proof that arbitrary future additions are safe',
                excluded=['_private_handover/','assets/imported/','historical .git/','raw media','landmarks','per-record predictions'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--write',action='store_true');a=p.parse_args()
    result=audit()
    if a.write:
        out=ROOT/'verification';out.mkdir(exist_ok=True)
        (out/'PUBLIC_AUDIT.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
        (out/'PUBLIC_FILES.txt').write_text('\n'.join(str(p.relative_to(ROOT)) for p in candidates())+'\n')
    print(json.dumps(result,indent=2,sort_keys=True))
    return 0 if result['passed'] else 1

if __name__=='__main__':raise SystemExit(main())
