"""Stage the audited explicit allowlist into a fresh local Git repository."""
import argparse
from pathlib import Path
import subprocess
from tools.audit_public import ROOT, audit, candidates

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    result=audit()
    if not result['passed']:raise SystemExit('Public audit failed; run python -m tools.audit_public')
    allowlist=ROOT/'verification/PUBLIC_FILES.txt'
    if not allowlist.exists():raise SystemExit('Missing reviewed allowlist')
    approved=set(allowlist.read_text().splitlines());actual={str(p.relative_to(ROOT)) for p in candidates()}
    if actual!=approved:raise SystemExit('Public files differ from reviewed allowlist; review and regenerate with audit_public --write')
    if a.dry_run:
        print('\n'.join(sorted(actual)));return
    if not (ROOT/'.git').is_dir():raise SystemExit('Initialize a fresh repository with git init -b main first')
    # One structured argv per file: no shell interpolation, ignored private files never added.
    subprocess.run(['git','add','--',*sorted(actual)],cwd=ROOT,check=True)
    print('Staged only audited public files; inspect git diff --cached before committing.')

if __name__=='__main__':main()
