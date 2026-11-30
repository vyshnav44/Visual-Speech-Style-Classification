from research._paths import resolve as _ccv2_path
"""Stage12 isolated IO and frozen-source gates; never writes historical artifacts."""
import csv, gzip, hashlib, io, json, os, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STAGE = ROOT / 'stage11_high_frequency_motion_v1'
SEEDS = (1729, 2718, 31415)
EXTRACT_PYTHON = _ccv2_path('data', 'envs/ccv2_gaze/bin/python')
TORCH_PYTHON = _ccv2_path('tool', 'python3')

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda : f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def load(p):
    p = Path(p)
    b = p.read_bytes()
    return json.loads(gzip.decompress(b) if p.suffix == '.gz' else b)

def write(p, b):
    p = Path(p).resolve()
    if not p.is_relative_to(HERE):
        raise PermissionError('Stage12 writes only')
    p.parent.mkdir(parents=True, exist_ok=True)
    (fd, tmp) = tempfile.mkstemp(dir=p.parent, prefix='.' + p.name)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(b)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    finally:
        Path(tmp).unlink(missing_ok=True)

def save(p, obj):
    write(p, (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n').encode())

def gzsave(p, obj):
    write(p, gzip.compress(json.dumps(obj, allow_nan=False, separators=(',', ':')).encode(), mtime=0))

def rows(p):
    with Path(p).open() as f:
        return list(csv.DictReader(f))

def csvsave(p, data, fields=None):
    data = list(data)
    buf = io.StringIO(newline='')
    w = csv.DictWriter(buf, fieldnames=fields or list(data[0]))
    w.writeheader()
    w.writerows(data)
    write(p, buf.getvalue().encode())

def require(ok, why):
    if not ok:
        raise ValueError(why)

def compute():
    import socket
    require(os.environ.get('SLURM_JOB_ID') and (not socket.gethostname().startswith(('login', 'master'))), 'Compute-node Slurm allocation required')

def sources():
    for (p, h) in load(HERE / 'INPUT_SHA256.json').items():
        require(sha(p) == h, 'Frozen source changed: ' + p)
    m = load(HERE / 'FROZEN_CHECKPOINT_MANIFEST.json')
    for x in m['checkpoints']:
        require(sha(HERE / x['frozen_path']) == x['sha256'], 'Frozen checkpoint changed')
    return m

def code_hash():
    return hashlib.sha256(json.dumps({p.name: sha(p) for p in sorted(HERE.glob('*.py'))}, sort_keys=True).encode()).hexdigest()

def implementation():
    for (p, h) in load(HERE / 'IMPLEMENTATION_SHA256.json').items():
        require(sha(HERE / p) == h, 'Stage12 implementation changed: ' + p)
