from research._paths import resolve as _ccv2_path
"""Fail-closed execution gates, pinned eight-member scope and atomic publication."""
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import zipfile
import zlib
import csv
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SUBJECTS = ('3571', '3576', '3578', '3579')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda : f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def read_csv(path):
    with Path(path).open(newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    if not fields or len(fields) != len(set(fields)) or any((None in r or any((v is None for v in r.values())) for r in rows)):
        raise ValueError(f'Malformed CSV: {path}')
    return (fields, rows)

def preserved():
    result = {}
    for line in (HERE / 'PRESERVED_ORIGINALS.sha256').read_text().splitlines():
        (expected, name) = line.split('  ', 1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or sha(path) != expected:
            raise ValueError(f'Original changed: {name}')
        result[name] = expected
    return result

def check_sources(config_path=None):
    verify_implementation()
    pins = json.loads((HERE / 'source_pins.json').read_text())
    expected = ROOT / pins['config']
    path = Path(config_path or expected).resolve()
    if path != expected or sha(path) != pins['config_sha256']:
        raise ValueError('Only the frozen batch config is allowed')
    c = json.loads(path.read_text())
    if sys.version != c['environment']['python']:
        raise ValueError('Python runtime changed')
    for (name, digest) in pins['helpers'].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f'Frozen helper/source changed: {name}')
    manifest = ROOT / pins['manifest']
    if sha(manifest) != pins['manifest_sha256']:
        raise ValueError('Selection manifest changed')
    for (name, version) in c['environment']['distributions'].items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f'Environment changed: {name}')
    for (name, info) in c['environment']['tools'].items():
        if sha(info['path']) != info['sha256']:
            raise ValueError(f'Tool changed: {name}')
    (_, rows) = read_csv(manifest)
    (_, full) = read_csv(ROOT / 'indonesian_paired_manifest.csv')
    (_, splits) = read_csv(ROOT / 'indonesian_subject_splits.csv')
    validate_allowlist(rows, full, splits)
    archive = ROOT / c['source_archive']['path']
    st = archive.stat()
    if st.st_size != c['source_archive']['bytes'] or st.st_mtime_ns != c['source_archive']['mtime_ns']:
        raise ValueError('Archive identity changed')
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
    central = [dict(filename=i.filename, file_size=i.file_size, compress_size=i.compress_size, CRC=i.CRC, header_offset=i.header_offset) for i in entries]
    fingerprint = hashlib.sha256(json.dumps(central, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if fingerprint != c['source_archive']['central_directory_sha256']:
        raise ValueError('Archive directory changed')
    if len({i.filename for i in entries}) != len(entries):
        raise ValueError('Duplicate archive members')
    index = {i.filename: i for i in entries}
    metadata = {r['video_name']: r for r in json.loads((ROOT / 'CasualConversationsV2.json').read_text())}
    for r in rows:
        validate_member(index[r['zip_member']], r)
        m = metadata[r['video_name']]
        if m['subject_id'] != r['subject_id'] or m['video_setup']['type'] != r['condition'] or float(m['video_duration_secs']) != float(r['duration_sec']):
            raise ValueError('Source metadata changed')
    if c['protocol']['head_arm'] != 'C' or c['protocol']['normalization_fit']:
        raise ValueError('Wrong method/scope')
    return (c, rows, full, splits)

def verify_implementation():
    expected = {}
    for line in (HERE / 'CODE_SHA256SUMS').read_text().splitlines():
        (digest, name) = line.split('  ', 1)
        path = HERE / name
        if path.parent != HERE or name in expected or sha(path) != digest:
            raise ValueError('Reviewed implementation changed')
        expected[name] = digest
    actual = {p.name for p in HERE.iterdir() if p.is_file() and p.name != 'CODE_SHA256SUMS'}
    if set(expected) != actual:
        raise ValueError('Missing/extra implementation files; review/seal required')
    return expected

def validate_allowlist(rows, full, splits):
    sm = {r['subject_id']: r['split'] for r in splits}
    if len(sm) != len(splits) or len(sm) != 60 or [sum((s == v for s in sm.values())) for v in ('train', 'validation', 'test')] != [40, 10, 10]:
        raise ValueError('Fixed split registry invalid')
    expected = {(r['subject_id'], r['condition']): r for r in full if r['subject_id'] in SUBJECTS}
    if len(rows) != 8 or len({r['video_name'] for r in rows}) != 8 or len({r['zip_member'] for r in rows}) != 8:
        raise ValueError('Exactly eight unique allowed members required')
    if set(expected) != {(sid, condition) for sid in SUBJECTS for condition in ('scripted', 'nonscripted')}:
        raise ValueError('Frozen benchmark pairs missing')
    for r in rows:
        k = (r['subject_id'], r['condition'])
        if k not in expected or sm.get(r['subject_id']) != 'train' or any((r.get(f) != v for (f, v) in expected[k].items())):
            raise ValueError('Outside frozen train-only allowlist')
        if r['language'] != 'indonesian' or Path(r['zip_member']).name != r['video_name'] or r['zip_member'] != r['video_name']:
            raise ValueError('Unsafe/noncanonical member')

def validate_member(info, row):
    if info.filename != row['zip_member'] or info.is_dir() or info.flag_bits & 1 or (info.file_size != int(row['zip_uncompressed_bytes'])) or (info.compress_size != int(row['zip_compressed_bytes'])) or (info.header_offset != int(row['zip_header_offset'])) or (f'{info.CRC:08x}' != row['zip_crc32']) or (info.file_size <= 0):
        raise ValueError('ZIP member identity mismatch')

def require_allocation(environ=None, run=subprocess.run, hostname=None):
    env = os.environ if environ is None else environ
    job = env.get('SLURM_JOB_ID', '')
    node = env.get('SLURMD_NODENAME', '')
    host = (hostname or socket.gethostname()).split('.')[0]
    if not job.isdecimal() or not node or node.split('.')[0] != host:
        raise RuntimeError('An actual Slurm compute-node allocation is required')
    result = run(['scontrol', 'show', 'job', '--oneliner', job], check=True, capture_output=True, text=True, timeout=30)
    fields = dict(re.findall('(\\w+)=([^\\s]+)', result.stdout))
    if fields.get('JobId') != job or fields.get('JobState') != 'RUNNING' or fields.get('Partition') != 'rtx' or (not fields.get('UserId', '').endswith(f'({os.getuid()})')):
        raise RuntimeError('Controller does not confirm this user/job on rtx')
    nodes = run(['scontrol', 'show', 'hostnames', fields['NodeList']], check=True, capture_output=True, text=True, timeout=30).stdout.split()
    if host not in {n.split('.')[0] for n in nodes}:
        raise RuntimeError('Current host is not allocated to the job')
    return dict(job_id=job, node=host, partition='rtx', controller=fields)

def local_space(path, minimum=16 * 2 ** 30):
    path = Path(path).resolve()
    if not path.is_relative_to(Path('/tmp').resolve()) or path.is_relative_to(Path('/scratch')):
        raise RuntimeError('Temporary path must be under compute-local /tmp')
    mounts = []
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        (left, right) = line.split(' - ', 1)
        mount = Path(left.split()[4].replace('\\040', ' '))
        if path == mount or path.is_relative_to(mount):
            mounts.append((len(str(mount)), right.split()[0]))
    fs = max(mounts)[1] if mounts else ''
    if fs not in {'ext2', 'ext3', 'ext4', 'xfs', 'btrfs', 'zfs', 'tmpfs', 'overlay'}:
        raise RuntimeError(f'Not a confirmed local filesystem: {fs}')
    usage = shutil.disk_usage(path)
    if usage.free < minimum:
        raise RuntimeError(f'Need at least {minimum} free bytes in local /tmp; found {usage.free}')
    if not os.access(path, os.W_OK):
        raise RuntimeError('Local staging is not writable')
    return dict(filesystem=fs, free_bytes=usage.free, total_bytes=usage.total)

def stream_member(archive, row, target, allowlist):
    allowed = {r['zip_member']: r for r in allowlist}
    if row['zip_member'] not in allowed or row != allowed[row['zip_member']]:
        raise ValueError('Member not allowed')
    target = Path(target)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    count = 0
    crc = 0
    h = hashlib.sha256()
    with zipfile.ZipFile(archive) as z:
        matches = [i for i in z.infolist() if i.filename == row['zip_member']]
        if len(matches) != 1:
            raise ValueError('Missing/duplicate ZIP member')
        validate_member(matches[0], row)
        with z.open(matches[0], 'r') as source, target.open('xb') as output:
            for block in iter(lambda : source.read(1024 * 1024), b''):
                if shutil.disk_usage(target.parent).free < 64 * 2 ** 20:
                    raise RuntimeError('Local disk nearly full')
                output.write(block)
                count += len(block)
                crc = zlib.crc32(block, crc)
                h.update(block)
    if count != int(row['zip_uncompressed_bytes']) or f'{crc & 4294967295:08x}' != row['zip_crc32'] or sha(target) != h.hexdigest():
        raise ValueError('Extracted member CRC/size/SHA256 mismatch')
    return dict(video_name=row['video_name'], zip_member=row['zip_member'], bytes=count, crc32=f'{crc & 4294967295:08x}', sha256=h.hexdigest(), verified=True)

@contextmanager
def reservation(destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.parent / ('.' + destination.name + '.lock')
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 384)
    owned = os.fstat(fd)
    os.write(fd, json.dumps(dict(pid=os.getpid(), job_id=os.environ.get('SLURM_JOB_ID'))).encode())
    os.close(fd)
    try:
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        yield
    finally:
        if lock.exists() and lock.stat().st_ino == owned.st_ino:
            lock.unlink()

def publish(local, destination):
    (local, destination) = (Path(local), Path(destination))
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    hidden = Path(tempfile.mkdtemp(prefix='.' + destination.name + '.payload_', dir=destination.parent))
    try:
        for p in sorted(local.rglob('*')):
            if p.is_symlink():
                raise ValueError('No symlinks in published results')
            rel = p.relative_to(local)
            target = hidden / rel
            if p.is_dir():
                target.mkdir(exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, target)
                if sha(p) != sha(target):
                    raise ValueError('Publication copy checksum mismatch')
        os.symlink(hidden.name, destination, target_is_directory=True)
    except BaseException:
        print(f'Publication failed; local staging retained: {local}; scratch staging: {hidden}', flush=True)
        raise
