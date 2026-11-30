from research._paths import resolve as _ccv2_path
"""Read-only batch validation. Reprojects saved poses; never fits or detects."""
import argparse
from collections import Counter
import gzip
import json
import math
import re
from pathlib import Path
import tempfile
import numpy as np
import batch_io as bio
import common as c
import adapters
import dataset
import validate as pose_validator

def table(directory, name, fields=None):
    (names, rows) = bio.read_csv(Path(directory) / name)
    if fields is not None and names != list(fields):
        raise ValueError(f'Wrong schema: {name}')
    return rows

def verify_checksums(directory):
    directory = Path(directory).resolve()
    expected = {}
    for line in (directory / 'SHA256SUMS').read_text().splitlines():
        (digest, name) = line.split('  ', 1)
        path = (directory / name).resolve()
        if name in expected or not path.is_relative_to(directory) or bio.sha(path) != digest:
            raise ValueError('Output checksum/path mismatch')
        expected[name] = digest
    actual = {str(p.relative_to(directory)) for p in directory.rglob('*') if p.is_file() and p.name != 'SHA256SUMS'}
    if set(expected) != actual or any((p.is_symlink() for p in directory.rglob('*'))):
        raise ValueError('Unexpected/missing/symlinked outputs')
    if any((Path(p).suffix.lower() in ('.mp4', '.npy', '.npz', '.pt', '.pth', '.onnx') for p in actual)):
        raise ValueError('Unexpected media/tensor/model export')

def assemble_directory(directory, manifest, splits):
    directory = Path(directory)
    eyes = table(directory, 'eye_v2/frames.csv', c.eye.FIELDS)
    heads = table(directory, 'head_pose_C_v1/frames.csv', c.HEAD_FIELDS)
    ew = table(directory, 'temporal_eye_v1/windows.csv', c.temporal.WINDOW_FIELDS)
    hw = table(directory, 'head_pose_C_v1/windows.csv')
    fingerprints = tuple(((name, bio.sha(directory / name)) for name in ('eye_v2/frames.csv', 'head_pose_C_v1/frames.csv', 'temporal_eye_v1/windows.csv', 'head_pose_C_v1/windows.csv', 'sampling/actual_sampling_manifest.csv')))
    return (dataset.assemble(eyes, heads, ew, hw, manifest, splits, fingerprints), eyes, heads)

def validate_directory(directory, selection, manifest, splits, check_hashes=False):
    directory = Path(directory)
    if check_hashes:
        verify_checksums(directory)
        provenance = json.loads((directory / 'provenance.json').read_text())
        if provenance['selection'] != selection or provenance['frozen_plan'] != json.loads((bio.ROOT / 'experiments/train_expand_4_plan_v1/batch_config.json').read_text()) or provenance['normalization_fitted'] is not False or (provenance['normalized_tensors_exported'] is not False):
            raise ValueError('Saved scope/protocol/normalization provenance mismatch')
        for (relative, digest) in provenance['code'].items():
            path = (bio.ROOT / relative).resolve()
            if not path.is_relative_to(bio.HERE) or bio.sha(path) != digest:
                raise ValueError('Implementation provenance mismatch')
    samples = table(directory, 'sampling/actual_sampling_manifest.csv')
    allowed = {r['video_name']: r for r in selection}
    if len(samples) != len(allowed) or {r['video_name'] for r in samples} != set(allowed):
        raise ValueError('Sampling scope mismatch')
    source_inventory = table(directory, 'media/source_inventory.csv')
    if len(source_inventory) != len(allowed) or {r['video_name'] for r in source_inventory} != set(allowed):
        raise ValueError('Source inventory scope mismatch')
    for r in source_inventory:
        meta = allowed[r['video_name']]
        if r['zip_member'] != meta['zip_member'] or int(r['bytes']) != int(meta['zip_uncompressed_bytes']) or r['crc32'] != meta['zip_crc32'] or (r['verified'] != 'True') or (not re.fullmatch('[0-9a-f]{64}', r['sha256'])):
            raise ValueError('Source size/CRC/SHA proof invalid')
    probes = [json.loads(line) for line in (directory / 'media/ffprobe.jsonl').read_text().splitlines()]
    if len(probes) != len(allowed) or {r['video_name'] for r in probes} != set(allowed):
        raise ValueError('Media probe scope mismatch')
    for r in probes:
        if min(r['encoded_width'], r['encoded_height']) <= 0 or not math.isfinite(r['duration_sec']) or r['duration_sec'] <= 0:
            raise ValueError('Invalid media probe dimensions/duration')
        if r['metadata_duration_sec'] != float(allowed[r['video_name']]['duration_sec']):
            raise ValueError('Probe metadata mismatch')
        if not math.isclose(r['duration_delta_sec'], r['duration_sec'] - r['metadata_duration_sec'], abs_tol=1e-09):
            raise ValueError('Probe duration-difference mismatch')
    counts = {r['video_name']: int(r['frames']) for r in samples}
    if any((n <= 0 for n in counts.values())):
        raise ValueError('Empty recording')
    frame_records = table(directory, 'sampling/frame_inventory.csv')
    keyed = c.sequences.unique(frame_records, lambda r: (r['video_name'], int(r['frame_index'])), 'sampling frame')
    expected = {(name, i) for (name, n) in counts.items() for i in range(n)}
    if set(keyed) != expected:
        raise ValueError('Sampling grid gap/extra frame')
    for sample in samples:
        name = sample['video_name']
        n = counts[name]
        if int(sample['first_timestamp_ms']) != 0 or int(sample['last_timestamp_ms']) != (n - 1) * 200 or int(sample['supported_span_ms']) != n * 200:
            raise ValueError('Sampled support mismatch')
        dims = {(int(keyed[name, i]['width']), int(keyed[name, i]['height'])) for i in range(n)}
        if dims != {(int(sample['width']), int(sample['height']))}:
            raise ValueError('Sampled dimensions inconsistent')
        for i in range(n):
            r = keyed[name, i]
            path = directory / 'frames_5fps' / Path(name).stem / r['frame']
            if r['frame'] != f'frame_{i:06d}.jpg' or int(r['timestamp_ms']) != i * 200 or bio.sha(path) != r['sha256'] or (c.eye_v1.jpeg_size(path) not in dims):
                raise ValueError('Frame hash/dimension/time mismatch')
    if {p.name for p in (directory / 'frames_5fps').iterdir()} != {Path(n).stem for n in allowed}:
        raise ValueError('Extra frame folder')
    if {p.name for p in (directory / 'landmarks_5fps').iterdir()} != {Path(n).stem + '.jsonl.gz' for n in allowed}:
        raise ValueError('Extra landmark file')
    (data, eyes, head_text) = assemble_directory(directory, manifest, splits)
    eye_map = {(r['video_name'], int(r['frame_index'])): r for r in eyes}
    heads = [pose_validator.parse_frame(r) for r in head_text]
    head_map = {(r['video_name'], r['frame_index']): r for r in heads}
    if set(eye_map) != expected or len(eyes) != len(expected) or set(head_map) != expected or (len(heads) != len(expected)):
        raise ValueError('Frame-table grid mismatch')
    (_, model, _) = c.geometry.load_asset()
    (heldout, _) = c.geometry.heldout_support(model)
    seen = set()
    with tempfile.TemporaryDirectory(prefix='ccv2_batch_validate_', dir='/tmp') as tmp:
        with gzip.open(directory / 'head_pose_C_v1/raw_candidates.jsonl.gz', 'rt') as raw_source:
            for sample in samples:
                name = sample['video_name']
                n = counts[name]
                path = directory / 'landmarks_5fps' / (Path(name).stem + '.jsonl.gz')
                count = 0
                with gzip.open(path, 'rt') as f:
                    for (index, line) in enumerate(f):
                        record = json.loads(line)
                        if record['frame'] != f'frame_{index:06d}.jpg' or record['timestamp_ms'] != index * 200:
                            raise ValueError('Landmark grid mismatch')
                        k = (name, index)
                        if k not in expected:
                            raise ValueError('Extra landmark row')
                        expected_eye = adapters.eye_row(record, allowed[name], path, directory / 'frames_5fps' / Path(name).stem, Path(tmp))
                        c.compare_tables([eye_map[k]], [expected_eye])
                        raw_line = raw_source.readline()
                        if not raw_line:
                            raise ValueError('Missing raw pose row')
                        raw = c.restore(json.loads(raw_line))
                        row = head_map[k]
                        if tuple(raw['frame_key']) != k:
                            raise ValueError('Duplicate/out-of-order raw pose key')
                        errors = pose_validator.validate_raw(raw, row, model, heldout)
                        if errors:
                            raise ValueError(f'Raw pose inconsistency {k}: {errors[:3]}')
                        if record['detected']:
                            xy = np.asarray(record['landmarks'], dtype=float)
                            if xy.shape == (478, 3):
                                xy = xy[:468, :2] * (row['width'], row['height'])
                                for candidate in raw['candidates']:
                                    if candidate.get('finite'):
                                        for point in candidate['residuals']:
                                            if not np.allclose(point['observed_xy'], xy[point['landmark_id']], equal_nan=True, atol=1e-10, rtol=0):
                                                raise ValueError('Pose raw observations differ from saved landmarks')
                        seen.add(k)
                        count += 1
                if count != n:
                    raise ValueError('Landmark row count mismatch')
            if raw_source.readline():
                raise ValueError('Extra raw pose rows')
    if seen != expected:
        raise ValueError('Incomplete saved observations')
    (eye_tables, hw, hv) = adapters.temporal_tables(eyes, heads)
    for (name, rows) in eye_tables.items():
        c.compare_tables(table(directory, 'temporal_eye_v1/' + name), rows)
    c.compare_tables(table(directory, 'head_pose_C_v1/windows.csv'), hw)
    c.compare_tables(table(directory, 'head_pose_C_v1/video_summaries.csv'), hv)
    dataset.check_raw_masks(directory / 'sequence_validation', data)
    summary = dict(validation='PASS', frames=len(expected), windows=len(data.metadata), videos=len(allowed), subjects=sorted({m.subject_id for m in data.metadata}), detected=sum((r['detected'] == 'True' for r in eyes)), eye_quality_approved=sum((r['quality_ok'] == 'True' for r in eyes)), C_accepted=sum((r['pose_valid'] for r in heads)), eye_flag_counts=dict(Counter((f for r in eyes for f in r['quality_flags'].split(';') if f))), head_flag_counts=dict(Counter((f for r in heads for f in r['quality_flags'].split(';') if f))), all_missing_windows=sum((s['all_missing'] for s in data.statuses())), partial_tails=sum((s['partial_tail'] for s in data.statuses())), raw_shape=list(data.values.shape), normalization_fitted=False, normalized_tensors_exported=False)
    return dict(summary=summary, data=data)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    (_, selection, manifest, splits) = bio.check_sources()
    result = validate_directory(args.directory, selection, manifest, splits, check_hashes=True)
    bio.preserved()
    print(json.dumps(result['summary'], indent=2))
if __name__ == '__main__':
    main()
