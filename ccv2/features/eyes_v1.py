#!/usr/bin/env python3
"""Extract only the four pilot videos; stdlib only, no fitting or pooling.

EAR = mean(three pixel-space upper/lower distances) / corner distance.
Eye names are anatomical MediaPipe names. The horizontal axis runs from
33 -> 133 (right) and 362 -> 263 (left), approximately image-left to right.
The perpendicular axis points image-down. Iris x is measured from the first
corner in eye-width units; iris y is measured from the mean upper lid in
projected eyelid-gap units (0 = upper, 1 = lower). Iris centers are landmarks
468 and 473. These are image-space proxies, not calibrated gaze angles.

Degenerate geometry yields NaN for the affected features. Finite out-of-range
features are retained and flagged, never clipped. EAR [0, 1] and iris [0, 1]
are fixed screening bounds, not learned rejection thresholds. Near-closed
eyes can have unstable iris y, even when geometry is technically valid.
frame_index is the sampled JPEG index, not an original-video frame number.

All CSV generation is staged in node-local /tmp, then copied to a temporary
scratch file and published without replacing any existing destination.
"""

import argparse
import csv
import gzip
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile
from collections import Counter


BASE = Path(__file__).resolve().parents[1]
PILOT = ()  # Historical subject identifiers withheld.
EYES = {
    "right": ((33, 133), ((160, 144), (159, 145), (158, 153)), 468),
    "left": ((362, 263), ((385, 380), (386, 374), (387, 373)), 473),
}
FEATURES = tuple(f"{eye}_{key}" for eye in EYES for key in ("ear", "iris_x", "iris_y"))
FIELDS = (
    "subject_id", "condition", "video_name", "split", "landmark_file",
    "frame", "frame_index", "timestamp_ms", "detected", "width", "height",
    *FEATURES, "quality_ok", "quality_flags",
)
NAN = float("nan")
EPS = 1e-6  # Pixel-space numerical degeneracy only, not a blink threshold.


def jpeg_size(path):
    """Read stored JPEG dimensions without decoding pixels or applying rotation.

    These are the exact sampled images used by extract_landmarks.py; using
    container dimensions could disagree with ffmpeg's display rotation.
    """
    sof = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
           0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
    with path.open("rb") as handle:
        if handle.read(2) != b"\xff\xd8":
            raise ValueError("not a JPEG")
        while True:
            if handle.read(1) != b"\xff":
                raise ValueError("invalid JPEG marker")
            marker = handle.read(1)
            while marker == b"\xff":
                marker = handle.read(1)
            if not marker or marker[0] in (0xD9, 0xDA):
                raise ValueError("no JPEG dimensions")
            if marker[0] in (0x01, *range(0xD0, 0xD8)):
                continue
            raw = handle.read(2)
            if len(raw) != 2:
                raise ValueError("truncated JPEG")
            length = struct.unpack(">H", raw)[0]
            if length < 2:
                raise ValueError("invalid JPEG segment length")
            if marker[0] in sof:
                raw = handle.read(5)
                if length < 7 or len(raw) != 5:
                    raise ValueError("truncated JPEG dimensions")
                height, width = struct.unpack(">HH", raw[1:])
                if width == 0 or height == 0:
                    raise ValueError("zero JPEG dimensions")
                return width, height
            handle.seek(length - 2, 1)


def load_metadata(base):
    with (base / "indonesian_subject_splits.csv").open(newline="") as handle:
        splits = {}
        for row in csv.DictReader(handle):
            sid, split = row["subject_id"], row["split"]
            if sid in splits or split not in {"train", "validation", "test"}:
                raise ValueError(f"Invalid/duplicate subject split: {sid}")
            splits[sid] = split
    videos = {}
    with (base / "indonesian_paired_manifest.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            name = row["video_name"]
            if name in videos or splits.get(row["subject_id"]) != row["split"]:
                raise ValueError(f"Duplicate video or inconsistent split: {name}")
            videos[name] = row
    for stem in PILOT:
        row = videos[stem + ".mp4"]
        sid, language, condition, _ = stem.split("_")
        if (row["subject_id"], row["language"], row["condition"]) != (sid, language, condition):
            raise ValueError(f"Manifest identity mismatch: {stem}")
    return videos


def eye_features(points, eye, width, height):
    corners, pairs, iris = EYES[eye]
    result = {f"{eye}_{key}": NAN for key in ("ear", "iris_x", "iris_y")}
    flags = []

    def pixel(index):
        return points[index][0] * width, points[index][1] * height

    a, b = map(pixel, corners)
    dx, dy = b[0] - a[0], b[1] - a[1]
    span = math.hypot(dx, dy)
    if span <= EPS:
        return result, [f"{eye}_invalid_corner_geometry"]
    ux, uy = dx / span, dy / span
    vx, vy = -uy, ux
    if vy < 0:
        vx, vy = -vx, -vy

    def vertical(point):
        return (point[0] - a[0]) * vx + (point[1] - a[1]) * vy

    lids = [(pixel(upper), pixel(lower)) for upper, lower in pairs]
    ear = sum(math.dist(upper, lower) for upper, lower in lids) / (len(lids) * span)
    center = pixel(iris)
    iris_x = ((center[0] - a[0]) * ux + (center[1] - a[1]) * uy) / span
    upper_y = sum(vertical(upper) for upper, _ in lids) / len(lids)
    gaps = [vertical(lower) - vertical(upper) for upper, lower in lids]
    gap = sum(gaps) / len(gaps)
    result.update({f"{eye}_ear": ear, f"{eye}_iris_x": iris_x})
    if min(gaps) <= EPS:
        flags.append(f"{eye}_invalid_lid_geometry")
    else:
        result[f"{eye}_iris_y"] = (vertical(center) - upper_y) / gap
    for key, value in result.items():
        if math.isfinite(value) and not 0 <= value <= 1:
            flags.append(f"{key}_out_of_range")
        elif not math.isnan(value) and not math.isfinite(value):
            result[key] = NAN
            flags.append(f"{key}_nonfinite")
    return result, flags


def make_row(record, metadata, path, base):
    match = re.fullmatch(r"frame_(\d+)\.jpg", record["frame"])
    timestamp = record["timestamp_ms"]
    if (not match or type(timestamp) not in (int, float)
            or not math.isfinite(timestamp) or timestamp < 0
            or type(record["detected"]) is not bool):
        raise ValueError("invalid frame, timestamp, or detection field")
    row = {key: metadata[key] for key in ("subject_id", "condition", "video_name", "split")}
    row.update(landmark_file=path.name, frame=record["frame"],
               frame_index=int(match[1]), timestamp_ms=timestamp,
               detected=record["detected"], width=NAN, height=NAN)
    row.update(dict.fromkeys(FEATURES, NAN))
    flags = []
    stem = metadata["video_name"].removesuffix(".mp4")
    try:
        row["width"], row["height"] = jpeg_size(
            base / "pilot/frames_5fps" / stem / record["frame"])
    except (OSError, ValueError) as exc:
        flags.append("image_dimensions_unavailable")
        # Preserve the row; do not guess a size from another frame/video.
    points = record.get("landmarks")
    if not record["detected"]:
        flags.append("missing_detection")
    elif (not isinstance(points, list) or len(points) != 478
          or any(not isinstance(p, list) or len(p) != 3
                 or any(type(v) not in (int, float) or not math.isfinite(v) for v in p)
                 for p in points)):
        flags.append("invalid_landmarks")
    elif "image_dimensions_unavailable" not in flags:
        used = {i for corners, pairs, iris in EYES.values()
                for i in (*corners, *(i for pair in pairs for i in pair), iris)}
        if any(not 0 <= points[i][axis] <= 1 for i in used for axis in (0, 1)):
            flags.append("eye_landmarks_out_of_image")
        for eye in EYES:
            features, eye_flags = eye_features(points, eye, row["width"], row["height"])
            row.update(features)
            flags.extend(eye_flags)
    row.update(quality_ok=not flags, quality_flags=";".join(flags))
    return row


def extract(base, staged):
    metadata = load_metadata(base)
    counts = Counter()
    with staged.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        for stem in PILOT:
            path = base / "pilot/landmarks_5fps" / (stem + ".jsonl.gz")
            previous_frame = previous_time = -1
            video_rows = 0
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    try:
                        row = make_row(json.loads(line), metadata[stem + ".mp4"], path, base)
                        if row["frame_index"] <= previous_frame or row["timestamp_ms"] <= previous_time:
                            raise ValueError("non-increasing frame index or timestamp")
                        previous_frame, previous_time = row["frame_index"], row["timestamp_ms"]
                    except (ValueError, KeyError, TypeError) as exc:
                        raise ValueError(f"{path.name}:{line_number}: {exc}") from exc
                    writer.writerow(row)
                    video_rows += 1
                    counts["rows"] += 1
                    counts["detected"] += row["detected"]
                    counts["quality_ok"] += row["quality_ok"]
                    counts.update(row["quality_flags"].split(";") if row["quality_flags"] else [])
            if not video_rows:
                raise ValueError(f"Empty landmark file: {path}")
            print(f"{path.name}: {video_rows} rows", flush=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path,
                        help="Default: BASE/pilot/features_5fps/eye_features.csv; must not exist")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Run extraction in a Slurm allocation, not on the login node")
    base = args.base.resolve()
    destination = (args.output or base / "pilot/features_5fps/eye_features.csv").resolve()
    if destination.exists():
        parser.error(f"Refusing to overwrite: {destination}")
    local = Path(tempfile.mkdtemp(prefix="ccv2_eye_features_", dir="/tmp"))
    partial = None
    try:
        staged = local / "eye_features.csv"
        counts = extract(base, staged)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".partial",
                                    dir=destination.parent)
        partial = Path(name)
        with os.fdopen(fd, "wb") as target, staged.open("rb") as source:
            shutil.copyfileobj(source, target)
            target.flush()
            os.fsync(target.fileno())
        # Atomic, fails if another invocation already published this filename.
        os.link(partial, destination)
        partial.unlink()
        partial = None
        print(json.dumps(dict(sorted(counts.items())), sort_keys=True), flush=True)
        print(f"Saved: {destination}", flush=True)
    except BaseException:
        print(f"Extraction/copy failed; local staging retained at {local}", flush=True)
        if partial is not None:
            partial.unlink(missing_ok=True)
        raise
    else:
        shutil.rmtree(local)


if __name__ == "__main__":
    main()
