#!/usr/bin/env python3
"""Four-video v2 extraction, preserving v1 and all sampled frame records.

Provisional fixed gates (pixels): mean signed aperture > max(1, .02*width),
and every signed eyelid-pair gap > max(.5, .01*width). Reversed/crossed pairs
are invalid; mixed signed gaps additionally indicate inconsistent geometry.
Both iris coordinates are unavailable on small/invalid apertures because an
occluded iris is unreliable. Otherwise reject each out-of-range coordinate
individually. Preserve valid EAR, including zero/near-zero closure values.
No clipping, denominator flooring, fitting, interpolation, or temporal pooling.

Adds pixel-space geometry columns so validation can audit the gates without
re-reading landmarks. NaN denotes unavailable geometry. Requires Slurm, stages
in node-local /tmp, and publishes only eye_features_v2.csv without overwrites.
"""

import argparse
from collections import Counter
import csv
import gzip
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

from ccv2.features import eyes_v1 as v1

VERSION = "2"
GEOMETRY_KEYS = ("eye_width_px", "lid_gap_1_px", "lid_gap_2_px", "lid_gap_3_px",
                 "aperture_px", "aperture_threshold_px", "pair_gap_threshold_px")
GEOMETRY_FIELDS = tuple(f"{eye}_{key}" for eye in v1.EYES for key in GEOMETRY_KEYS)
FIELDS = (*v1.FIELDS, "feature_version", *GEOMETRY_FIELDS)


def eye_features(points, eye, width, height):
    values, old_flags = v1.eye_features(points, eye, width, height)
    flags = []
    geometry = dict.fromkeys((f"{eye}_{key}" for key in GEOMETRY_KEYS), v1.NAN)
    corners, pairs, _ = v1.EYES[eye]

    def pixel(index):
        return points[index][0] * width, points[index][1] * height

    a, b = map(pixel, corners)
    span = math.dist(a, b)
    if not math.isfinite(span) or span <= v1.EPS:
        return dict.fromkeys(values, v1.NAN), [f"{eye}_invalid_corner_geometry"], geometry
    u = ((b[0] - a[0]) / span, (b[1] - a[1]) / span)
    v = (-u[1], u[0])
    if v[1] < 0:
        v = (-v[0], -v[1])
    gaps = []
    for upper, lower in pairs:
        up, lo = pixel(upper), pixel(lower)
        gaps.append((lo[0] - up[0]) * v[0] + (lo[1] - up[1]) * v[1])
    gap = sum(gaps) / len(gaps)
    threshold, pair_threshold = max(1., .02 * span), max(.5, .01 * span)
    geometry.update(zip((f"{eye}_{key}" for key in GEOMETRY_KEYS),
                        (span, *gaps, gap, threshold, pair_threshold)))
    if not all(math.isfinite(g) for g in gaps):
        flags.append(f"{eye}_invalid_lid_geometry")
    else:
        if min(gaps) <= v1.EPS:
            flags.append(f"{eye}_invalid_lid_geometry")
        if min(gaps) <= 0 < max(gaps):
            flags.append(f"{eye}_inconsistent_lid_geometry")
        if gap <= threshold:
            flags.append(f"{eye}_small_eye_aperture")
        if min(gaps) <= pair_threshold:
            flags.append(f"{eye}_small_lid_pair_gap")
    reject_geometry = bool(flags)
    for key, value in values.items():
        if not math.isfinite(value):
            # Geometry flags already explain unavailable iris values from v1.
            if key.endswith("_ear") or not reject_geometry:
                flags.append(f"{key}_nonfinite")
            values[key] = v1.NAN
        elif not 0 <= value <= 1:
            flags.append(f"{key}_out_of_range")
            values[key] = v1.NAN
        if reject_geometry and "_iris_" in key:
            values[key] = v1.NAN
    # Keep rejection reasons even when geometry also makes coordinates unavailable.
    flags.extend(flag for flag in old_flags if flag.endswith("_out_of_range"))
    return values, list(dict.fromkeys(flags)), geometry


def make_row(record, metadata, path, base):
    row = v1.make_row(record, metadata, path, base)
    row["feature_version"] = VERSION
    row.update(dict.fromkeys(GEOMETRY_FIELDS, v1.NAN))
    base_flags = row["quality_flags"].split(";") if row["quality_flags"] else []
    unavailable = {"missing_detection", "invalid_landmarks", "image_dimensions_unavailable"}
    if unavailable.intersection(base_flags):
        return row
    # Recompute only the eye-specific results; preserve v1 metadata/global flags.
    flags = [flag for flag in base_flags if not flag.startswith(("right_", "left_"))]
    for eye in v1.EYES:
        values, eye_flags, geometry = eye_features(
            record["landmarks"], eye, row["width"], row["height"])
        row.update(values)
        row.update(geometry)
        flags.extend(eye_flags)
    row.update(quality_ok=not flags, quality_flags=";".join(flags))
    return row


def extract(base, staged):
    metadata = v1.load_metadata(base)
    # Reference identity/order/metadata against the immutable v1 CSV before
    # publication. This also enforces exactly 2146 records in the pilot.
    with (base / "pilot/features_5fps/eye_features.csv").open(newline="") as handle:
        reference = list(csv.DictReader(handle))
    if len(reference) != 2146:
        raise ValueError("Expected 2146 rows in reference v1 CSV")
    identity = ("subject_id", "condition", "video_name", "split", "landmark_file",
                "frame", "frame_index", "timestamp_ms", "detected", "width", "height")
    counts = Counter()
    with staged.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for stem in v1.PILOT:
            path = base / "pilot/landmarks_5fps" / (stem + ".jsonl.gz")
            previous_frame = previous_time = -1
            with gzip.open(path, "rt") as source:
                for line_number, line in enumerate(source, 1):
                    try:
                        row = make_row(json.loads(line), metadata[stem + ".mp4"], path, base)
                        if row["frame_index"] <= previous_frame or row["timestamp_ms"] <= previous_time:
                            raise ValueError("Non-increasing frame/timestamp")
                        previous_frame, previous_time = row["frame_index"], row["timestamp_ms"]
                        position = counts["rows"]
                        if position >= len(reference) or any(
                                str(row[key]) != reference[position][key] for key in identity):
                            raise ValueError("v1/v2 row order or metadata mismatch")
                    except (ValueError, KeyError, TypeError) as exc:
                        raise ValueError(f"{path.name}:{line_number}: {exc}") from exc
                    writer.writerow(row)
                    counts["rows"] += 1
                    counts["detected"] += row["detected"]
                    counts["quality_ok"] += row["quality_ok"]
                    counts.update(row["quality_flags"].split(";") if row["quality_flags"] else [])
    if counts["rows"] != len(reference):
        raise ValueError("v2 record count does not match v1")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=v1.BASE)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Run in a Slurm compute allocation, not on the login node")
    destination = args.base / "pilot/features_5fps/eye_features_v2.csv"
    if destination.exists():
        parser.error(f"Refusing to overwrite: {destination}")
    local = Path(tempfile.mkdtemp(prefix="ccv2_eye_v2_", dir="/tmp"))
    partial = None
    try:
        staged = local / destination.name
        counts = extract(args.base, staged)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=".eye_features_v2.", suffix=".partial", dir=destination.parent)
        partial = Path(name)
        with os.fdopen(fd, "wb") as target, staged.open("rb") as source:
            shutil.copyfileobj(source, target)
            target.flush()
            os.fsync(target.fileno())
        os.link(partial, destination)  # Atomic publication, never replace.
        partial.unlink()
        partial = None
        print(json.dumps(dict(sorted(counts.items())), sort_keys=True), flush=True)
        print(f"Saved: {destination}", flush=True)
    except BaseException:
        print(f"Failure; local staging retained at {local}", flush=True)
        if partial is not None:
            partial.unlink(missing_ok=True)
        raise
    else:
        shutil.rmtree(local)


if __name__ == "__main__":
    main()
