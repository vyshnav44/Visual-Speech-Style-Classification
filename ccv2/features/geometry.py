"""Pinned canonical geometry adapter; no inference and no source writes.

Schema references and license provenance are documented in README.md. Canonical
metadata IDs are zero-based MediaPipe IDs; OBJ face indexing is not involved.
"""

import hashlib
from pathlib import Path
import struct
import zipfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TASK_HASH = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
ENTRY = "geometry_pipeline_metadata_landmarks.binarypb"
ENTRY_HASH = "bdbcda96dfcb7da883da124aaa2c55dee49770d934f0fcc71747f8c21bdc75b4"
SIX = (1, 152, 33, 263, 61, 291)
SUPPORT = (4, 6, 10, 33, 54, 67, 117, 119, 121, 127, 129, 132, 133, 136, 143, 147,
           198, 205, 263, 284, 297, 346, 348, 350, 356, 358, 361, 362, 365, 372, 376, 420, 425)
Q = np.diag((1., -1., -1.))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def varint(data, offset):
    value = 0
    for shift in range(0, 70, 7):
        if offset >= len(data):
            raise ValueError("Truncated varint")
        byte = data[offset]
        offset += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, offset
    raise ValueError("Invalid varint")


def fields(data):
    offset = 0
    while offset < len(data):
        tag, offset = varint(data, offset)
        number, wire = tag >> 3, tag & 7
        if not number:
            raise ValueError("Invalid field number")
        if wire == 0:
            value, offset = varint(data, offset)
        else:
            if wire == 2:
                size, offset = varint(data, offset)
            elif wire in (1, 5):
                size = 8 if wire == 1 else 4
            else:
                raise ValueError("Unsupported protobuf wire type")
            if offset + size > len(data):
                raise ValueError("Truncated protobuf field")
            value, offset = data[offset:offset+size], offset+size
        yield number, wire, value


def load_asset(task=None):
    task = Path(task or ROOT / "models/face_landmarker.task")
    if digest(task) != TASK_HASH:
        raise ValueError("Task SHA-256 mismatch; asset changes require a new experiment version")
    with zipfile.ZipFile(task) as archive:
        data = archive.read(ENTRY)
    if hashlib.sha256(data).hexdigest() != ENTRY_HASH:
        raise ValueError("Canonical metadata SHA-256 mismatch")
    outer = list(fields(data))
    meshes = [v for n, w, v in outer if n == 1 and w == 2]
    if len(meshes) != 1:
        raise ValueError("Expected one mesh")
    vertices, indices, basis = [], [], []
    for n, w, value in fields(meshes[0]):
        if n in (1, 2) and value != 0:
            raise ValueError("Expected VERTEX_PT/TRIANGLE")
        if n == 3:
            if w not in (2, 5) or len(value) % 4:
                raise ValueError("Malformed vertex buffer")
            vertices.extend(struct.unpack("<" + "f"*(len(value)//4), value))
        if n == 4:
            if w == 0:
                indices.append(value)
            elif w == 2:
                offset = 0
                while offset < len(value):
                    index, offset = varint(value, offset)
                    indices.append(index)
            else:
                raise ValueError("Malformed index buffer")
    for n, w, value in outer:
        if n == 2 and w == 2:
            record = {i: (j, k) for i, j, k in fields(value)}
            basis.append((record[1][1], struct.unpack("<f", record[2][1])[0]))
    native = np.asarray(vertices, dtype=np.float64).reshape(-1, 5)[:, :3].copy()
    if (native.shape != (468, 3) or not np.isfinite(native).all() or len(indices) != 898*3
            or min(indices) != 0 or max(indices) != 467 or tuple(i for i, _ in basis) != SUPPORT
            or not all(np.isfinite(w) and w > 0 for _, w in basis)):
        raise ValueError("Pinned canonical topology/basis invariants failed")
    model = np.ascontiguousarray((native - native[1]) @ Q.T)
    verify_model(model)
    # Prevent accidental in-place mutation across arms/frames.
    native.setflags(write=False)
    model.setflags(write=False)
    return native, model, basis


def verify_model(model):
    if not np.allclose(Q.T @ Q, np.eye(3)) or np.linalg.det(Q) != 1:
        raise ValueError("Adapter must be a proper rotation")
    if (not np.allclose(model[1], 0) or not model[33, 0] < 0 < model[263, 0]
            or not model[152, 1] > 0 or not model[33, 1] < 0
            or not model[33, 2] > 0 or not np.allclose(model[33, 0], -model[263, 0])):
        raise ValueError("Landmark correspondence/chirality assertions failed")
    for ids in (SIX, SUPPORT):
        if np.linalg.matrix_rank(model[list(ids)] - model[list(ids)].mean(axis=0)) != 3:
            raise ValueError("Pose support must be nonplanar")


def heldout_support(model):
    """Asset-only 4x4 spatial strata, two central vertices per nonempty tile.

    Excludes ALL fitting/common-six IDs. Never used in fitting, candidate
    selection, QC, or model/threshold selection on pilot evaluation frames.
    """
    excluded = set(SIX) | set(SUPPORT)
    xy = model[:, :2]
    lo, extent = xy.min(axis=0), np.ptp(xy, axis=0)
    tiles = np.minimum(3, ((xy-lo)/extent*4).astype(int))
    chosen, regions = [], {}
    for y in range(4):
        for x in range(4):
            ids = [i for i in range(468) if i not in excluded and tuple(tiles[i]) == (x, y)]
            center = lo + extent * ((x+.5)/4, (y+.5)/4)
            ids.sort(key=lambda i: (float(np.sum(((xy[i]-center)/extent)**2)), i))
            for i in ids[:2]:
                chosen.append(i)
                regions[i] = f"tile_{x}_{y}"
    if not chosen or set(chosen) & excluded:
        raise ValueError("Invalid held-out support")
    return tuple(chosen), regions


def camera(width, height):
    if not all(np.isfinite(v) and v > 0 and float(v).is_integer() for v in (width, height)):
        raise ValueError("Invalid dimensions")
    f = float(max(width, height))
    return np.array(((f, 0., (width-1)/2), (0., f, (height-1)/2), (0., 0., 1.)))


def rotation(pitch, yaw, roll):
    a, b, c = np.radians((pitch, yaw, roll))
    rx = np.array(((1, 0, 0), (0, np.cos(a), -np.sin(a)), (0, np.sin(a), np.cos(a))))
    ry = np.array(((np.cos(b), 0, np.sin(b)), (0, 1, 0), (-np.sin(b), 0, np.cos(b))))
    rz = np.array(((np.cos(c), -np.sin(c), 0), (np.sin(c), np.cos(c), 0), (0, 0, 1)))
    return rz @ ry @ rx


def euler(r):
    return np.degrees((np.arctan2(r[2, 1], r[2, 2]), np.arcsin(np.clip(-r[2, 0], -1, 1)),
                       np.arctan2(r[1, 0], r[0, 0])))


def geodesic(a, b):
    r = a.T @ b
    sine = np.linalg.norm((r[2, 1]-r[1, 2], r[0, 2]-r[2, 0], r[1, 0]-r[0, 1]))/2
    return float(np.degrees(np.arctan2(sine, np.clip((np.trace(r)-1)/2, -1, 1))))


def preflight(model):
    """Synthetic verification BEFORE any real-frame fit. No data writes."""
    verify_model(model)
    for angles in ((10., 0., 0.), (0., 10., 0.), (0., 0., 10.)):
        r = rotation(*angles)
        if not np.allclose(euler(r), angles, atol=1e-9):
            raise ValueError("Euler sign/ordering failure")
    if not ((-rotation(10, 0, 0)[:, 2])[1] > 0 and (-rotation(0, 10, 0)[:, 2])[0] < 0
            and rotation(0, 0, 10)[1, 0] > 0):
        raise ValueError("Physical axis sign failure")
    for width, height in ((1080, 1920), (1920, 1080)):
        r = rotation(12, -20, 9)
        points = cv2.projectPoints(model[list(SUPPORT)], cv2.Rodrigues(r)[0],
                                  np.array((1.5, -.7, 65.)), camera(width, height), np.zeros(5))[0]
        ok, rv, tv = cv2.solvePnP(model[list(SUPPORT)], points, camera(width, height), np.zeros(5), flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            raise ValueError("Synthetic initializer failed")
        ok, rv, tv = cv2.solvePnP(model[list(SUPPORT)], points, camera(width, height), np.zeros(5), rv, tv,
                                 useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or geodesic(r, cv2.Rodrigues(rv)[0]) > 1e-4:
            raise ValueError("Synthetic convention/recovery failure")
    return dict(model_topology=True, proper_rotation=True, axis_signs=True, portrait_landscape_recovery=True)
