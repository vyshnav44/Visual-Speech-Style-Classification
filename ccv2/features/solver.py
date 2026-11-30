"""Label-blind B/C/D solver and raw candidate diagnostics. No I/O or warm starts."""

import math

import cv2
import numpy as np

from ccv2.features import geometry as g

CONFIG = dict(experiment_version="head_pose_v2_v1", camera="f=max(W,H); center=(W-1,H-1)/2; distortion=0",
              cluster_radius_deg=1., ambiguity_separation_deg=10., ambiguity_relative_cost_gap=.10,
              objective_ratio_epsilon=1e-12, pitch_offsets_deg=[-15., 0., 15.], yaw_offsets_deg=[-30., 0., 30.],
              min_eye_span_px=10., min_image_svd_ratio=.05, common6_floor_px=3., common6_eye_fraction=.08,
              max_pitch_deg=75., max_yaw_deg=75., max_roll_deg=90., min_cos_yaw=.01,
              shared_qc="historical common-six residual gate, separate from fitting objective; no heldout QC",
              weights="uniform; metadata Procrustes weights NOT applied", smoothing=False,
              thresholds="provisional, frozen before pilot execution; no condition-label optimization")
POSE_FIELDS = ("pitch_deg", "yaw_deg", "roll_deg", "rvec_x", "rvec_y", "rvec_z", "tvec_x", "tvec_y", "tvec_z")


def initialize():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)


def new_result(arm):
    result = dict.fromkeys(POSE_FIELDS, float("nan"))
    result.update(arm=arm, pose_valid=False, geometry_qc_valid=False, quality_flags="", selected_seed="",
                  candidate_attempts=0, successful_candidates=0, fit_rmse_px=float("nan"),
                  common6_rmse_px=float("nan"), heldout_rmse_px=float("nan"), heldout_available=0,
                  eye_span_px=float("nan"), common6_threshold_px=float("nan"))
    result.update(candidate_diagnostics([]))
    return result


def rmse(values):
    return float(np.sqrt(np.mean(np.square(values)))) if len(values) else float("nan")


def rotation_of(candidate):
    return cv2.Rodrigues(np.asarray(candidate["rvec"], dtype=float).reshape(3))[0]


def evaluate(model, support, heldout, xy, k, rv, tv, eye_span):
    """Keep optimizer output before QC. Residuals carry roles, not fitted weights."""
    rv, tv = np.asarray(rv).reshape(3).copy(), np.asarray(tv).reshape(3).copy()
    result = dict(rvec=rv, tvec=tv, success=True, finite=False, physical=False,
                  angles_deg=None, objective=float("nan"), residuals=[], qc_flags=[],
                  fit_rmse_px=float("nan"), common6_rmse_px=float("nan"),
                  heldout_rmse_px=float("nan"), heldout_available=0, min_depth=float("nan"))
    if not np.isfinite(rv).all() or not np.isfinite(tv).all():
        result["qc_flags"] = ["nonfinite_solution"]
        return result
    r = cv2.Rodrigues(rv)[0]
    depth = (r @ model.T + tv[:, None])[2]
    angles = g.euler(r)
    projected = cv2.projectPoints(model, rv, tv, k, np.zeros(5))[0].reshape(-1, 2)
    if not np.isfinite(projected).all() or not np.isfinite(angles).all():
        result["qc_flags"] = ["nonfinite_solution"]
        return result
    result.update(finite=True, angles_deg=angles, min_depth=float(np.min(depth)), physical=bool(np.min(depth) > 1e-6))
    errors = np.linalg.norm(projected-xy, axis=1)
    good = np.isfinite(xy).all(axis=1)
    image_w, image_h = 2*k[0, 2]+1, 2*k[1, 2]+1
    good &= (xy[:, 0] >= 0) & (xy[:, 0] <= image_w) & (xy[:, 1] >= 0) & (xy[:, 1] <= image_h)
    support_set, common_set, heldout_set = set(support), set(g.SIX), set(heldout)
    for i in sorted(support_set | common_set | heldout_set):
        result["residuals"].append(dict(landmark_id=i, fit=i in support_set, common6=i in common_set,
                                        heldout=i in heldout_set, available=bool(good[i]),
                                        observed_xy=xy[i].copy(), projected_xy=projected[i].copy(),
                                        residual_px=float(errors[i]) if good[i] else float("nan")))
    result["fit_rmse_px"] = rmse(errors[list(support)])
    result["objective"] = result["fit_rmse_px"]**2 / eye_span**2
    if all(good[i] for i in g.SIX):
        result["common6_rmse_px"] = rmse(errors[list(g.SIX)])
    else:
        result["qc_flags"].append("common6_unavailable")
    available_heldout = [i for i in heldout if good[i]]
    result["heldout_available"] = len(available_heldout)
    result["heldout_rmse_px"] = rmse(errors[available_heldout])
    if not result["physical"]:
        result["qc_flags"].append("behind_camera")
    if abs(np.linalg.det(r)-1) > 1e-8:
        result["qc_flags"].append("improper_rotation")
    pitch, yaw, roll = angles
    if abs(pitch) > CONFIG["max_pitch_deg"] or abs(yaw) > CONFIG["max_yaw_deg"] or abs(roll) > CONFIG["max_roll_deg"]:
        result["qc_flags"].append("implausible_orientation")
    if abs(math.cos(math.radians(yaw))) < CONFIG["min_cos_yaw"]:
        result["qc_flags"].append("euler_singularity")
    threshold = max(CONFIG["common6_floor_px"], CONFIG["common6_eye_fraction"]*eye_span)
    if np.isfinite(result["common6_rmse_px"]) and result["common6_rmse_px"] > threshold:
        result["qc_flags"].append("excessive_common6_reprojection_error")
    return result


def candidate_diagnostics(candidates):
    """Objective-ordered greedy SO(3) clusters; fixed rules, no subject metadata."""
    usable = [c for c in candidates if c.get("finite") and c.get("physical") and np.isfinite(c["objective"])]
    usable.sort(key=lambda c: (c["objective"], c["seed_id"]))
    clusters = []
    for c in usable:
        found = next((i for i, rep in enumerate(clusters)
                      if g.geodesic(rotation_of(c), rotation_of(rep)) <= CONFIG["cluster_radius_deg"]), None)
        if found is None:
            found = len(clusters)
            clusters.append(c)
        c["cluster_id"] = found
    spread = max((g.geodesic(rotation_of(a), rotation_of(b)) for i, a in enumerate(usable)
                  for b in usable[i+1:]), default=0.) if usable else float("nan")
    separation = gap = relative = float("nan")
    if len(clusters) > 1:
        best, second = clusters[:2]
        separation = g.geodesic(rotation_of(best), rotation_of(second))
        gap = second["objective"]-best["objective"]
        relative = gap / max(best["objective"], CONFIG["objective_ratio_epsilon"])
    ambiguous = bool(np.isfinite(separation) and separation >= CONFIG["ambiguity_separation_deg"]
                     and relative <= CONFIG["ambiguity_relative_cost_gap"])
    return dict(physical_candidate_count=len(usable), cluster_count=len(clusters),
                max_rotation_spread_deg=spread, second_cluster_separation_deg=separation,
                objective_gap_abs=gap, objective_gap_rel=relative, ambiguous=ambiguous)


def fit_frame(landmarks, width, height, arm, model, heldout):
    if arm not in ("B", "C", "D"):
        raise ValueError("Only canonical experimental arms B/C/D are fitted")
    support = g.SIX if arm == "B" else g.SUPPORT
    raw = dict(arm=arm, support_ids=list(support), initializers=[], candidates=[], prechecks=[],
               solver_diagnostics="OpenCV exposes success/error; iteration counts and gradient norms are unavailable")
    result = new_result(arm)

    def finish(flags):
        diagnostics = candidate_diagnostics(raw["candidates"])
        result.update(diagnostics, quality_flags=";".join(dict.fromkeys(flags)))
        raw["selection"] = dict(result)
        return result, raw

    try:
        k = g.camera(width, height)
        all_points = np.asarray(landmarks, dtype=float)
        if all_points.shape != (478, 3):
            raise ValueError("Expected 478 xyz triples")
        xy = all_points[:468, :2] * (width, height)
    except (ValueError, TypeError):
        raw["prechecks"] = ["invalid_dimensions_or_landmarks"]
        return finish(raw["prechecks"])
    observed = np.ascontiguousarray(xy[list(support)])
    if not np.isfinite(observed).all() or np.any((observed < 0) | (observed > (width, height))):
        raw["prechecks"] = ["unavailable_fit_support"]
        return finish(raw["prechecks"])
    if not np.isfinite(xy[[33, 263]]).all():
        raw["prechecks"] = ["unavailable_eye_span"]
        return finish(raw["prechecks"])
    span = float(np.linalg.norm(xy[33]-xy[263]))
    result.update(eye_span_px=span, common6_threshold_px=max(3., .08*span))
    singular = np.linalg.svd(observed-observed.mean(axis=0), compute_uv=False)
    ratio = float(singular[1]/singular[0]) if singular[0] > 1e-9 else 0.
    raw["image_svd_ratio"] = ratio
    if span < CONFIG["min_eye_span_px"] or ratio < CONFIG["min_image_svd_ratio"]:
        raw["prechecks"] = ["degenerate_image_geometry"]
        return finish(raw["prechecks"])
    object_points = np.ascontiguousarray(model[list(support)])
    seeds = []
    try:
        ok, rv, tv = cv2.solvePnP(object_points, observed, k, np.zeros(5), flags=cv2.SOLVEPNP_EPNP)
        raw["initializers"].append(dict(method="EPNP", success=bool(ok), rvec=rv, tvec=tv))
        if ok and np.isfinite(rv).all() and np.isfinite(tv).all():
            seeds.append(("epnp", rv.copy(), tv.copy()))
    except cv2.error as exc:
        raw["initializers"].append(dict(method="EPNP", success=False, error=str(exc)))
    if arm == "D":
        try:
            sq = cv2.solvePnPGeneric(object_points, observed, k, np.zeros(5), flags=cv2.SOLVEPNP_SQPNP)
            raw["initializers"].append(dict(method="SQPNP", success=bool(sq[0]), rvecs=sq[1], tvecs=sq[2],
                                             library_reprojection=sq[3] if len(sq) > 3 else None))
            pairs = zip(sq[1], sq[2]) if sq[0] and sq[1] is not None and sq[2] is not None else ()
            ordered = sorted(pairs, key=lambda pair: tuple(np.round(np.r_[pair[0].reshape(3), pair[1].reshape(3)], 12)))
            seeds.extend((f"sqpnp_{i:02}", rv.copy(), tv.copy()) for i, (rv, tv) in enumerate(ordered)
                         if np.isfinite(rv).all() and np.isfinite(tv).all())
        except cv2.error as exc:
            raw["initializers"].append(dict(method="SQPNP", success=False, error=str(exc)))
        if seeds:
            _, base_rv, base_tv = seeds[0]
            base_r = cv2.Rodrigues(base_rv)[0]
            for yaw in CONFIG["yaw_offsets_deg"]:
                for pitch in CONFIG["pitch_offsets_deg"]:
                    if yaw == pitch == 0:
                        continue
                    r0 = cv2.Rodrigues(base_r @ g.rotation(pitch, yaw, 0))[0]
                    seeds.append((f"offset_y{yaw:+g}_p{pitch:+g}", r0, base_tv.copy()))
    for seed_id, rv, tv in seeds:
        start = dict(rvec=rv.copy(), tvec=tv.copy())
        try:
            ok, end_rv, end_tv = cv2.solvePnP(object_points, observed, k, np.zeros(5), rv.copy(), tv.copy(),
                                            useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
            if ok:
                candidate = evaluate(model, support, heldout, xy, k, end_rv, end_tv, span)
            else:
                candidate = dict(success=False, finite=False, physical=False, rvec=end_rv, tvec=end_tv,
                                 qc_flags=["solver_returned_false"])
        except cv2.error as exc:
            candidate = dict(success=False, finite=False, physical=False, error=str(exc), qc_flags=["solver_error"])
        candidate.update(seed_id=seed_id, start=start, iteration_count=None, cluster_id=None)
        raw["candidates"].append(candidate)
    result.update(candidate_attempts=len(seeds), successful_candidates=sum(c.get("finite", False) for c in raw["candidates"]))
    available = [c for c in raw["candidates"] if c.get("finite") and np.isfinite(c["objective"])]
    physical = [c for c in available if c["physical"]]
    if not available:
        return finish(["solver_failed"])
    selected = min(physical or available, key=lambda c: (c["objective"], c["seed_id"]))
    diagnostics = candidate_diagnostics(raw["candidates"])
    flags = list(selected["qc_flags"])
    result.update(geometry_qc_valid=not flags, selected_seed=selected["seed_id"],
                  **{k: selected[k] for k in ("fit_rmse_px", "common6_rmse_px", "heldout_rmse_px", "heldout_available")})
    if arm == "D" and diagnostics["ambiguous"]:
        flags.append("ambiguous_candidate_solutions")
    if not flags:
        result.update(zip(POSE_FIELDS, (*selected["angles_deg"], *selected["rvec"], *selected["tvec"])))
        result["pose_valid"] = True
    return finish(flags)
