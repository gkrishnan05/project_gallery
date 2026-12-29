"""Event-window features for supervised ball-contact classification."""
import math

import numpy as np

CLASSES = ("bounce", "racket", "other")


def event_centers(frame_count, fps):
    """One possible event per short time bin, independent of rule detector."""
    stride = max(1, round(fps * 0.06))
    return range(0, frame_count, stride)


def make_features(points, center, fps, width, height, radius_seconds=0.20):
    """Use observed TrackNet positions only. Missing measurements stay NaN."""
    if min(fps, width, height) <= 0:
        raise ValueError("FPS and dimensions must be positive")
    radius = max(3, round(fps * radius_seconds))
    by_frame = {}
    for p in points:
        if p.get("source") != "detected":
            continue
        try:
            f, x, y = int(p["frame"]), float(p["x"]), float(p["y"])
        except (KeyError, ValueError, TypeError, OverflowError):
            continue
        if abs(f - center) <= radius and math.isfinite(x) and math.isfinite(y) and 0 <= x < width and 0 <= y < height:
            by_frame[f] = (x / width, y / height, p.get("confidence"))
    rows = [(f, *v) for f, v in sorted(by_frame.items())]
    nan = float("nan")
    out = {"fps": float(fps), "n_observed": len(rows),
           "coverage": len(rows) / (2 * radius + 1),
           "center_observed": int(center in by_frame)}
    center_row = by_frame.get(center)
    out["center_x"] = center_row[0] if center_row else nan
    out["center_y"] = center_row[1] if center_row else nan

    def confidence(rows):
        values = []
        for r in rows:
            try:
                v = float(r[3])
                if math.isfinite(v):
                    values.append(v)
            except (TypeError, ValueError):
                pass
        return float(np.mean(values)) if values else nan

    out["confidence_mean"] = confidence(rows)
    sides = {"pre": [r for r in rows if r[0] <= center],
             "post": [r for r in rows if r[0] >= center]}
    velocities = {}
    for name, side in sides.items():
        out[name + "_count"] = len(side)
        out[name + "_confidence"] = confidence(side)
        for key in ("vx", "vy", "ax", "ay", "speed", "fit_error"):
            out[name + "_" + key] = nan
        if len(side) < 2:
            continue
        t = np.array([(r[0] - center) / fps for r in side])
        xy = np.array([[r[1], r[2]] for r in side])
        linear = np.linalg.lstsq(np.column_stack([np.ones(len(t)), t]), xy, rcond=None)[0]
        v = linear[1]
        velocities[name] = v
        out[name + "_vx"], out[name + "_vy"] = map(float, v)
        out[name + "_speed"] = float(np.linalg.norm(v))
        out[name + "_fit_error"] = float(np.sqrt(np.mean((xy - (linear[0] + t[:, None] * v)) ** 2)))
        if len(side) >= 3:
            quadratic = np.linalg.lstsq(np.column_stack([np.ones(len(t)), t, t*t]), xy, rcond=None)[0]
            out[name + "_ax"], out[name + "_ay"] = map(float, 2 * quadratic[2])
    for key in ("delta_vx", "delta_vy", "speed_ratio", "turn_cosine"):
        out[key] = nan
    if len(velocities) == 2:
        a, b = velocities["pre"], velocities["post"]
        out["delta_vx"], out["delta_vy"] = map(float, b - a)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        out["speed_ratio"] = float(nb / max(na, 1e-8))
        if na * nb > 1e-12:
            out["turn_cosine"] = float(np.clip(np.dot(a, b) / (na * nb), -1, 1))
    gaps = [b[0] - a[0] for a, b in zip(rows, rows[1:])]
    out["max_gap_seconds"] = max(gaps) / fps if gaps else nan
    out["vertical_range"] = max(r[2] for r in rows) - min(r[2] for r in rows) if rows else nan
    out["horizontal_range"] = max(r[1] for r in rows) - min(r[1] for r in rows) if rows else nan
    return out
