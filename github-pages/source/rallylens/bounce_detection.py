"""Detect candidate downward-to-upward reversals in image coordinates.

A candidate is a motion reversal, not proof of ground contact. In image
coordinates positive Y points down. Only observed ball positions are used.
"""
from math import isfinite, sqrt


def _line_fit(samples):
    """Return slope, intercept and RMS error for (time, y) samples."""
    mean_t = sum(t for t, _ in samples) / len(samples)
    mean_y = sum(y for _, y in samples) / len(samples)
    variance = sum((t - mean_t) ** 2 for t, _ in samples)
    if variance == 0:
        return None
    slope = sum((t - mean_t) * (y - mean_y) for t, y in samples) / variance
    intercept = mean_y - slope * mean_t
    error = sqrt(sum((y - (intercept + slope * t)) ** 2
                     for t, y in samples) / len(samples))
    return slope, intercept, error


def _smooth_error(samples):
    """Squared error of a quadratic flight model, using orthogonal bases."""
    times = [t for t, _ in samples]
    values = [y for _, y in samples]
    mean_t = sum(times) / len(times)
    centered = [t - mean_t for t in times]
    mean_square = sum(t * t for t in centered) / len(times)
    square = [t * t - mean_square for t in centered]
    projection = sum(a * b for a, b in zip(square, centered)) / sum(t * t for t in centered)
    quadratic = [a - projection * b for a, b in zip(square, centered)]
    mean_y = sum(values) / len(values)
    residual = [y - mean_y for y in values]
    for basis in (centered, quadratic):
        norm = sum(b * b for b in basis)
        if norm > 1e-20:
            coefficient = sum(a * b for a, b in zip(residual, basis)) / norm
            residual = [a - coefficient * b for a, b in zip(residual, basis)]
    return sum(v * v for v in residual)


def find_bounce_candidates(ball, fps, width, height, sensitivity=0.30):
    """Propose vertical reversals supported by observations on both sides.

    Sensitivity is a strictness threshold: smaller values admit noisier
    tracks. Racket contacts can still resemble bounces and need review.
    """
    if not all(isfinite(v) and v > 0 for v in (fps, width, height)):
        raise ValueError("FPS and image dimensions must be finite and positive.")
    if not isfinite(sensitivity) or not 0 <= sensitivity <= 1:
        raise ValueError("Sensitivity must be between 0 and 1.")

    positions = {}
    for point in ball:
        if point.get("source") != "detected":
            continue
        try:
            frame = int(point["frame"])
            x, y = float(point["x"]), float(point["y"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if frame >= 0 and isfinite(x) and isfinite(y) and 0 <= x < width and 0 <= y < height:
            positions[frame] = (x, y)

    # Time-based windows work across different video frame rates.
    radius = max(3, min(12, round(fps * 0.12)))
    max_gap = max(2, round(fps * 0.04))
    min_speed = height * (0.06 + 0.20 * sensitivity)  # pixels / second
    min_change = height * (0.0015 + 0.005 * sensitivity)
    candidates = []

    for frame in sorted(positions):
        x, y = positions[frame]
        left = [(f, positions[f][1]) for f in range(max(0, frame - radius), frame)
                if f in positions]
        right = [(f, positions[f][1]) for f in range(frame + 1, frame + radius + 1)
                 if f in positions]
        if len(left) < 2 or len(right) < 2:
            continue
        frames = [f for f, _ in left] + [frame] + [f for f, _ in right]
        if any(b - a > max_gap for a, b in zip(frames, frames[1:])):
            continue
        # Both sides must span enough time to establish a direction.
        if frame - left[0][0] < radius * 0.6 or right[-1][0] - frame < radius * 0.6:
            continue

        before = [((f - frame) / fps, v) for f, v in left] + [(0.0, y)]
        after = [(0.0, y)] + [((f - frame) / fps, v) for f, v in right]
        incoming, intercept_in, error_in = _line_fit(before)
        outgoing, intercept_out, error_out = _line_fit(after)
        # Positive image Y is downward. Both directions must be established.
        if incoming < min_speed or outgoing > -min_speed:
            continue
        drop = y - left[0][1]
        rise = y - right[-1][1]
        if min(drop, rise) < min_change:
            continue
        # The proposed contact should be close to the observed Y maximum.
        if max(v for _, v in left + right) > y + min_change * 0.5:
            continue
        # Reject irregular tracks whose fitted lines poorly explain the turn.
        error = max(error_in, error_out, abs(intercept_in - intercept_out))
        if error > min(drop, rise) * (0.65 - 0.30 * sensitivity):
            continue
        # Smooth flight can also turn in image space. Require the two-line
        # reversal to explain the observations better than a smooth parabola.
        samples = before[:-1] + after
        smooth_error = _smooth_error(samples)
        split_error = error_in ** 2 * len(before) + error_out ** 2 * len(after)
        if smooth_error <= 1e-9:
            continue
        improvement = 1 - split_error / smooth_error
        if improvement < 0.15 + 0.45 * sensitivity:
            continue
        strength = min(incoming, -outgoing) / height
        quality = max(0.0, 1.0 - error / min(drop, rise))
        candidates.append({"frame": frame, "x": x, "y": y,
                           "score": strength * quality * improvement})

    # Retain one proposal per reversal.
    selected = []
    gap = max(1, round(fps * 0.18))
    for candidate in sorted(candidates, key=lambda c: (-c["score"], c["frame"])):
        if all(abs(candidate["frame"] - c["frame"]) >= gap for c in selected):
            selected.append(candidate)
    return sorted(selected, key=lambda c: c["frame"])
