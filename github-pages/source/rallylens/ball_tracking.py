from __future__ import annotations

from math import hypot

import cv2

from .ball import detect_ball_at_frame


def read_ball_frame(video_path, frame_index):
    """Read a specific video frame as RGB."""

    capture = cv2.VideoCapture(str(video_path))

    try:
        if not capture.isOpened():
            return None

        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()

        if not ok:
            return None

        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    finally:
        capture.release()


def predict_ball_position(history, frame_index):
    """Predict position from the last two known points."""

    last = history[-1]

    if len(history) < 2:
        return last["x"], last["y"]

    previous = history[-2]
    elapsed = last["frame"] - previous["frame"]

    if elapsed <= 0:
        return last["x"], last["y"]

    vx = (last["x"] - previous["x"]) / elapsed
    vy = (last["y"] - previous["y"]) / elapsed

    future = frame_index - last["frame"]

    return (
        last["x"] + vx * future,
        last["y"] + vy * future,
    )


def select_ball_candidate(
    candidates,
    history,
    frame_index,
    frame_diagonal,
    fps,
):
    """Choose a candidate consistent with recent ball movement."""

    if not candidates or not history:
        return None

    predicted_x, predicted_y = predict_ball_position(
        history,
        frame_index,
    )

    elapsed = (frame_index - history[-1]["frame"]) / fps

    # Initial tolerance for fast movement.
    max_distance = frame_diagonal * (0.012 + 1.5 * elapsed)

    best_candidate = None
    best_score = float("-inf")

    for candidate in candidates:
        distance = hypot(
            candidate["x"] - predicted_x,
            candidate["y"] - predicted_y,
        )

        if distance > max_distance:
            continue

        score = (
            0.25 * candidate["confidence"]
            - distance / max_distance
        )

        if score > best_score:
            best_score = score
            best_candidate = candidate

    return best_candidate


def track_ball_forward(
    video_path,
    mapping,
    start_frame,
    seed_x,
    seed_y,
    duration=0.5,
    stride=2,
):
    """Track the ball forward from a manually selected position."""

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError("Could not open the video.")

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0 or stride < 1:
            raise ValueError("Invalid frame rate or stride.")

        if not 0 <= start_frame < frame_count:
            raise ValueError("Starting frame is outside the video.")

        end_frame = min(
            frame_count - 1,
            start_frame + max(1, round(duration * fps)),
        )

        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        seed = {
            "frame": start_frame,
            "x": float(seed_x),
            "y": float(seed_y),
            "confidence": None,
            "source": "manual",
        }

        points = [seed]
        history = [seed]

        for frame_index in range(start_frame, end_frame + 1):
            ok, frame_bgr = capture.read()

            if not ok:
                break

            if frame_index == start_frame:
                continue

            if (frame_index - start_frame) % stride != 0:
                continue

            height, width = frame_bgr.shape[:2]
            diagonal = hypot(width, height)

            elapsed = (
                frame_index - history[-1]["frame"]
            ) / fps

            selected = None

            # Stop automatic matching after a long gap.
            if elapsed <= 0.2:
                frame_rgb = cv2.cvtColor(
                    frame_bgr,
                    cv2.COLOR_BGR2RGB,
                )

                _, candidates = detect_ball_at_frame(
                    frame_rgb,
                    mapping,
                )

                selected = select_ball_candidate(
                    candidates,
                    history,
                    frame_index,
                    diagonal,
                    fps,
                )

            if selected is None:
                points.append({
                    "frame": frame_index,
                    "x": None,
                    "y": None,
                    "confidence": None,
                    "source": "unknown",
                })

                continue

            point = {
                "frame": frame_index,
                "x": float(selected["x"]),
                "y": float(selected["y"]),
                "confidence": selected["confidence"],
                "source": "detected",
            }

            points.append(point)
            history.append(point)
            history = history[-2:]

        return points

    finally:
        capture.release()


def render_ball_path(
    frame_rgb,
    points,
    current_frame,
    trail_frames=8,
):
    """Draw a short trail without connecting large jumps."""

    from math import hypot

    annotated = frame_rgb.copy()
    height, width = annotated.shape[:2]
    diagonal = hypot(width, height)

    previous = None

    for point in sorted(points, key=lambda p: p["frame"]):
        frame_index = point["frame"]

        if frame_index > current_frame:
            break

        if frame_index < current_frame - trail_frames:
            continue

        if point.get("x") is None or point.get("y") is None:
            previous = None
            continue

        position = (
            round(point["x"]),
            round(point["y"]),
        )

        if previous is not None:
            prev_position, prev_frame = previous

            frame_gap = frame_index - prev_frame

            distance = hypot(
                position[0] - prev_position[0],
                position[1] - prev_position[1],
            )

            # Break the trail when detections jump.
            max_jump = diagonal * 0.08

            if frame_gap == 1 and distance <= max_jump:
                cv2.line(
                    annotated,
                    prev_position,
                    position,
                    (255, 220, 0),
                    3,
                    cv2.LINE_AA,
                )

        cv2.circle(
            annotated,
            position,
            6,
            (255, 220, 0),
            -1,
            cv2.LINE_AA,
        )

        previous = position, frame_index

    return annotated