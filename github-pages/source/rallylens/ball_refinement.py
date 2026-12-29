from __future__ import annotations

import cv2
import numpy as np


def prepare_image(frame):
    """Emphasize small details such as the tennis ball."""

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.float32)

    blurred = cv2.GaussianBlur(gray, (0, 0), 2.0)

    return gray - blurred


def extract_template(image, x, y, radius=6):
    """Extract a small image patch around the ball."""

    x = round(x)
    y = round(y)

    height, width = image.shape

    if (
        x - radius < 0
        or y - radius < 0
        or x + radius >= width
        or y + radius >= height
    ):
        return None

    template = image[
        y - radius:y + radius + 1,
        x - radius:x + radius + 1,
    ].copy()

    # A patch needs enough visual detail to match reliably.
    if template.std() < 2.0:
        return None

    return template


def find_ball_near_prediction(
    image,
    template,
    predicted_x,
    predicted_y,
    search_radius=25,
    min_score=0.55,
):
    """Search a small region for a matching ball appearance."""

    height, width = image.shape
    template_h, template_w = template.shape

    half_w = template_w // 2
    half_h = template_h // 2

    x = round(predicted_x)
    y = round(predicted_y)

    left = max(0, x - search_radius - half_w)
    top = max(0, y - search_radius - half_h)

    right = min(width, x + search_radius + half_w + 1)
    bottom = min(height, y + search_radius + half_h + 1)

    search = image[top:bottom, left:right]

    if (
        search.shape[0] < template_h
        or search.shape[1] < template_w
    ):
        return None

    response = cv2.matchTemplate(
        search,
        template,
        cv2.TM_CCOEFF_NORMED,
    )

    _, score, _, location = cv2.minMaxLoc(response)

    if not np.isfinite(score) or score < min_score:
        return None

    # Reject ambiguous matches with another similarly strong peak.
    alternatives = response.copy()

    peak_x, peak_y = location
    exclusion = 5

    alternatives[
        max(0, peak_y - exclusion):
        peak_y + exclusion + 1,
        max(0, peak_x - exclusion):
        peak_x + exclusion + 1,
    ] = -1

    second_score = float(alternatives.max())

    if score - second_score < 0.08:
        return None

    return {
        "x": float(left + peak_x + half_w),
        "y": float(top + peak_y + half_h),
        "match_score": float(score),
    }


def refine_ball_between_corrections(video_path, points):
    """Recover ball positions between manually corrected frames."""

    result = [dict(point) for point in points]
    result.sort(key=lambda p: p["frame"])

    anchors = [
        point
        for point in result
        if point["source"] == "manual"
        and point["x"] is not None
        and point["y"] is not None
    ]

    if len(anchors) < 2:
        raise ValueError(
            "Correct at least two frames before refining."
        )

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError("Could not open video.")

    def read_processed_frame(frame_index):
        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_index,
        )

        ok, frame = capture.read()

        if not ok:
            return None

        return prepare_image(frame)

    matched_count = 0

    try:
        for start, end in zip(anchors, anchors[1:]):
            start_frame = start["frame"]
            end_frame = end["frame"]

            if end_frame <= start_frame:
                continue

            start_image = read_processed_frame(start_frame)
            end_image = read_processed_frame(end_frame)

            if start_image is None or end_image is None:
                continue

            start_template = extract_template(
                start_image,
                start["x"],
                start["y"],
            )

            end_template = extract_template(
                end_image,
                end["x"],
                end["y"],
            )

            for point in result:
                frame_index = point["frame"]

                if not start_frame < frame_index < end_frame:
                    continue

                if point["source"] == "manual":
                    continue

                # Estimate where the ball should be between anchors.
                alpha = (
                    (frame_index - start_frame)
                    / (end_frame - start_frame)
                )

                predicted_x = (
                    start["x"]
                    + alpha * (end["x"] - start["x"])
                )

                predicted_y = (
                    start["y"]
                    + alpha * (end["y"] - start["y"])
                )

                # Use the closest corrected frame as the template.
                template = (
                    start_template
                    if alpha <= 0.5
                    else end_template
                )

                image = read_processed_frame(frame_index)

                match = None

                if image is not None and template is not None:
                    match = find_ball_near_prediction(
                        image=image,
                        template=template,
                        predicted_x=predicted_x,
                        predicted_y=predicted_y,
                    )

                if match is None:
                    # Keep any existing detected position.
                    if point["source"] in ("detected", "matched"):
                        continue

                    # Estimate only across short intervals.
                    anchor_gap = end_frame - start_frame

                    if anchor_gap <= 6:
                        point["x"] = float(predicted_x)
                        point["y"] = float(predicted_y)
                        point["source"] = "estimated"
                        point["confidence"] = None
                    else:
                        point["x"] = None
                        point["y"] = None
                        point["source"] = "unknown"
                        point["confidence"] = None

                    point.pop("match_score", None)
                    continue

                point["x"] = match["x"]
                point["y"] = match["y"]
                point["source"] = "matched"
                point["confidence"] = None
                point["match_score"] = match["match_score"]

                matched_count += 1

        return result, matched_count

    finally:
        capture.release()