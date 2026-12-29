from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .court import CourtMapping
from .detection import get_detector


@dataclass(frozen=True)
class PlayerPoint:
    frame_index: int
    time_seconds: float
    track_id: int
    confidence: float
    image_x: float
    image_y: float
    box_x1: float
    box_y1: float
    box_x2: float
    box_y2: float
    court_x_m: float
    court_y_m: float
    is_interpolated: bool = False


def track_player_positions(
    video_path: str | Path,
    fps: float,
    image_corners: list[tuple[float, float]],
    mapping: CourtMapping,
    frame_stride: int = 3,
) -> list[PlayerPoint]:
    """Detect players and map their foot positions onto the tennis court."""

    if fps <= 0:
        raise ValueError("fps must be greater than zero")
    if frame_stride < 1:
        raise ValueError("frame_stride must be at least 1")

    # Import here so the rest of the app can load even before YOLO is installed.
    model = get_detector()
    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError("Could not open the video for player tracking.")

    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))

    court_mask = np.zeros((frame_height, frame_width), dtype=np.uint8)

    # Include the run-off behind both baselines and beside the sidelines,
    # where players may stand or move.
    runoff_x_m = 1.5
    runoff_y_m = 3.0

    court_to_image = np.linalg.inv(mapping.image_to_court_matrix)

    expanded_court_corners = np.array(
        [
            [-runoff_x_m, -runoff_y_m],
            [mapping.width_m + runoff_x_m, -runoff_y_m],
            [mapping.width_m + runoff_x_m, mapping.length_m + runoff_y_m],
            [-runoff_x_m, mapping.length_m + runoff_y_m],
        ],
        dtype=np.float32,
    ).reshape(1, 4, 2)

    expanded_image_corners = cv2.perspectiveTransform(
        expanded_court_corners,
        court_to_image,
    ).reshape(4, 2)

    expanded_polygon = np.rint(expanded_image_corners).astype(np.int32)
    cv2.fillConvexPoly(court_mask, expanded_polygon, 255)

    points: list[PlayerPoint] = []
    frame_index = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            if frame_index % frame_stride == 0:
                # Mask the audience and surroundings so the detector focuses on
                # people inside the calibrated court quadrilateral.
                court_frame = frame

                results = model.predict(
                    source=court_frame,
                    classes=[0],
                    conf=0.08,
                    imgsz=1920,
                    verbose=False,
                )

                boxes = results[0].boxes
                best_detection_by_side = {}

                if boxes is not None and len(boxes) > 0:
                    xyxy_values = boxes.xyxy.cpu().numpy()
                    confidences = boxes.conf.cpu().numpy()

                    for box, confidence in zip(xyxy_values, confidences):
                        x1, y1, x2, y2 = box

                        # Approximate the player's ground position from the box's bottom-center.
                        image_x = float((x1 + x2) / 2)
                        image_y = float(y2)

                        court_x, court_y = mapping.image_points_to_court(
                            np.array([[image_x, image_y]], dtype=np.float32)
                        )[0]

                        margin_x_m = 1.5
                        margin_y_m = 3.0

                        if not (
                            -margin_x_m <= court_x <= mapping.width_m + margin_x_m
                            and -margin_y_m <= court_y <= mapping.length_m + margin_y_m
                        ):
                            continue

                        # ID 1 is the far half; ID 2 is the near half.
                        side_id = 1 if court_y < mapping.length_m / 2 else 2

                        candidate = PlayerPoint(
                            frame_index=frame_index,
                            time_seconds=frame_index / fps,
                            track_id=side_id,
                            confidence=float(confidence),
                            image_x=image_x,
                            image_y=image_y,
                            box_x1=float(x1),
                            box_y1=float(y1),
                            box_x2=float(x2),
                            box_y2=float(y2),
                            court_x_m=float(court_x),
                            court_y_m=float(court_y),
                        )

                        current = best_detection_by_side.get(side_id)
                        if current is None or candidate.confidence > current.confidence:
                            best_detection_by_side[side_id] = candidate

                    points.extend(best_detection_by_side.values())

            frame_index += 1
    finally:
        capture.release()

    return points


def render_court_trace(
    points: list[PlayerPoint],
    court_width_m: float,
    court_length_m: float,
) -> np.ndarray:
    """Draw player movement traces on a top-down court image."""

    pixels_per_metre = 30
    padding = 36
    runoff_x_m = 1.5
    runoff_y_m = 3.0

    image_width = (
        round((court_width_m + 2 * runoff_x_m) * pixels_per_metre)
        + 2 * padding
    )
    image_height = (
        round((court_length_m + 2 * runoff_y_m) * pixels_per_metre)
        + 2 * padding
    )

    image = np.full(
        (image_height, image_width, 3),
        (45, 115, 70),
        dtype=np.uint8,
    )

    def to_pixel(x_m: float, y_m: float) -> tuple[int, int]:
        x = padding + round((x_m + runoff_x_m) * pixels_per_metre)
        y = padding + round((y_m + runoff_y_m) * pixels_per_metre)
        return x, y

    white = (240, 240, 240)

    # Court boundary.
    cv2.rectangle(
        image,
        to_pixel(0, 0),
        to_pixel(court_width_m, court_length_m),
        white,
        2,
    )

    # Singles sidelines. These sit inside the doubles sidelines.
    singles_inset = max(0.0, (court_width_m - 8.23) / 2)
    singles_left = singles_inset
    singles_right = court_width_m - singles_inset

    for x_m in (singles_left, singles_right):
        cv2.line(
            image,
            to_pixel(x_m, 0),
            to_pixel(x_m, court_length_m),
            white,
            2,
        )

    # Net and service lines.
    net_y = court_length_m / 2
    far_service_y = net_y - 6.40
    near_service_y = net_y + 6.40

    for y_m in (far_service_y, net_y, near_service_y):
        cv2.line(
            image,
            to_pixel(singles_left, y_m),
            to_pixel(singles_right, y_m),
            white,
            2,
        )

    centre_x = court_width_m / 2
    cv2.line(
        image,
        to_pixel(centre_x, far_service_y),
        to_pixel(centre_x, net_y),
        white,
        2,
    )
    cv2.line(
        image,
        to_pixel(centre_x, net_y),
        to_pixel(centre_x, near_service_y),
        white,
        2,
    )

    palette = [
        (255, 100, 40),
        (40, 210, 255),
        (80, 240, 100),
        (230, 100, 230),
    ]

    last_point_by_id: dict[int, PlayerPoint] = {}

    for point in points:
        if not (
            -runoff_x_m <= point.court_x_m <= court_width_m + runoff_x_m
            and -runoff_y_m <= point.court_y_m <= court_length_m + runoff_y_m
        ):
            continue

        color = palette[point.track_id % len(palette)]
        pixel = to_pixel(point.court_x_m, point.court_y_m)

        previous = last_point_by_id.get(point.track_id)

        estimated = getattr(point, "is_interpolated", False)

        if (
            previous is not None
            and point.time_seconds - previous.time_seconds <= 0.5
        ):
            previous_estimated = getattr(
                previous,
                "is_interpolated",
                False,
            )

            line_color = (
                (255, 180, 40)
                if estimated or previous_estimated
                else color
            )

            cv2.line(
                image,
                to_pixel(
                    previous.court_x_m,
                    previous.court_y_m,
                ),
                pixel,
                line_color,
                2,
            )

        cv2.circle(
            image,
            pixel,
            3 if estimated else 5,
            (255, 180, 40) if estimated else color,
            -1,
        )

        last_point_by_id[point.track_id] = point

    return image

def render_detection_review(
    frame_rgb: np.ndarray,
    points: list[PlayerPoint],
    target_frame_index: int,
    fps: float,
) -> tuple[np.ndarray, int] | None:
    """Draw detections from the analyzed frame nearest the requested frame."""

    if not points:
        return None

    # Old results in Streamlit session state may predate the box-coordinate fields.
    if not hasattr(points[0], "box_x1"):
        return None

    analyzed_frames = {point.frame_index for point in points}
    nearest_frame = min(
        analyzed_frames,
        key=lambda frame_index: abs(frame_index - target_frame_index),
    )

    # Avoid showing a detection from a distant part of the clip.
    tolerance_frames = max(3, round(fps * 0.25))
    if abs(nearest_frame - target_frame_index) > tolerance_frames:
        return None

    frame_points = [
        point for point in points if point.frame_index == nearest_frame
    ]
    annotated = frame_rgb.copy()

    side_labels = {
        1: "Far side",
        2: "Near side",
    }
    colors = {
        1: (30, 210, 255),
        2: (70, 240, 100),
    }

    for point in frame_points:
        color = colors.get(point.track_id, (255, 180, 40))
        label = (
            f"{side_labels.get(point.track_id, 'Player')} "
            f"{point.confidence:.2f}"
        )

        top_left = (round(point.box_x1), round(point.box_y1))
        bottom_right = (round(point.box_x2), round(point.box_y2))
        foot = (round(point.image_x), round(point.image_y))

        cv2.rectangle(annotated, top_left, bottom_right, color, 3)
        cv2.circle(annotated, foot, 7, (255, 60, 60), -1)

        (text_width, text_height), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            2,
        )
        text_y = max(0, top_left[1] - text_height - 10)

        cv2.rectangle(
            annotated,
            (top_left[0], text_y),
            (top_left[0] + text_width + 12, text_y + text_height + 8),
            (25, 25, 25),
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (top_left[0] + 6, text_y + text_height + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated, nearest_frame