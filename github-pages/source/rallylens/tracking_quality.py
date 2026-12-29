from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from math import hypot

import cv2
import numpy as np

from .court import CourtMapping
from .players import PlayerPoint
from .detection import get_detector, detect_people


@dataclass
class PlayerAnalysis:
    observed: list[PlayerPoint]
    points: list[PlayerPoint]
    sampled_frames: int

    def coverage(self, side_id: int) -> float:
        """Percentage of sampled frames with an actual detection."""

        if self.sampled_frames == 0:
            return 0.0

        detected_frames = {
            point.frame_index
            for point in self.observed
            if point.track_id == side_id
        }

        return 100 * len(detected_frames) / self.sampled_frames


def predicted_position(
    history: list[PlayerPoint],
    time_seconds: float,
) -> tuple[float, float]:
    """Estimate the next position using recent movement."""

    last = history[-1]

    if len(history) < 2:
        return last.court_x_m, last.court_y_m

    previous = history[-2]

    elapsed = last.time_seconds - previous.time_seconds

    if elapsed <= 0:
        return last.court_x_m, last.court_y_m

    vx = (last.court_x_m - previous.court_x_m) / elapsed
    vy = (last.court_y_m - previous.court_y_m) / elapsed

    # Limit unrealistic velocity estimates.
    speed = hypot(vx, vy)

    if speed > 9:
        vx *= 9 / speed
        vy *= 9 / speed

    future = min(max(time_seconds - last.time_seconds, 0), 0.5)

    return (
        last.court_x_m + vx * future,
        last.court_y_m + vy * future,
    )


def select_player(
    candidates: list[PlayerPoint],
    history: list[PlayerPoint],
    time_seconds: float,
) -> PlayerPoint | None:
    """Choose a detection using confidence and recent movement."""

    if not candidates:
        return None

    if not history:
        return max(candidates, key=lambda point: point.confidence)

    elapsed = time_seconds - history[-1].time_seconds

    # Allow the player to be reacquired after a longer disappearance.
    if elapsed > 1.0:
        return max(candidates, key=lambda point: point.confidence)

    predicted_x, predicted_y = predicted_position(history, time_seconds)

    max_distance = 1.0 + 10.0 * elapsed

    scored = []

    for candidate in candidates:
        distance = hypot(
            candidate.court_x_m - predicted_x,
            candidate.court_y_m - predicted_y,
        )

        if distance > max_distance:
            continue

        score = candidate.confidence - 0.4 * distance / max_distance

        scored.append((score, candidate))

    if not scored:
        return None

    return max(scored, key=lambda item: item[0])[1]


def interpolate_short_gaps(
    observed: list[PlayerPoint],
    mapping: CourtMapping,
    fps: float,
    frame_stride: int,
    max_gap_seconds: float = 0.5,
) -> list[PlayerPoint]:
    """Fill brief gaps between observed positions."""

    result = list(observed)

    court_to_image = np.linalg.inv(mapping.image_to_court_matrix)

    for side_id in (1, 2):
        side_points = sorted(
            [
                point
                for point in observed
                if point.track_id == side_id
            ],
            key=lambda point: point.frame_index,
        )

        for start, end in zip(side_points, side_points[1:]):
            gap_seconds = end.time_seconds - start.time_seconds

            if gap_seconds > max_gap_seconds:
                continue

            if end.frame_index - start.frame_index <= frame_stride:
                continue

            for frame_index in range(
                start.frame_index + frame_stride,
                end.frame_index,
                frame_stride,
            ):
                alpha = (
                    (frame_index - start.frame_index)
                    / (end.frame_index - start.frame_index)
                )

                court_x = (
                    start.court_x_m
                    + alpha * (end.court_x_m - start.court_x_m)
                )

                court_y = (
                    start.court_y_m
                    + alpha * (end.court_y_m - start.court_y_m)
                )

                image_point = cv2.perspectiveTransform(
                    np.array(
                        [[[court_x, court_y]]],
                        dtype=np.float32,
                    ),
                    court_to_image,
                )[0, 0]

                def interpolate(a: float, b: float) -> float:
                    return a + alpha * (b - a)

                result.append(
                    PlayerPoint(
                        frame_index=frame_index,
                        time_seconds=frame_index / fps,
                        track_id=side_id,
                        confidence=0.0,
                        image_x=float(image_point[0]),
                        image_y=float(image_point[1]),
                        box_x1=interpolate(start.box_x1, end.box_x1),
                        box_y1=interpolate(start.box_y1, end.box_y1),
                        box_x2=interpolate(start.box_x2, end.box_x2),
                        box_y2=interpolate(start.box_y2, end.box_y2),
                        court_x_m=float(court_x),
                        court_y_m=float(court_y),
                        is_interpolated=True,
                    )
                )

    return sorted(
        result,
        key=lambda point: (point.frame_index, point.track_id),
    )


def analyze_players(
    video_path: str | Path,
    fps: float,
    mapping: CourtMapping,
    frame_stride: int = 3,
) -> PlayerAnalysis:
    """Detect players, associate positions over time, and fill short gaps."""

    if fps <= 0 or frame_stride < 1:
        raise ValueError("Invalid frame rate or frame stride")

    model = get_detector()

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError("Could not open the video")

    observed = []
    histories = {1: [], 2: []}

    frame_index = 0
    sampled_frames = 0

    try:
        while True:
            ok, frame = capture.read()

            if not ok:
                break

            if frame_index % frame_stride != 0:
                frame_index += 1
                continue

            sampled_frames += 1
            time_seconds = frame_index / fps

            coordinates, confidences = detect_people(
                model=model,
                frame=frame,
                mapping=mapping,
                use_far_crop=True,
            )

            candidates = {1: [], 2: []}

            if len(coordinates) > 0:
                for box, confidence in zip(coordinates, confidences):
                    x1, y1, x2, y2 = box

                    image_x = float((x1 + x2) / 2)
                    image_y = float(y2)

                    court_x, court_y = (
                        mapping.image_points_to_court(
                            np.array(
                                [[image_x, image_y]],
                                dtype=np.float32,
                            )
                        )[0]
                    )

                    if not np.isfinite([court_x, court_y]).all():
                        continue

                    # Allow a small area outside the court.
                    if not (
                        -1.5 <= court_x <= mapping.width_m + 1.5
                        and -3.0 <= court_y <= mapping.length_m + 3.0
                    ):
                        continue

                    side_id = (
                        1 if court_y < mapping.length_m / 2 else 2
                    )

                    candidates[side_id].append(
                        PlayerPoint(
                            frame_index=frame_index,
                            time_seconds=time_seconds,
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
                    )

            for side_id in (1, 2):
                history = histories[side_id]

                selected = select_player(
                    candidates[side_id],
                    history,
                    time_seconds,
                )

                if selected is None:
                    continue

                if history:
                    elapsed = (
                        selected.time_seconds - history[-1].time_seconds
                    )

                    if elapsed > 1.0:
                        history.clear()

                observed.append(selected)
                history.append(selected)

                # Only the two most recent detections are needed.
                histories[side_id] = history[-2:]

            frame_index += 1

    finally:
        capture.release()

    points = interpolate_short_gaps(
        observed=observed,
        mapping=mapping,
        fps=fps,
        frame_stride=frame_stride,
        max_gap_seconds=0.5,
    )

    return PlayerAnalysis(
        observed=observed,
        points=points,
        sampled_frames=sampled_frames,
    )