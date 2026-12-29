from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=1)
def get_detector():
    from ultralytics import YOLO

    return YOLO("yolo26s.pt")


def get_far_court_crop(frame, mapping):
    """Find an image region containing the far half of the court."""

    w = mapping.width_m
    length = mapping.length_m

    court_points = np.array(
        [
            [0, 0],
            [w, 0],
            [0, length / 2],
            [w, length / 2],
        ],
        dtype=np.float32,
    )

    court_to_image = np.linalg.inv(
        mapping.image_to_court_matrix
    )

    image_points = cv2.perspectiveTransform(
        court_points.reshape(-1, 1, 2),
        court_to_image,
    ).reshape(-1, 2)

    height, width = frame.shape[:2]

    if not np.isfinite(image_points).all():
        return 0, 0, width, height

    x_min = float(image_points[:, 0].min())
    x_max = float(image_points[:, 0].max())

    y_min = float(image_points[:, 1].min())
    y_max = float(image_points[:, 1].max())

    region_width = max(x_max - x_min, 1)
    region_height = max(y_max - y_min, 1)

    # Include space above the baseline for the player's body.
    x_padding = region_width * 0.15
    top_padding = max(region_height * 0.5, width * 0.06)
    bottom_padding = region_height * 0.10

    x1 = max(0, int(x_min - x_padding))
    x2 = min(width, int(x_max + x_padding))

    y1 = max(0, int(y_min - top_padding))
    y2 = min(height, int(y_max + bottom_padding))

    if x2 <= x1 or y2 <= y1:
        return 0, 0, width, height

    return x1, y1, x2, y2


def predict_boxes(model, frame, confidence, image_size):
    """Return person boxes and confidence scores."""

    result = model.predict(
        source=frame,
        classes=[0],
        conf=confidence,
        imgsz=image_size,
        verbose=False,
    )[0]

    if result.boxes is None or len(result.boxes) == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )

    return (
        result.boxes.xyxy.cpu().numpy(),
        result.boxes.conf.cpu().numpy(),
    )


def remove_duplicates(boxes, scores, iou_threshold=0.45):
    """Remove overlapping detections from multiple passes."""

    if len(boxes) == 0:
        return boxes, scores

    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)

    xywh = boxes.copy()

    xywh[:, 2] = boxes[:, 2] - boxes[:, 0]
    xywh[:, 3] = boxes[:, 3] - boxes[:, 1]

    indices = cv2.dnn.NMSBoxes(
        xywh.tolist(),
        scores.tolist(),
        score_threshold=0.01,
        nms_threshold=iou_threshold,
    )

    if len(indices) == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )

    indices = np.asarray(indices).reshape(-1)

    return boxes[indices], scores[indices]


def detect_people(model, frame, mapping, use_far_crop=True):
    """Detect people in the full frame and far-court crop."""

    boxes, scores = predict_boxes(
        model,
        frame,
        confidence=0.08,
        image_size=1920,
    )

    if not use_far_crop:
        return boxes, scores

    x1, y1, x2, y2 = get_far_court_crop(frame, mapping)

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return boxes, scores

    crop_boxes, crop_scores = predict_boxes(
        model,
        crop,
        confidence=0.06,
        image_size=1280,
    )

    if len(crop_boxes) == 0:
        return boxes, scores

    # Convert crop coordinates back to original image coordinates.
    crop_boxes[:, [0, 2]] += x1
    crop_boxes[:, [1, 3]] += y1

    all_boxes = np.concatenate([boxes, crop_boxes], axis=0)
    all_scores = np.concatenate([scores, crop_scores], axis=0)

    return remove_duplicates(all_boxes, all_scores)

def render_debug_view(
    frame_rgb,
    mapping,
    observed,
    frame_index,
):
    """Compare raw detections with accepted player positions."""

    model = get_detector()

    frame_bgr = cv2.cvtColor(
        frame_rgb,
        cv2.COLOR_RGB2BGR,
    )

    boxes, scores = detect_people(
        model,
        frame_bgr,
        mapping,
        use_far_crop=True,
    )

    raw_view = frame_rgb.copy()
    accepted_view = frame_rgb.copy()

    # Orange boxes show raw person detections.
    for box, confidence in zip(boxes, scores):
        x1, y1, x2, y2 = map(int, box)

        cv2.rectangle(
            raw_view,
            (x1, y1),
            (x2, y2),
            (255, 165, 0),
            2,
        )

        cv2.putText(
            raw_view,
            f"Person {confidence:.2f}",
            (x1, max(15, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 165, 0),
            1,
            cv2.LINE_AA,
        )

    current_points = [
        point
        for point in observed
        if point.frame_index == frame_index
    ]

    # Draw the players accepted during tracking.
    for point in current_points:
        x1 = int(point.box_x1)
        y1 = int(point.box_y1)
        x2 = int(point.box_x2)
        y2 = int(point.box_y2)

        if point.track_id == 1:
            color = (0, 220, 255)
            label = "Far side"
        else:
            color = (50, 255, 80)
            label = "Near side"

        cv2.rectangle(
            accepted_view,
            (x1, y1),
            (x2, y2),
            color,
            3,
        )

        cv2.circle(
            accepted_view,
            (int(point.image_x), int(point.image_y)),
            5,
            color,
            -1,
        )

        cv2.putText(
            accepted_view,
            f"{label} {point.confidence:.2f}",
            (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    return raw_view, accepted_view, len(boxes), len(current_points)