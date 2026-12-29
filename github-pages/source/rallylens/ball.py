from __future__ import annotations

import cv2
import numpy as np

from .detection import get_detector


def detect_ball_at_frame(frame_rgb, mapping):
    """Find sports-ball candidates using enlarged crops of the court."""

    model = get_detector()
    height, width = frame_rgb.shape[:2]

    # Project the four calibrated court corners back into the video image.
    court_corners = np.array(
        [
            [0, 0],
            [mapping.width_m, 0],
            [mapping.width_m, mapping.length_m],
            [0, mapping.length_m],
        ],
        dtype=np.float32,
    )

    court_to_image = np.linalg.inv(mapping.image_to_court_matrix)

    image_corners = cv2.perspectiveTransform(
        court_corners.reshape(-1, 1, 2),
        court_to_image,
    ).reshape(-1, 2)

    if not np.isfinite(image_corners).all():
        return frame_rgb.copy(), []

    # Expand the region slightly so balls near the court boundary are included.
    left = float(image_corners[:, 0].min())
    right = float(image_corners[:, 0].max())
    top = float(image_corners[:, 1].min())
    bottom = float(image_corners[:, 1].max())

    pad_x = (right - left) * 0.12
    pad_y = (bottom - top) * 0.12

    left = max(0, int(left - pad_x))
    right = min(width, int(right + pad_x))
    top = max(0, int(top - pad_y))
    bottom = min(height, int(bottom + pad_y))

    court_image = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    court_image = court_image[top:bottom, left:right]

    if court_image.size == 0:
        return frame_rgb.copy(), []

    crop_height, crop_width = court_image.shape[:2]

    # Nine overlapping crops make the small ball larger for the detector.
    tile_width = max(1, int(crop_width * 0.55))
    tile_height = max(1, int(crop_height * 0.55))
    x_starts = [
        0,
        max(0, (crop_width - tile_width) // 2),
        max(0, crop_width - tile_width),
    ]
    y_starts = [
        0,
        max(0, (crop_height - tile_height) // 2),
        max(0, crop_height - tile_height),
    ]

    all_boxes = []
    all_scores = []
    scale = 3.0

    for crop_y in y_starts:
        for crop_x in x_starts:
            crop = court_image[
                crop_y:crop_y + tile_height,
                crop_x:crop_x + tile_width,
            ]

            if crop.size == 0:
                continue

            enlarged = cv2.resize(
                crop,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC,
            )

            result = model.predict(
                source=enlarged,
                classes=[32],  # COCO "sports ball"
                conf=0.01,
                imgsz=1280,
                verbose=False,
            )[0]

            if result.boxes is None or len(result.boxes) == 0:
                continue

            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()

            # Convert enlarged crop coordinates back to original video pixels.
            for box, score in zip(boxes, scores):
                x1, y1, x2, y2 = box

                all_boxes.append(
                    [
                        left + crop_x + x1 / scale,
                        top + crop_y + y1 / scale,
                        left + crop_x + x2 / scale,
                        top + crop_y + y2 / scale,
                    ]
                )
                all_scores.append(float(score))

    annotated = frame_rgb.copy()

    if not all_boxes:
        return annotated, []

    all_boxes = np.asarray(all_boxes, dtype=np.float32)
    all_scores = np.asarray(all_scores, dtype=np.float32)

    # Multiple crops can detect the same ball. Keep one overlapping box.
    nms_boxes = all_boxes.copy()
    nms_boxes[:, 2] -= nms_boxes[:, 0]
    nms_boxes[:, 3] -= nms_boxes[:, 1]

    kept = cv2.dnn.NMSBoxes(
        nms_boxes.tolist(),
        all_scores.tolist(),
        score_threshold=0.01,
        nms_threshold=0.35,
    )

    if len(kept) == 0:
        return annotated, []

    kept = np.asarray(kept).reshape(-1)
    candidates = []

    for index in kept:
        x1, y1, x2, y2 = map(int, all_boxes[index])
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        score = float(all_scores[index])

        candidates.append(
            {
                "x": center_x,
                "y": center_y,
                "confidence": score,
                "box": (x1, y1, x2, y2),
            }
        )

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (255, 40, 40),
            2,
        )
        cv2.circle(
            annotated,
            (center_x, center_y),
            8,
            (255, 40, 40),
            -1,
        )
        cv2.putText(
            annotated,
            f"Ball candidate {score:.2f}",
            (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 40, 40),
            2,
            cv2.LINE_AA,
        )

    return annotated, candidates