from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from .tracknet_model import BallTrackerNet
from .ball_path_filter import filter_ball_path


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "tracknet_converted.pt"
)

INPUT_WIDTH = 640
INPUT_HEIGHT = 360


@lru_cache(maxsize=1)
def load_tracknet():
    """Load the pretrained TrackNet model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"TrackNet weights not found at {MODEL_PATH}"
        )

    # Start on CPU for compatibility.
    device = torch.device("cpu")

    model = BallTrackerNet()

    weights = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(weights)

    model = model.to(device)
    model.eval()

    return model, device


def prepare_tracknet_input(frames_bgr):
    """Prepare three consecutive frames for TrackNet."""

    if len(frames_bgr) != 3:
        raise ValueError(
            "TrackNet requires exactly three frames."
        )

    resized = [
        cv2.resize(
            frame,
            (INPUT_WIDTH, INPUT_HEIGHT),
        )
        for frame in frames_bgr
    ]

    # Input order matches the upstream inference code.
    newest, previous, oldest = (
        resized[2],
        resized[1],
        resized[0],
    )

    stacked = np.concatenate(
        [newest, previous, oldest],
        axis=2,
    )

    stacked = stacked.astype(np.float32) / 255.0

    stacked = np.transpose(
        stacked,
        (2, 0, 1),
    )

    return torch.from_numpy(
        stacked.copy()
    ).unsqueeze(0)


def extract_ball_position(output, original_shape):
    """Decode the model output into video coordinates."""

    height, width = original_shape[:2]

    # Each pixel has a predicted intensity class.
    intensity = (
        output.argmax(dim=1)
        .cpu()
        .numpy()
        .reshape(INPUT_HEIGHT, INPUT_WIDTH)
        .astype(np.uint8)
    )

    mask = (intensity >= 128).astype(np.uint8)

    count, labels, stats, centers = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8,
        )
    )

    if count <= 1:
        return None

    candidates = []

    for component in range(1, count):
        area = stats[
            component,
            cv2.CC_STAT_AREA,
        ]

        # Reject isolated pixels and large regions.
        if area < 2 or area > 200:
            continue

        region = labels == component

        strength = float(
            intensity[region].mean() / 255.0
        )

        candidates.append(
            (
                strength,
                centers[component],
            )
        )

    if not candidates:
        return None

    strength, center = max(
        candidates,
        key=lambda item: item[0],
    )

    x = float(center[0]) * width / INPUT_WIDTH
    y = float(center[1]) * height / INPUT_HEIGHT

    return {
        "x": x,
        "y": y,
        "score": strength,
    }


@torch.inference_mode()
def predict_ball_tracknet(frames_bgr):
    """Predict the ball in the newest of three frames."""

    model, device = load_tracknet()

    tensor = prepare_tracknet_input(
        frames_bgr
    ).to(device)

    output = model(tensor)

    return extract_ball_position(
        output,
        frames_bgr[-1].shape,
    )


def track_ball_tracknet(
    video_path,
    start_frame,
    duration=1.0,
):
    """Track the ball across a short video segment."""

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError("Could not open video.")

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)

        frame_count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if fps <= 0:
            raise ValueError("Invalid video frame rate.")

        if not 0 <= start_frame < frame_count:
            raise ValueError("Invalid starting frame.")

        end_frame = min(
            frame_count,
            start_frame + max(1, round(duration * fps)),
        )

        # Include two preceding frames when available.
        first_frame = max(0, start_frame - 2)

        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            first_frame,
        )

        buffer = []
        points = []

        for frame_index in range(
            first_frame,
            end_frame,
        ):
            ok, frame = capture.read()

            if not ok:
                break

            buffer.append(frame)
            buffer = buffer[-3:]

            if frame_index < start_frame:
                continue

            prediction = None

            if len(buffer) == 3:
                prediction = predict_ball_tracknet(
                    buffer
                )

            if prediction is None:
                points.append({
                    "frame": frame_index,
                    "x": None,
                    "y": None,
                    "confidence": None,
                    "source": "unknown",
                })

            else:
                points.append({
                    "frame": frame_index,
                    "x": prediction["x"],
                    "y": prediction["y"],
                    "confidence": prediction["score"],
                    "source": "detected",
                })

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        filtered = filter_ball_path(
            points,
            fps=fps,
            width=width,
            height=height,
        )

        return filtered

    finally:
        capture.release()