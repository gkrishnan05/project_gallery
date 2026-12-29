from __future__ import annotations

import hashlib
import json
import random
from math import hypot

import cv2
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

from .ball_tracking import read_ball_frame


ENTITIES = ("Ball", "Near player", "Far player")


def video_fingerprint(video_path):
    """Identify the video for saving and restoring annotations."""
    digest = hashlib.sha256()

    with open(video_path, "rb") as video:
        for chunk in iter(lambda: video.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def get_predictions(players, ball):
    """Index predicted positions by frame and entity."""
    predictions = {}

    for point in players.observed:
        entity = {
            1: "Far player",
            2: "Near player",
        }.get(point.track_id)

        if entity is not None:
            predictions[(point.frame_index, entity)] = (
                float(point.image_x),
                float(point.image_y),
            )

    for point in ball:
        if (
            point.get("source") == "detected"
            and point.get("x") is not None
            and point.get("y") is not None
        ):
            predictions[(point["frame"], "Ball")] = (
                float(point["x"]),
                float(point["y"]),
            )

    return predictions


def calculate_metrics(labels, predictions, entity, tolerance):
    """Evaluate predictions against manually reviewed positions."""
    tp = 0
    fp = 0
    fn = 0
    reviewed = 0
    corrections = 0
    errors = []

    for label in labels.values():
        if label["entity"] != entity:
            continue

        if label["visibility"] == "unsure":
            continue

        reviewed += 1
        prediction = predictions.get(
            (label["frame"], entity)
        )

        if label["visibility"] == "absent":
            if prediction is not None:
                fp += 1
                corrections += 1
            continue

        # The ball or player is visible.
        if prediction is None:
            fn += 1
            corrections += 1
            continue

        error = hypot(
            prediction[0] - label["x"],
            prediction[1] - label["y"],
        )

        errors.append(error)

        if error <= tolerance:
            tp += 1
        else:
            # An incorrect location is both a false
            # prediction and a missed true location.
            fp += 1
            fn += 1
            corrections += 1

    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None

    return {
        "reviewed": reviewed,
        "precision": precision,
        "recall": recall,
        "mean_error": (
            sum(errors) / len(errors)
            if errors else None
        ),
        "correction_rate": (
            corrections / reviewed
            if reviewed else None
        ),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def format_percent(value):
    return "N/A" if value is None else f"{value:.1%}"


def render_tracking_validation(
    video_path,
    info,
    players,
    ball,
):
    """Review a reproducible sample of tracking predictions."""

    fingerprint = video_fingerprint(video_path)
    state_key = f"validation_labels_{fingerprint}"

    labels = st.session_state.setdefault(
        state_key,
        {},
    )

    predictions = get_predictions(players, ball)

    st.markdown("### Tracking validation")

    st.caption(
        "Review sampled frames and mark the actual positions. "
        "Player validation uses frames sampled by the player tracker."
    )

    # Player analysis currently uses frame_stride=3.
    eligible_frames = range(0, info.frame_count, 3)

    sample_count = min(
        50,
        len(eligible_frames),
    )

    sampled_frames = sorted(
        random.Random(42).sample(
            eligible_frames,
            sample_count,
        )
    )

    if not sampled_frames:
        st.warning("No frames available for validation.")
        return

    selected_frame = st.selectbox(
        "Validation frame",
        sampled_frames,
        format_func=lambda f: (
            f"Frame {f} · {f / info.fps:.2f}s"
        ),
        key=f"validation_frame_{fingerprint}",
    )

    entity = st.radio(
        "Object to review",
        ENTITIES,
        horizontal=True,
        key=f"validation_entity_{fingerprint}",
    )

    frame = read_ball_frame(
        video_path,
        selected_frame,
    )

    if frame is None:
        st.warning("Could not read this frame.")
        return

    height, width = frame.shape[:2]

    label_key = f"{selected_frame}:{entity}"
    existing = labels.get(label_key)

    show_prediction = st.checkbox(
        "Show model prediction",
        value=False,
        key="validation_show_prediction",
    )

    preview = frame.copy()

    prediction = predictions.get(
        (selected_frame, entity)
    )

    if show_prediction and prediction is not None:
        cv2.circle(
            preview,
            (
                round(prediction[0]),
                round(prediction[1]),
            ),
            8,
            (255, 70, 70),
            2,
        )

    preview_width = min(width, 1000)
    preview_height = max(
        1,
        round(height * preview_width / width),
    )

    preview = cv2.resize(
        preview,
        (preview_width, preview_height),
        interpolation=cv2.INTER_AREA,
    )

    st.caption(
        "Click the ball center, or the bottom center "
        "of the player's feet."
    )

    click = streamlit_image_coordinates(
        Image.fromarray(preview),
        key=(
            f"validation_click_{fingerprint}_"
            f"{selected_frame}_{entity}"
        ),
    )

    visibility = st.selectbox(
        "Visibility",
        ["visible", "absent", "unsure"],
        format_func=lambda value: {
            "visible": "Visible",
            "absent": "Outside frame or absent",
            "unsure": "Cannot determine",
        }[value],
        key=(
            f"validation_visibility_{fingerprint}_"
            f"{selected_frame}_{entity}"
        ),
    )

    if existing:
        st.caption(
            f"Saved label · {existing['visibility']}"
        )

    if st.button(
        "Save validation label",
        key="save_validation_label",
    ):
        x = None
        y = None

        if visibility == "visible":
            if not (
                isinstance(click, dict)
                and click.get("x") is not None
                and click.get("y") is not None
            ):
                st.warning("Click the object first.")
                return

            x = min(
                width - 1,
                max(0, click["x"] * width / preview_width),
            )

            y = min(
                height - 1,
                max(0, click["y"] * height / preview_height),
            )

        labels[label_key] = {
            "frame": selected_frame,
            "entity": entity,
            "visibility": visibility,
            "x": x,
            "y": y,
        }

        st.session_state[state_key] = labels
        st.success("Validation label saved.")

    st.markdown("### Accuracy results")

    tolerance_percent = st.slider(
        "Position tolerance (% of image diagonal)",
        min_value=0.1,
        max_value=3.0,
        value=0.5,
        step=0.1,
        key="validation_tolerance",
    )

    tolerance = (
        hypot(width, height)
        * tolerance_percent
        / 100
    )

    metrics = calculate_metrics(
        labels,
        predictions,
        entity,
        tolerance,
    )

    st.caption(
        f"{metrics['reviewed']} reviewed labels · "
        f"Tolerance {tolerance:.1f} pixels"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Precision",
        format_percent(metrics["precision"]),
    )

    col2.metric(
        "Recall",
        format_percent(metrics["recall"]),
    )

    col3.metric(
        "Mean error",
        (
            f"{metrics['mean_error']:.1f} px"
            if metrics["mean_error"] is not None
            else "N/A"
        ),
    )

    col4.metric(
        "Correction rate",
        format_percent(metrics["correction_rate"]),
    )

    export = {
        "video_sha256": fingerprint,
        "width": width,
        "height": height,
        "fps": info.fps,
        "frame_count": info.frame_count,
        "labels": list(labels.values()),
    }

    st.download_button(
        "Download validation labels",
        data=json.dumps(export, indent=2),
        file_name="rallylens_validation.json",
        mime="application/json",
    )