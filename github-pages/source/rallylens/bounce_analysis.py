from __future__ import annotations

import csv
import io

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

from .ball_tracking import read_ball_frame


def find_bounce_candidates(ball_points, fps, image_height, window=3):
    """Compatibility wrapper for the shared vertical reversal detector."""
    from .bounce_detection import find_bounce_candidates as detect
    # The legacy interface has no width. Use the observed extent.
    points = list(ball_points)
    width = max((float(p["x"]) + 1 for p in points
                 if p.get("x") is not None and np.isfinite(p["x"])), default=1)
    return detect(points, fps, width, image_height)


def image_to_court(x, y, mapping):
    """Map a ground contact pixel to court coordinates."""

    point = np.array(
        [[x, y]],
        dtype=np.float32,
    )

    court_x, court_y = mapping.image_points_to_court(point)[0]

    if not np.isfinite([court_x, court_y]).all():
        raise ValueError("Could not map this position.")

    return float(court_x), float(court_y)


def render_bounce_map(events, mapping):
    """Draw confirmed bounce locations on a top-down court."""

    scale = 26
    margin = 65

    width = round(mapping.width_m * scale + margin * 2)
    height = round(mapping.length_m * scale + margin * 2)

    image = np.full(
        (height, width, 3),
        (48, 105, 53),
        dtype=np.uint8,
    )

    def pixel(x, y):
        return (
            round(margin + x * scale),
            round(margin + y * scale),
        )

    white = (245, 245, 245)
    w = mapping.width_m
    length = mapping.length_m
    net = length / 2

    # Court boundaries.
    cv2.rectangle(
        image,
        pixel(0, 0),
        pixel(w, length),
        white,
        2,
    )

    # Singles sidelines when using a doubles court.
    if w > 8.23:
        inset = (w - 8.23) / 2

        for x in (inset, w - inset):
            cv2.line(
                image,
                pixel(x, 0),
                pixel(x, length),
                white,
                2,
            )

    # Service lines.
    for y in (net - 6.40, net + 6.40):
        cv2.line(
            image,
            pixel((w - 8.23) / 2, y),
            pixel((w + 8.23) / 2, y),
            white,
            2,
        )

    # Center service line.
    cv2.line(
        image,
        pixel(w / 2, net - 6.40),
        pixel(w / 2, net + 6.40),
        white,
        2,
    )

    # Net.
    cv2.line(
        image,
        pixel(0, net),
        pixel(w, net),
        white,
        3,
    )

    bounces = sorted(
        [
            event
            for event in events.values()
            if event["type"] == "bounce"
        ],
        key=lambda p: p["frame"],
    )

    for index, event in enumerate(bounces, start=1):
        x = event["court_x"]
        y = event["court_y"]
        position = pixel(x, y)

        if not (
            0 <= position[0] < width
            and 0 <= position[1] < height
        ):
            continue

        cv2.circle(
            image,
            position,
            7,
            (0, 220, 255),
            -1,
            cv2.LINE_AA,
        )

        cv2.putText(
            image,
            str(index),
            (position[0] + 9, position[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            white,
            2,
            cv2.LINE_AA,
        )

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def export_bounces(events, fps):
    """Export reviewed events as CSV."""

    output = io.StringIO()

    writer = csv.DictWriter(
        output,
        fieldnames=[
            "frame",
            "time_seconds",
            "type",
            "image_x",
            "image_y",
            "court_x",
            "court_y",
        ],
    )

    writer.writeheader()

    for event in sorted(
        events.values(),
        key=lambda p: p["frame"],
    ):
        if event["type"] != "bounce":
            continue

        writer.writerow({
            "frame": event["frame"],
            "time_seconds": round(event["frame"] / fps, 3),
            "type": event["type"],
            "image_x": event["image_x"],
            "image_y": event["image_y"],
            "court_x": event["court_x"],
            "court_y": event["court_y"],
        })

    return output.getvalue()


def render_bounce_analysis(
    video_path,
    info,
    mapping,
    ball,
    calibration_signature,
):
    """Review proposed bounces and display their court locations."""

    state_key = f"bounce_reviews_{hash(calibration_signature)}"

    reviews = st.session_state.setdefault(state_key, {})

    candidates = find_bounce_candidates(
        ball_points=ball,
        fps=info.fps,
        image_height=info.height,
    )

    candidates_by_frame = {
        p["frame"]: p
        for p in candidates
    }

    confirmed = sum(
        event["type"] == "bounce"
        for event in reviews.values()
    )

    with st.expander("Bounce detection and placement"):
        col1, col2 = st.columns(2)

        col1.metric("Possible bounces", len(candidates))
        col2.metric("Confirmed bounces", confirmed)

        st.caption(
            "Candidates are based on changes in ball motion. "
            "Review each event to distinguish bounces from racket contact."
        )

        choices = [
            p["frame"] for p in candidates
        ] + ["manual"]

        selected = st.selectbox(
            "Review an event",
            choices,
            format_func=lambda value: (
                "Add a missed bounce"
                if value == "manual"
                else (
                    f"Frame {value} · {value / info.fps:.2f}s"
                    + (" · Reviewed" if str(value) in reviews else "")
                )
            ),
            key=f"bounce_event_{state_key}",
        )

        if selected == "manual":
            frame_index = min(
                int(st.number_input(
                    "Frame containing the bounce",
                    min_value=0,
                    max_value=max(1, info.frame_count - 1),
                    step=1,
                    key=f"manual_bounce_frame_{state_key}",
                )),
                info.frame_count - 1,
            )
        else:
            frame_index = selected

        frame = read_ball_frame(video_path, frame_index)

        if frame is not None:
            height, width = frame.shape[:2]
            candidate = candidates_by_frame.get(frame_index)

            preview = frame.copy()

            if candidate is not None:
                cv2.circle(
                    preview,
                    (
                        round(candidate["x"]),
                        round(candidate["y"]),
                    ),
                    10,
                    (255, 220, 0),
                    3,
                )

            preview_width = min(1000, width)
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
                f"Frame {frame_index} · "
                f"{frame_index / info.fps:.2f}s. "
                "Click the ground contact location for a bounce."
            )

            click = streamlit_image_coordinates(
                Image.fromarray(preview),
                key=f"bounce_click_{state_key}_{frame_index}",
            )

            event_type = st.radio(
                "Event type",
                ["bounce", "racket contact", "other", "unsure"],
                horizontal=True,
                key=f"bounce_type_{state_key}_{frame_index}",
            )

            use_candidate = False

            if candidate is not None and event_type == "bounce":
                use_candidate = st.checkbox(
                    "Use suggested ball position as ground contact",
                    value=False,
                    key=f"bounce_suggestion_{state_key}_{frame_index}",
                )

            if st.button(
                "Save event review",
                key=f"save_bounce_{state_key}",
            ):
                if event_type == "bounce":
                    if use_candidate and candidate is not None:
                        x = candidate["x"]
                        y = candidate["y"]

                    elif (
                        isinstance(click, dict)
                        and click.get("x") is not None
                        and click.get("y") is not None
                    ):
                        x = click["x"] * width / preview_width
                        y = click["y"] * height / preview_height

                    else:
                        st.warning("Click the ground contact location first.")
                        return

                    try:
                        court_x, court_y = image_to_court(
                            x, y, mapping
                        )
                    except ValueError as exc:
                        st.error(str(exc))
                        return

                    reviews[str(frame_index)] = {
                        "frame": frame_index,
                        "type": "bounce",
                        "image_x": float(x),
                        "image_y": float(y),
                        "court_x": court_x,
                        "court_y": court_y,
                    }

                else:
                    reviews[str(frame_index)] = {
                        "frame": frame_index,
                        "type": event_type,
                    }

                st.session_state[state_key] = reviews
                st.success("Event review saved.")
                st.rerun()

        else:
            st.warning("Could not read this frame.")

        st.markdown("### Confirmed bounce map")

        st.image(
            render_bounce_map(reviews, mapping),
            width=420,
        )

        st.download_button(
            "Download confirmed bounces",
            data=export_bounces(reviews, info.fps),
            file_name="rallylens_bounces.csv",
            mime="text/csv",
        )