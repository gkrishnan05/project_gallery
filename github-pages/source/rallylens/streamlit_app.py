from __future__ import annotations

import hashlib

import tempfile
from pathlib import Path

import streamlit as st

from rallylens.video import VideoInfo, inspect_video, read_frame

import cv2
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

from rallylens.court import make_court_mapping
from rallylens.players import render_court_trace, track_player_positions

from rallylens.players import (
    render_court_trace,
    render_detection_review,
)
from rallylens.tracking_quality import analyze_players
from rallylens.detection import render_debug_view
from rallylens.ball import detect_ball_at_frame
from rallylens.ball import detect_ball_at_frame
from rallylens.ball_tracking import (
    read_ball_frame,
    track_ball_forward,
    render_ball_path,
)
from rallylens.ball_refinement import refine_ball_between_corrections
from rallylens.tracknet import track_ball_tracknet
from rallylens.replay import render_tracking_replay
from rallylens.tracking_dashboard import render_tracking_dashboard


st.set_page_config(page_title="RallyLens", page_icon="🎾", layout="wide")
st.title("RallyLens")
st.caption("Local-first tennis video analysis · MVP scaffold")

st.info(
    "First milestone: inspect a fixed-camera clip and confirm it contains a usable full-court view. "
    "Automatic player and ball tracking will be added in later milestones."
)

video_file = st.file_uploader("Choose a short tennis video", type=["mp4", "mov", "avi", "m4v"])

if video_file is not None:
    video_signature = (video_file.name, hashlib.sha256(video_file.getbuffer()).hexdigest())

    if st.session_state.get("video_signature") != video_signature:
        st.session_state["video_signature"] = video_signature
        st.session_state["court_corners"] = []
        st.session_state["court_click_generation"] = (
            st.session_state.get("court_click_generation", 0) + 1
            )
        st.session_state["last_corner_click_signature"] = None
        st.session_state["player_points"] = []
        st.session_state["player_points_signature"] = None
    suffix = Path(video_file.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
        temp_file.write(video_file.getbuffer())
        local_video_path = Path(temp_file.name)

    try:
        info: VideoInfo = inspect_video(local_video_path)
        if info.frame_count <= 0 or info.fps <= 0:
            st.error("Could not read video metadata. Try exporting the clip as MP4 (H.264).")
        else:
            left, right = st.columns([1, 2])
            with left:
                st.subheader("Clip details")
                st.metric("Duration", f"{info.duration_seconds:.1f} sec")
                st.metric("Frame rate", f"{info.fps:.1f} fps")
                st.metric("Resolution", f"{info.width} × {info.height}")
                st.caption(f"{info.frame_count:,} frames")

            with right:
                st.subheader("Frame preview")
                max_time = max(0.0, info.duration_seconds - 0.01)
                time_seconds = st.slider(
                    "Scrub through the clip",
                    min_value=0.0,
                    max_value=max_time,
                    value=min(max_time, info.duration_seconds / 2),
                    step=max(0.01, min(0.1, 1 / info.fps)),
                    format="%.2f s",
                )
                frame = read_frame(local_video_path, time_seconds)
                if frame is None:
                    st.warning("Could not decode a frame at that timestamp.")
                else:
                    st.image(frame, caption=f"Frame at {time_seconds:.2f} seconds", width="stretch")

            if frame is not None:
                st.divider()
                st.subheader("Calibrate the court")
                st.write(
                    "Click the four outside court corners in this order: "
                    "top-left, top-right, bottom-right, bottom-left."
                )

                court_type = st.selectbox(
                    "Court to map",
                    ["doubles", "singles"],
                    key="court_type",
                )

                display_width = min(frame.shape[1], 1000)
                scale = display_width / frame.shape[1]
                display_height = max(1, round(frame.shape[0] * scale))

                preview = cv2.resize(
                    frame,
                    (display_width, display_height),
                    interpolation=cv2.INTER_AREA,
                )

                click = streamlit_image_coordinates(
                    Image.fromarray(preview),
                    key=f"court_corner_selector_{st.session_state.setdefault('court_click_generation', 0)}",
                )

                corners = st.session_state.setdefault("court_corners", [])

                if (
                    isinstance(click, dict)
                    and click.get("x") is not None
                    and click.get("y") is not None
                    and len(corners) < 4
                ):
                    click_signature = (
                        click.get("t"),
                        float(click["x"]),
                        float(click["y"]),
                    )

                    if click_signature != st.session_state.get("last_corner_click_signature"):
                        x = float(click["x"]) / scale
                        y = float(click["y"]) / scale
                        corners.append((x, y))
                        st.session_state["last_corner_click_signature"] = click_signature

                corner_labels = [
                    "Top-left",
                    "Top-right",
                    "Bottom-right",
                    "Bottom-left",
                ]

                if corners:
                    overlay = frame.copy()

                    for index, (x, y) in enumerate(corners):
                        point = (round(x), round(y))
                        cv2.circle(overlay, point, 9, (255, 40, 40), -1)
                        cv2.putText(
                            overlay,
                            str(index + 1),
                            (point[0] + 10, point[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (255, 40, 40),
                            2,
                            cv2.LINE_AA,
                        )

                    st.image(
                        overlay,
                        caption="Selected corners, numbered in click order",
                        width="stretch",
                    )

                number_selected = len(corners)
                st.caption(f"Corners selected: {number_selected}/4")

                if number_selected < 4:
                    st.caption(f"Next corner: {corner_labels[number_selected]}")

                undo_col, reset_col = st.columns(2)

                if undo_col.button(
                    "Undo last corner",
                    disabled=(number_selected == 0),
                ):
                    corners.pop()
                    st.session_state["court_click_generation"] += 1
                    st.session_state["last_corner_click_signature"] = None
                    st.rerun()

                if reset_col.button(
                    "Reset corners",
                    disabled=(number_selected == 0),
                ):
                    st.session_state["court_corners"] = []
                    st.session_state["court_click_generation"] += 1
                    st.session_state["last_corner_click_signature"] = None
                    st.rerun()

                if len(corners) == 4:
                    try:
                        mapping = make_court_mapping(corners, court_type)

                        st.success(
                            f"Court mapping ready: "
                            f"{mapping.width_m:.2f} m wide × "
                            f"{mapping.length_m:.2f} m long."
                        )

                        st.caption(
                            "This mapping applies to points on the court surface, "
                            "such as player foot positions and ball bounce locations. "
                            "It does not give true court coordinates for an airborne ball."
                        )

                        st.session_state["court_mapping_matrix"] = (
                            mapping.image_to_court_matrix
                        )

                        calibration_signature = (
                            video_signature,
                            court_type,
                            tuple((round(x, 2), round(y, 2)) for x, y in corners),
                        )

                        render_tracking_dashboard(
                            video_path=local_video_path,
                            info=info,
                            mapping=mapping,
                            calibration_signature=calibration_signature,
                        )

                    except ValueError as exc:
                        st.error(f"Could not calibrate these corners: {exc}")
    except (OSError, ValueError) as exc:
        st.error(f"Could not inspect this video: {exc}")
    finally:
        local_video_path.unlink(missing_ok=True)
else:
    st.markdown("Upload a short clip to check its resolution, frame rate, duration, and framing.")

