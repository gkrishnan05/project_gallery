from __future__ import annotations


import cv2
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

from .bounce_detection import find_bounce_candidates
from .ball_tracking import read_ball_frame
from .bounce_analysis import (
    image_to_court,
    render_bounce_map,
    export_bounces,
)


def find_motion_events(
    ball, fps, width, height, player_points=None, sensitivity=0.30,
):
    """Find vertical reversals and flag nearby players for review."""
    candidates = find_bounce_candidates(ball, fps, width, height, sensitivity)
    players_by_frame = {}
    for point in player_points or []:
        players_by_frame.setdefault(point.frame_index, []).append(point)
    player_gap = max(1, round(fps * 0.07))
    pad = height * 0.025
    for candidate in candidates:
        frame, x, y = candidate["frame"], candidate["x"], candidate["y"]
        candidate["near_player"] = any(
            player.box_x1 - pad <= x <= player.box_x2 + pad
            and player.box_y1 - pad <= y <= player.box_y2 + pad
            for f in range(frame - player_gap, frame + player_gap + 1)
            for player in players_by_frame.get(f, [])
        )
    return candidates


def diagnose_bounce_coverage(
    reviews,
    ball,
    candidate_frames,
    fps,
):
    """Inspect tracking coverage around confirmed bounces."""

    detected_frames = {
        int(p["frame"])
        for p in ball
        if p.get("source") == "detected"
        and p.get("x") is not None
        and p.get("y") is not None
    }

    tolerance = max(1, round(fps * 0.10))
    report = []

    for event in reviews.values():
        if event["type"] != "bounce":
            continue

        frame = event["frame"]

        before = sum(
            f in detected_frames
            for f in range(
                max(0, frame - tolerance),
                frame,
            )
        )

        after = sum(
            f in detected_frames
            for f in range(
                frame + 1,
                frame + tolerance + 1,
            )
        )

        nearby_proposal = any(
            abs(frame - candidate) <= tolerance
            for candidate in candidate_frames
        )

        report.append({
            "frame": frame,
            "time": round(frame / fps, 2),
            "detections_before": before,
            "detections_after": after,
            "proposal_nearby": nearby_proposal,
        })

    return sorted(
        report,
        key=lambda row: row["frame"],
    )

def render_bounce_review(
    video_path,
    info,
    mapping,
    ball,
    player_points,
    calibration_signature,
):
    """Review motion events using neighboring video frames."""

    session_id = str(hash(calibration_signature))
    review_key = f"bounce_reviews_{hash(calibration_signature)}"
    frame_key = f"bounce_review_frame_{session_id}"

    reviews = st.session_state.setdefault(
        review_key, {}
    )

    with st.expander("Bounce detection and review"):
        st.caption(
            "Candidates require downward motion followed by upward motion in "
            "the image. Racket contacts can still look similar; review each event."
        )
        sensitivity = st.slider(
            "Detection sensitivity",
            min_value=0.15,
            max_value=0.70,
            value=0.30,
            step=0.05,
            help="Lower values allow noisier reversals. Higher values require cleaner motion.",
            key=f"bounce_sensitivity_{session_id}",
        )

        candidates = find_motion_events(
            ball=ball,
            fps=info.fps,
            width=info.width,
            height=info.height,
            player_points=player_points,
            sensitivity=sensitivity,
        )

        candidate_lookup = {
            p["frame"]: p
            for p in candidates
        }

        candidate_frames = sorted(candidate_lookup)

        with st.container():
            st.markdown("### Bounce detection diagnostics")

            diagnostics = diagnose_bounce_coverage(
                reviews=reviews,
                ball=ball,
                candidate_frames=candidate_frames,
                fps=info.fps,
            )

            if not diagnostics:
                st.caption(
                    "Confirm actual bounces to diagnose "
                    "tracking around them."
                )

            for row in diagnostics:
                status = (
                    "Proposed"
                    if row["proposal_nearby"]
                    else "Missed"
                )

                st.write(
                    f"Frame {row['frame']} · "
                    f"{row['time']:.2f}s · {status} · "
                    f"Ball detections before "
                    f"{row['detections_before']} · "
                    f"after {row['detections_after']}"
                )

        pending = [
            f for f in candidate_frames
            if str(f) not in reviews
        ]

        confirmed = sum(
            event["type"] == "bounce"
            for event in reviews.values()
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Possible events", len(candidates))
        col2.metric("Awaiting review", len(pending))
        col3.metric("Confirmed bounces", confirmed)

        if frame_key not in st.session_state:
            st.session_state[frame_key] = (
                candidate_frames[0]
                if candidate_frames else 0
            )

        def move_frame(offset):
            st.session_state[frame_key] = min(
                info.frame_count - 1,
                max(0, st.session_state[frame_key] + offset),
            )

        def next_pending():
            current = st.session_state[frame_key]

            later = [
                f for f in pending
                if f > current
            ]

            if later:
                st.session_state[frame_key] = later[0]
            elif pending:
                st.session_state[frame_key] = pending[0]

        def jump_to_candidate():
            selected = st.session_state.get(
                f"bounce_jump_{session_id}"
            )

            if selected is not None:
                st.session_state[frame_key] = selected

        if candidate_frames:
            st.selectbox(
                "Jump to a possible event",
                options=[None] + candidate_frames,
                format_func=lambda f: (
                    "Select an event"
                    if f is None
                    else (
                        f"{f / info.fps:.2f}s · Frame {f}"
                        + (" · Reviewed" if str(f) in reviews else "")
                        + (
                            " · Near player"
                            if candidate_lookup[f]["near_player"]
                            else ""
                        )
                    )
                ),
                key=f"bounce_jump_{session_id}",
                on_change=jump_to_candidate,
            )

        nav1, nav2, nav3, nav4 = st.columns(4)

        nav1.button(
            "Previous frame",
            on_click=move_frame,
            args=(-1,),
            key=f"bounce_prev_{session_id}",
        )

        nav2.button(
            "Next frame",
            on_click=move_frame,
            args=(1,),
            key=f"bounce_next_{session_id}",
        )

        nav3.button(
            "Next event",
            on_click=next_pending,
            disabled=not pending,
            key=f"bounce_next_event_{session_id}",
        )

        nav4.button(
            "Forward 5 frames",
            on_click=move_frame,
            args=(5,),
            key=f"bounce_forward_{session_id}",
        )

        frame_index = int(
            st.number_input(
                "Review frame",
                min_value=0,
                max_value=max(1, info.frame_count - 1),
                step=1,
                key=frame_key,
                disabled=info.frame_count <= 1,
            )
        )

        frame_index = min(
            frame_index,
            info.frame_count - 1,
        )

        # Show surrounding frames for context.
        offsets = (-2, 0, 2)
        preview_columns = st.columns(3)

        for column, offset in zip(preview_columns, offsets):
            nearby = frame_index + offset

            if not 0 <= nearby < info.frame_count:
                continue

            image = read_ball_frame(video_path, nearby)

            if image is not None:
                with column:
                    st.image(
                        image,
                        caption=(
                            f"Frame {nearby}"
                            + (" · Current" if offset == 0 else "")
                        ),
                        width="stretch",
                    )

        frame = read_ball_frame(
            video_path,
            frame_index,
        )

        if frame is None:
            st.warning("Could not read this frame.")
            return

        height, width = frame.shape[:2]

        candidate = candidate_lookup.get(frame_index)
        saved = reviews.get(str(frame_index))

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
            f"Frame {frame_index} · "
            f"{frame_index / info.fps:.3f}s. "
            "Click the ground contact point to correct a bounce."
        )

        click = streamlit_image_coordinates(
            Image.fromarray(preview),
            key=f"bounce_location_{session_id}_{frame_index}",
        )

        if saved:
            st.caption(
                f"Saved review: {saved['type']}"
            )

        use_prediction = False

        if candidate is not None:
            use_prediction = st.checkbox(
                "Use suggested position for this bounce",
                value=False,
                key=f"use_bounce_{session_id}_{frame_index}",
            )

        def save_bounce():
            if use_prediction and candidate is not None:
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
                st.warning(
                    "Click the ground contact point first."
                )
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

            st.session_state[review_key] = reviews
            st.rerun()

        action1, action2, action3 = st.columns(3)

        with action1:
            if st.button(
                "Confirm bounce",
                key=f"confirm_bounce_{session_id}",
            ):
                save_bounce()

        with action2:
            if st.button(
                "Racket contact",
                key=f"contact_bounce_{session_id}",
            ):
                reviews[str(frame_index)] = {
                    "frame": frame_index,
                    "type": "racket contact",
                }

                st.session_state[review_key] = reviews
                st.rerun()

        with action3:
            if st.button(
                "Reject event",
                key=f"reject_bounce_{session_id}",
            ):
                reviews[str(frame_index)] = {
                    "frame": frame_index,
                    "type": "other",
                }

                st.session_state[review_key] = reviews
                st.rerun()

        if saved:
            if st.button(
                "Remove saved review",
                key=f"remove_bounce_{session_id}",
            ):
                reviews.pop(str(frame_index), None)
                st.session_state[review_key] = reviews
                st.rerun()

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
            key=f"download_bounces_{session_id}",
        )