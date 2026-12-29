import streamlit as st

from .tracking_quality import analyze_players
from .tracknet import track_ball_tracknet
from .replay import render_tracking_replay
from .ball_tracking import read_ball_frame, render_ball_path
from .players import render_detection_review
from .detection import render_debug_view
from .tracking_validation import render_tracking_validation
from .bounce_review import render_bounce_review


def render_tracking_dashboard(
    video_path,
    info,
    mapping,
    calibration_signature,
):
    st.subheader("Match analysis")

    if st.button(
        "Analyze match",
        type="primary",
        key="analyze_match",
    ):
        try:
            progress = st.progress(0)
            status = st.empty()

            status.info("Tracking players...")

            players = analyze_players(
                video_path=video_path,
                fps=info.fps,
                mapping=mapping,
                frame_stride=3,
            )

            progress.progress(35)
            status.info("Tracking the ball...")

            ball = track_ball_tracknet(
                video_path=video_path,
                start_frame=0,
                duration=info.duration_seconds,
            )

            progress.progress(75)
            status.info("Generating annotated replay...")

            replay = render_tracking_replay(
                video_path=video_path,
                player_points=players.observed,
                ball_points=ball,
                start_frame=0,
                end_frame=info.frame_count,
            )

            st.session_state["match_results"] = {
                "signature": calibration_signature,
                "players": players,
                "ball": ball,
                "replay": replay,
            }

            progress.progress(100)
            status.success("Match analysis complete.")

        except Exception as exc:
            st.error(f"Match analysis failed: {exc}")

    results = st.session_state.get("match_results")

    if (
        results is None
        or results["signature"] != calibration_signature
    ):
        return

    players = results["players"]
    ball = results["ball"]

    # Main playback interface
    st.video(results["replay"])

    st.download_button(
        "Download annotated replay",
        data=results["replay"],
        file_name="rallylens_match.mp4",
        mime="video/mp4",
    )

    render_bounce_review(
        video_path=video_path,
        info=info,
        mapping=mapping,
        ball=ball,
        player_points=players.observed,
        calibration_signature=calibration_signature,
    )

    # Optional diagnostics
    with st.expander("Stats and debugging"):
        render_tracking_validation(
            video_path=video_path,
            info=info,
            players=players,
            ball=ball,
        )
        st.markdown("### Tracking coverage")

        detected_ball = sum(
            p["source"] == "detected"
            for p in ball
        )

        unknown_ball = sum(
            p["source"] == "unknown"
            for p in ball
        )

        ball_coverage = (
            100 * detected_ball / len(ball)
            if ball else 0
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Far player",
            f"{players.coverage(1):.1f}%",
        )

        col2.metric(
            "Near player",
            f"{players.coverage(2):.1f}%",
        )

        col3.metric(
            "Ball coverage",
            f"{ball_coverage:.1f}%",
        )

        st.caption(
            f"Ball frames detected: {detected_ball:,} · "
            f"Unknown: {unknown_ball:,}"
        )

        st.markdown("### Court movement")

        from .players import render_court_trace

        court_image = render_court_trace(
            players.points,
            mapping.width_m,
            mapping.length_m,
        )

        st.image(
            court_image,
            caption="Player movement on court",
            width=420,
        )

        st.markdown("### Frame inspector")

        frame_index = int(
            st.number_input(
                "Frame number",
                min_value=0,
                max_value=max(1, info.frame_count - 1),
                value=0,
                step=1,
                key="match_inspect_frame",
            )
        )

        frame_index = min(
            frame_index,
            info.frame_count - 1,
        )

        frame = read_ball_frame(
            video_path,
            frame_index,
        )

        if frame is None:
            st.warning("Could not read this frame.")
            return

        st.caption(
            f"Frame {frame_index} · "
            f"{frame_index / info.fps:.2f} seconds"
        )

        # Display ball predictions.
        ball_frame = render_ball_path(
            frame,
            ball,
            frame_index,
        )

        st.image(
            ball_frame,
            caption="Ball trajectory",
            width="stretch",
        )

        # Find the nearest sampled player detection.
        observed_frames = {
            p.frame_index
            for p in players.observed
        }

        if observed_frames:
            nearest = min(
                observed_frames,
                key=lambda f: abs(f - frame_index),
            )

            if abs(nearest - frame_index) <= 1:
                player_frame = read_ball_frame(
                    video_path,
                    nearest,
                )

                if player_frame is not None:
                    review = render_detection_review(
                        frame_rgb=player_frame,
                        points=players.observed,
                        target_frame_index=nearest,
                        fps=info.fps,
                    )

                    if review is not None:
                        annotated, _ = review

                        st.image(
                            annotated,
                            caption="Player detections",
                            width="stretch",
                        )

        if st.button(
            "Inspect raw player detections",
            key="match_debug_players",
        ):
            with st.spinner("Running detection debug..."):
                raw, accepted, raw_count, accepted_count = (
                    render_debug_view(
                        frame_rgb=frame,
                        mapping=mapping,
                        observed=players.observed,
                        frame_index=frame_index,
                    )
                )

            left, right = st.columns(2)

            with left:
                st.image(
                    raw,
                    caption=f"Raw detections · {raw_count}",
                    width="stretch",
                )

            with right:
                st.image(
                    accepted,
                    caption=f"Accepted players · {accepted_count}",
                    width="stretch",
                )