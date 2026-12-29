from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile

import cv2
import imageio_ffmpeg


def render_tracking_replay(
    video_path,
    player_points,
    ball_points,
    start_frame=0,
    end_frame=None,
):
    """Create a playable video with player and ball overlays."""

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError("Could not open the video.")

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0 or width <= 0 or height <= 0:
            raise ValueError("Invalid video metadata.")

        start_frame = max(0, int(start_frame))

        if end_frame is None:
            end_frame = frame_count

        end_frame = min(int(end_frame), frame_count)

        if end_frame <= start_frame:
            raise ValueError("Invalid replay range.")

        # Index observed player positions by frame.
        players_by_frame = {}

        for point in player_points:
            if point.is_interpolated:
                continue

            players_by_frame.setdefault(
                point.frame_index,
                [],
            ).append(point)

        # Index ball positions by frame.
        ball_by_frame = {
            point["frame"]: point
            for point in ball_points
            if point.get("x") is not None
            and point.get("y") is not None
        }

        # Player tracking currently samples every 3 frames.
        # Use the closest observation within one frame.
        def get_players_at_frame(frame_index):
            nearby = []

            for offset in (0, -1, 1):
                nearby.extend(
                    players_by_frame.get(
                        frame_index + offset,
                        [],
                    )
                )

            selected = {}

            for point in nearby:
                distance = abs(
                    point.frame_index - frame_index
                )

                previous = selected.get(point.track_id)

                if previous is None:
                    selected[point.track_id] = point
                elif distance < abs(
                    previous.frame_index - frame_index
                ):
                    selected[point.track_id] = point

            return list(selected.values())

        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            start_frame,
        )

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

        duration = (end_frame - start_frame) / fps

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "rallylens_replay.mp4"
            log_path = Path(temp_dir) / "ffmpeg.log"

            command = [
                ffmpeg,
                "-y",
                "-loglevel", "error",

                # Annotated frames from OpenCV.
                "-f", "rawvideo",
                "-pix_fmt", "bgr24",
                "-s", f"{width}x{height}",
                "-r", str(fps),
                "-i", "pipe:0",

                # Original audio, when available.
                "-ss", str(start_frame / fps),
                "-i", str(video_path),

                "-map", "0:v:0",
                "-map", "1:a:0?",

                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "23",

                # H.264 requires even dimensions.
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-pix_fmt", "yuv420p",

                "-c:a", "aac",
                "-movflags", "+faststart",
                "-t", str(duration),

                str(output_path),
            ]

            with log_path.open("wb") as log:
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stderr=log,
                    stdout=subprocess.DEVNULL,
                )

                try:
                    for frame_index in range(
                        start_frame,
                        end_frame,
                    ):
                        ok, frame = capture.read()

                        if not ok:
                            break

                        # Draw the players.
                        for player in get_players_at_frame(
                            frame_index
                        ):
                            x1 = int(player.box_x1)
                            y1 = int(player.box_y1)
                            x2 = int(player.box_x2)
                            y2 = int(player.box_y2)

                            # OpenCV uses BGR colors.
                            color = (
                                (70, 220, 50)
                                if player.track_id == 2
                                else (255, 200, 0)
                            )

                            label = (
                                "Near player"
                                if player.track_id == 2
                                else "Far player"
                            )

                            cv2.rectangle(
                                frame,
                                (x1, y1),
                                (x2, y2),
                                color,
                                3,
                            )

                            cv2.putText(
                                frame,
                                label,
                                (x1, max(25, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                color,
                                2,
                                cv2.LINE_AA,
                            )

                        # Draw the ball at its tracked frame.
                        ball = ball_by_frame.get(frame_index)

                        if ball is not None:
                            center = (
                                round(ball["x"]),
                                round(ball["y"]),
                            )

                            cv2.circle(
                                frame,
                                center,
                                8,
                                (0, 220, 255),
                                -1,
                                cv2.LINE_AA,
                            )

                        # Draw the original video timestamp.
                        timestamp = frame_index / fps

                        cv2.putText(
                            frame,
                            f"RallyLens  {timestamp:.2f}s",
                            (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )

                        process.stdin.write(
                            frame.tobytes()
                        )

                    process.stdin.close()
                    return_code = process.wait()

                except Exception:
                    process.kill()
                    process.wait()
                    raise

            if return_code != 0:
                raise RuntimeError(
                    log_path.read_text(errors="replace")
                )

            return output_path.read_bytes()

    finally:
        capture.release()