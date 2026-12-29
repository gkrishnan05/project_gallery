from math import hypot


def filter_ball_path(points, fps, width, height):
    """Reject isolated detections that jump away from the trajectory."""

    if fps <= 0:
        raise ValueError("FPS must be positive.")

    result = [dict(point) for point in points]
    result.sort(key=lambda p: p["frame"])

    diagonal = hypot(width, height)

    def valid(point):
        return (
            point.get("x") is not None
            and point.get("y") is not None
        )

    def distance(a, b):
        return hypot(
            a["x"] - b["x"],
            a["y"] - b["y"],
        )

    def allowed_distance(a, b):
        elapsed = (b["frame"] - a["frame"]) / fps
        return diagonal * (0.01 + 2.0 * elapsed)

    rejected = set()

    for i in range(1, len(result) - 1):
        previous = result[i - 1]
        current = result[i]
        following = result[i + 1]

        if not all(valid(p) for p in (
            previous,
            current,
            following,
        )):
            continue

        # Only compare neighboring video frames.
        if (
            current["frame"] - previous["frame"] != 1
            or following["frame"] - current["frame"] != 1
        ):
            continue

        jump_in = distance(previous, current)
        jump_out = distance(current, following)
        bridge = distance(previous, following)

        # A single implausible jump followed by a return
        # is likely to be an incorrect detection.
        if (
            jump_in > allowed_distance(previous, current)
            and jump_out > allowed_distance(current, following)
            and bridge <= allowed_distance(previous, following)
        ):
            rejected.add(i)

    for i in rejected:
        result[i]["x"] = None
        result[i]["y"] = None
        result[i]["confidence"] = None
        result[i]["source"] = "unknown"

    return result