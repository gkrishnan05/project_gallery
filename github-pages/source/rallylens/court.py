from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


COURT_LENGTH_M = 23.77
DOUBLES_WIDTH_M = 10.97
SINGLES_WIDTH_M = 8.23


@dataclass(frozen=True)
class CourtMapping:
    """Maps image pixels to a top-down tennis court in metres."""

    image_to_court_matrix: np.ndarray
    width_m: float
    length_m: float

    def image_points_to_court(self, points: np.ndarray) -> np.ndarray:
        """Convert points shaped (N, 2) from image pixels to court metres."""
        points = np.asarray(points, dtype=np.float32)

        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("points must have shape (N, 2)")

        mapped = cv2.perspectiveTransform(
            points.reshape(-1, 1, 2),
            self.image_to_court_matrix,
        )
        return mapped.reshape(-1, 2)


def make_court_mapping(
    image_corners: list[tuple[float, float]] | np.ndarray,
    court_type: str = "doubles",
) -> CourtMapping:
    """Build a perspective mapping from four clicked image corners.

    The image corners must be in this order:
    top-left, top-right, bottom-right, bottom-left.
    """

    court_widths = {
        "singles": SINGLES_WIDTH_M,
        "doubles": DOUBLES_WIDTH_M,
    }

    if court_type not in court_widths:
        raise ValueError("court_type must be 'singles' or 'doubles'")

    source_corners = np.asarray(image_corners, dtype=np.float32)

    if source_corners.shape != (4, 2):
        raise ValueError("Provide exactly four (x, y) corners")

    if not np.isfinite(source_corners).all():
        raise ValueError("Corner coordinates must be finite numbers")

    area = abs(cv2.contourArea(source_corners.reshape(-1, 1, 2)))
    if area < 100:
        raise ValueError("The selected corners do not form a usable court")

    width_m = court_widths[court_type]

    court_corners = np.array(
        [
            [0.0, 0.0],
            [width_m, 0.0],
            [width_m, COURT_LENGTH_M],
            [0.0, COURT_LENGTH_M],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(source_corners, court_corners)

    return CourtMapping(
        image_to_court_matrix=matrix,
        width_m=width_m,
        length_m=COURT_LENGTH_M,
    )