"""Facial ratios and measurements from MediaPipe pixel coordinates."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.preprocess import FloatImage

RATIO_NAMES = ("R1", "R2", "R3", "R4", "R5")


@dataclass(frozen=True)
class FaceGeometry:
    """Ratios, their source measurements, and points used by the overlay."""

    ratios: FloatImage
    measurements: dict[str, float]
    segments: dict[str, FloatImage]
    contours: dict[str, FloatImage]
    landmarks: dict[int, list[float]]
    height_landmark_ids: tuple[int, int]


def polygon_area(points: FloatImage) -> float:
    """Area of an ordered polygon in pixel² by the shoelace formula."""
    x, y = points.astype(np.float64).T
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def measure_geometry(points: FloatImage | None, settings: dict[str, Any]) -> FaceGeometry | None:
    """Measure R1–R5, returning no measurement for missing or degenerate landmarks.

    Eye and oval cycles in config.yaml follow FaceLandmarksConnections in
    MediaPipe 0.10.32. The numbered Face Landmarker map places 10/152 at the
    forehead/chin oval, 61/291 at the mouth corners and 168/2 at the nose root/base.
    """
    if points is None:
        return None
    indices = {index for group in settings.values() for index in group}
    if points.ndim != 2 or points.shape[1] != 2 or max(indices) >= len(points):
        return None
    if not np.isfinite(points[sorted(indices)]).all():
        return None

    contours = {name: points[settings[name]] for name in ("left_eye", "right_eye", "face_oval")}
    centers = np.stack([contours[name].mean(axis=0) for name in ("left_eye", "right_eye")])
    width_points = points[settings["face_width"]]
    width = width_points.copy()
    width[:, 1] = width_points[:, 1].mean()
    segments = {
        "W_f": width,
        "H_f": points[settings["face_height"]],
        "D_eyes": centers,
        "W_m": points[settings["mouth_width"]],
        "H_n": points[settings["nose_height"]],
    }
    measurements = {
        name: float(np.linalg.norm(segment[1] - segment[0]))
        for name, segment in segments.items()
    }
    measurements["A_eyes"] = polygon_area(contours["left_eye"]) + polygon_area(contours["right_eye"])
    measurements["A_f"] = polygon_area(contours["face_oval"])
    face_width, face_height, face_area = (measurements[name] for name in ("W_f", "H_f", "A_f"))
    if min(face_width, face_height, face_area) <= np.finfo(np.float32).eps:
        return None
    ratios = np.array([
        face_width / face_height,
        measurements["D_eyes"] / face_width,
        measurements["W_m"] / face_width,
        measurements["H_n"] / face_height,
        measurements["A_eyes"] / face_area,
    ], dtype=np.float32)
    if not np.isfinite(ratios).all():
        return None
    forehead, chin = settings["face_height"]
    return FaceGeometry(
        ratios, measurements, segments, contours,
        {index: points[index].tolist() for index in sorted(indices)}, (forehead, chin),
    )
