"""Combine the four descriptor groups for a preprocessed portrait."""

import logging
from typing import Any

import numpy as np

from src.features.color import color_features
from src.features.geometry import FaceGeometry, measure_geometry
from src.features.shape import ShapeDetails, shape_details
from src.features.texture import TextureDetails, texture_details
from src.preprocess import FloatImage, PreprocessedImage

LOGGER = logging.getLogger(__name__)


def extract_all(
    image: PreprocessedImage,
    config: dict[str, Any],
    *,
    geometry_mean: FloatImage | None = None,
    landmark_evaluated: bool = True,
    include_details: bool = False,
) -> dict[str, FloatImage | FaceGeometry | TextureDetails | ShapeDetails | bool | None]:
    """Return the raw groups, measured geometry, and the landmark status.

    Use a supplied corpus mean if geometry is unavailable. When the mean is
    unknown, keep the geometry vector missing so the caller can fit it later.
    """
    features = config["features"]
    color = features["color"]
    geometry = measure_geometry(image.landmarks, features["geometry"])
    if geometry is not None:
        ratios = geometry.ratios
    else:
        if landmark_evaluated:
            LOGGER.warning("Không có landmark hợp lệ để đo hình học.")
        ratios = None if geometry_mean is None else np.asarray(geometry_mean, dtype=np.float32).copy()
        if ratios is not None and (ratios.shape != (5,) or not np.isfinite(ratios).all()):
            raise ValueError("Trung bình hình học phải gồm 5 giá trị hữu hạn.")
    texture = texture_details(image.gray, features["texture"])
    shape = shape_details(image.gray, features["shape"], visualize=include_details)
    result = {
        "color": color_features(image.rgb, image.hsv, color["rgb_bins"], color["hsv_bins"]),
        "texture": texture.vector(),
        "shape": shape.vector(),
        "geometry": ratios,
        "geometry_details": geometry,
        "landmark_ok": geometry is not None,
    }
    if include_details:
        result.update(texture_details=texture, shape_details=shape)
    return result
