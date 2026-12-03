"""Sobel Edge Histogram and scikit-image HOG descriptors."""

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from skimage.feature import hog

from src.preprocess import FloatImage


def edge_histogram(gray: FloatImage, grid: tuple[int, int], bins: int) -> FloatImage:
    """Accumulate unsigned Sobel orientation bins weighted by magnitude, then L1-normalize."""
    return _edge_details(gray, grid, bins)[0].ravel()


def _edge_details(
    gray: FloatImage, grid: tuple[int, int], bins: int,
) -> tuple[FloatImage, FloatImage]:
    """Return per-cell unsigned orientation histograms and Sobel magnitude."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    magnitude = np.hypot(gx, gy)
    orientation = np.mod(np.arctan2(gy, gx), np.pi)
    indices = np.minimum((orientation * (bins / np.pi)).astype(np.intp), bins - 1)

    histograms = []
    for y in np.array_split(np.arange(gray.shape[0]), grid[0]):
        for x in np.array_split(np.arange(gray.shape[1]), grid[1]):
            cell = np.ix_(y, x)
            hist = np.bincount(indices[cell].ravel(), weights=magnitude[cell].ravel(), minlength=bins)
            total = hist.sum()
            histograms.append(hist / total if total > 0 else hist)
    return np.asarray(histograms, dtype=np.float32).reshape(*grid, bins), magnitude


def hog_features(
    gray: FloatImage, settings: dict[str, Any], *, visualize: bool = False
) -> tuple[FloatImage, FloatImage | None]:
    """Return HOG at the configured block stride and an optional illustration."""
    result = hog(
        gray,
        orientations=settings["orientations"],
        pixels_per_cell=tuple(settings["pixels_per_cell"]),
        cells_per_block=tuple(settings["cells_per_block"]),
        block_norm=settings["block_norm"],
        visualize=visualize,
        feature_vector=False,
    )
    blocks, illustration = result if visualize else (result, None)
    row_stride, column_stride = settings["block_stride_cells"]
    vector = blocks[::row_stride, ::column_stride].ravel().astype(np.float32)
    return vector, None if illustration is None else illustration.astype(np.float32)


@dataclass(frozen=True)
class ShapeDetails:
    """Sobel, Edge Histogram and HOG data used to generate the shape descriptor."""

    edges: FloatImage
    magnitude: FloatImage
    hog_vector: FloatImage
    hog_image: FloatImage | None

    def vector(self) -> FloatImage:
        """Concatenate Edge Histogram and HOG in descriptor order."""
        return np.concatenate((self.edges.ravel(), self.hog_vector))


def shape_details(gray: FloatImage, settings: dict[str, Any], *, visualize: bool) -> ShapeDetails:
    """Compute the shape descriptor and optional HOG illustration in one pass."""
    edge = settings["edge_histogram"]
    hist, magnitude = _edge_details(gray, tuple(edge["grid"]), edge["orientation_bins"])
    vector, illustration = hog_features(gray, settings["hog"], visualize=visualize)
    return ShapeDetails(hist, magnitude, vector, illustration)


def shape_features(gray: FloatImage, settings: dict[str, Any]) -> FloatImage:
    """Concatenate Edge Histogram and HOG in that order."""
    return shape_details(gray, settings, visualize=False).vector()
