"""Non-rotation-invariant uniform LBP and real Gabor responses."""

from dataclasses import dataclass
from functools import lru_cache
from math import ceil, cos, log, pi, radians, sin, sqrt
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from src.preprocess import ByteImage, FloatImage


def uniform_lbp(gray: ByteImage, points: int, radius: float) -> NDArray[np.int32]:
    """Code circular LBP with bilinear sampling, zero padding and nri_uniform labels."""
    rows, columns = gray.shape
    pad = int(np.ceil(radius))
    padded = np.pad(gray, pad)
    angles = np.arange(points) * (2 * np.pi / points)
    row_offsets = np.round(-radius * np.sin(angles), 5)
    column_offsets = np.round(radius * np.cos(angles), 5)
    bits = np.empty((points, rows, columns), dtype=bool)

    for index, (dy, dx) in enumerate(zip(row_offsets, column_offsets)):
        y = np.arange(rows, dtype=np.float64) + dy
        x = np.arange(columns, dtype=np.float64) + dx
        y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
        y1, x1 = np.ceil(y).astype(int), np.ceil(x).astype(int)
        fy, fx = (y - y0)[:, None], x - x0
        top = (1 - fx) * padded[np.ix_(y0 + pad, x0 + pad)] + fx * padded[np.ix_(y0 + pad, x1 + pad)]
        bottom = (1 - fx) * padded[np.ix_(y1 + pad, x0 + pad)] + fx * padded[np.ix_(y1 + pad, x1 + pad)]
        bits[index] = ((1 - fy) * top + fy * bottom) >= gray

    transitions = np.count_nonzero(bits != np.roll(bits, 1, axis=0), axis=0)
    ones = np.count_nonzero(bits, axis=0)
    start = np.argmax(bits & ~np.roll(bits, 1, axis=0), axis=0)
    # One contiguous run is uniquely identified by its length and starting angle.
    code = 1 + (ones - 1) * points + (-start % points)
    last_uniform_code = points * (points - 1) + 1
    code[ones == 0] = 0
    code[ones == points] = last_uniform_code
    code[transitions > 2] = last_uniform_code + 1
    return code.astype(np.int32)


def lbp_histograms(
    codes: NDArray[np.int32], grid: tuple[int, int], bins: int
) -> FloatImage:
    """Return L1-normalized LBP histograms in row-major cell order."""
    cells = [cell for row in np.array_split(codes, grid[0], axis=0)
             for cell in np.array_split(row, grid[1], axis=1)]
    counts = [np.bincount(cell.ravel(), minlength=bins).astype(np.float32) for cell in cells]
    return np.stack([count / max(cell.size, 1) for count, cell in zip(counts, cells)]).astype(np.float32)


@lru_cache
def _real_gabor_kernel(frequency: float, degrees: float) -> FloatImage:
    """Build the real, Gaussian-normalized Gabor kernel with OpenCV."""
    angle = radians(degrees)
    # One-octave bandwidth and three-sigma support match the skimage reference.
    sigma = sqrt(log(2) / 2) * 3 / (pi * frequency)
    radius = ceil(max(3 * sigma * abs(cos(angle)), 3 * sigma * abs(sin(angle)), 1))
    size = 2 * radius + 1
    kernel = cv2.getGaborKernel((size, size), sigma, angle, 1 / frequency, 1, 0, cv2.CV_64F)
    return (kernel / (2 * pi * sigma**2)).astype(np.float32)


def gabor_responses(
    gray: FloatImage, orientations: list[float], frequencies: list[float]
) -> FloatImage:
    """Filter grayscale divided by 255 with the real Gabor kernel and reflected borders."""
    scaled = gray / np.float32(255)
    return np.stack([
        cv2.filter2D(scaled, cv2.CV_32F, _real_gabor_kernel(frequency, angle),
                     borderType=cv2.BORDER_REFLECT)
        for angle in orientations for frequency in frequencies
    ])


def gabor_statistics(responses: FloatImage) -> FloatImage:
    """Return mean, population standard deviation and mean square for each filter."""
    return np.column_stack((
        responses.mean(axis=(1, 2)),
        responses.std(axis=(1, 2)),
        np.square(responses).mean(axis=(1, 2)),
    ))


@dataclass(frozen=True)
class TextureDetails:
    """LBP and Gabor intermediates used by the actual texture descriptor."""

    lbp_codes: NDArray[np.int32]
    lbp_histograms: FloatImage
    grid: tuple[int, int]
    gabor_responses: FloatImage
    gabor_statistics: FloatImage
    gabor_filters: tuple[tuple[float, float], ...]

    def vector(self) -> FloatImage:
        """Concatenate the histograms and filter statistics in descriptor order."""
        return np.concatenate((self.lbp_histograms.ravel(), self.gabor_statistics.ravel()))


def texture_details(gray: FloatImage, settings: dict[str, Any]) -> TextureDetails:
    """Return the LBP map, histograms and Gabor responses from one pass."""
    lbp, gabor = settings["lbp"], settings["gabor"]
    points = lbp["points"]
    if lbp["bins"] != points * (points - 1) + 3:
        raise ValueError("Số bin LBP không khớp với số điểm nri_uniform.")
    codes = uniform_lbp(np.rint(gray).astype(np.uint8), points, lbp["radius"])
    grid = tuple(lbp["grid"])
    hist = lbp_histograms(codes, grid, lbp["bins"])
    angles, frequencies = gabor["orientations_degrees"], gabor["frequencies"]
    responses = gabor_responses(gray, angles, frequencies)
    filters = tuple((angle, frequency) for angle in angles for frequency in frequencies)
    return TextureDetails(codes, hist, grid, responses, gabor_statistics(responses), filters)


def texture_features(gray: FloatImage, settings: dict[str, Any]) -> FloatImage:
    """Concatenate cell LBP histograms and Gabor statistics."""
    return texture_details(gray, settings).vector()
