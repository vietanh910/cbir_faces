"""RGB and HSV per-channel probability histograms."""

import numpy as np

from src.preprocess import ByteImage, FloatImage


def channel_histograms(
    image: ByteImage | FloatImage, bins: int, upper: float
) -> FloatImage:
    """Return three normalized channel histograms with the upper endpoint included."""
    result = [np.histogram(channel, bins=bins, range=(0, upper))[0]
              for channel in np.moveaxis(image, -1, 0)]
    return np.asarray(result, dtype=np.float32) / np.float32(image.shape[0] * image.shape[1])


def color_features(rgb: ByteImage, hsv: FloatImage, rgb_bins: int, hsv_bins: int) -> FloatImage:
    """Concatenate histograms in R, G, B, H, S, V order."""
    return np.concatenate((
        channel_histograms(rgb, rgb_bins, 255).ravel(),
        channel_histograms(hsv, hsv_bins, 1).ravel(),
    ))
