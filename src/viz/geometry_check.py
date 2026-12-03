"""Draw a geometry validation overlay using the same points as the ratios."""

import cv2
import numpy as np

from src.features.geometry import FaceGeometry
from src.preprocess import ByteImage, FloatImage


def _pixels(points: FloatImage) -> np.ndarray:
    """Round measured pixel coordinates for OpenCV drawing."""
    return np.rint(points).astype(np.int32)


def draw_geometry(rgb: ByteImage, points: FloatImage, geometry: FaceGeometry) -> ByteImage:
    """Draw the landmark cloud, contours, measurement lines and endpoint IDs in BGR."""
    height, width = rgb.shape[:2]
    overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for x, y in _pixels(points[np.isfinite(points).all(axis=1)]):
        if 0 <= x < width and 0 <= y < height:
            cv2.circle(overlay, (x, y), 1, (190, 190, 190), -1, cv2.LINE_AA)

    for contour in geometry.contours.values():
        cv2.polylines(overlay, [_pixels(contour)], True, (80, 255, 110), 1, cv2.LINE_AA)

    colors = [(255, 210, 30), (255, 95, 255), (40, 240, 255), (60, 140, 255), (220, 255, 70)]
    for segment, color in zip(geometry.segments.values(), colors):
        start, end = _pixels(segment)
        cv2.line(overlay, start, end, color, 1, cv2.LINE_AA)
        for endpoint in (start, end):
            cv2.circle(overlay, endpoint, 3, color, -1, cv2.LINE_AA)

    # Highlight the actual forehead/chin landmark IDs independently of text in the legend.
    for index in geometry.height_landmark_ids:
        x, y = np.rint(geometry.landmarks[index]).astype(int)
        cv2.putText(overlay, str(index), (int(x + 4), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.37, colors[1], 1, cv2.LINE_AA)

    legend = np.full((len(colors) * 17 + 9, width, 3), 20, dtype=np.uint8)
    for row, ((name, _), color) in enumerate(zip(geometry.segments.items(), colors), start=1):
        label = f"{name} = {geometry.measurements[name]:.2f} px"
        cv2.putText(legend, label, (8, 17 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    return np.vstack((overlay, legend))
