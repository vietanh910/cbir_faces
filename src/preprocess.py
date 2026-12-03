"""Image decoding, resizing, color conversion and MediaPipe landmarks."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

FloatImage = NDArray[np.float32]
ByteImage = NDArray[np.uint8]
LandmarkDetector = Callable[[ByteImage], FloatImage | None]


def decode_image(path: Path) -> ByteImage:
    """Decode BGR from bytes, including paths with non-ASCII characters on Windows."""
    return decode_image_bytes(path.read_bytes(), source=str(path))


def decode_image_bytes(data: bytes, *, source: str = "ảnh tải lên") -> ByteImage:
    """Decode uploaded bytes as BGR, applying the stored EXIF orientation."""
    if not data:
        raise ValueError("Tệp ảnh rỗng")
    try:
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ValueError(f"OpenCV không giải mã được: {exc}") from exc
    if image is None:
        raise ValueError(f"Không giải mã được ảnh: {source}")
    return image


def rgb_to_gray(rgb: ByteImage) -> FloatImage:
    """Convert RGB to float32 grayscale in [0, 255] using BT.601."""
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def rgb_to_hsv(rgb: ByteImage) -> FloatImage:
    """Return OpenCV HSV channels normalized to [0, 1]."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    return hsv / np.array([179, 255, 255], dtype=np.float32)


@dataclass(frozen=True)
class PreprocessedImage:
    """Original RGB and resized RGB, HSV, grayscale and pixel landmarks."""

    original_rgb: ByteImage
    rgb: ByteImage
    hsv: FloatImage
    gray: FloatImage
    landmarks: FloatImage | None


def preprocess(
    path: Path, size: tuple[int, int], detector: LandmarkDetector | None = None
) -> PreprocessedImage:
    """Read an image, resize to (width, height), and detect landmarks if supplied."""
    return prepare_image(decode_image(path), size, detector)


def prepare_image(
    bgr: ByteImage, size: tuple[int, int], detector: LandmarkDetector | None = None,
) -> PreprocessedImage:
    """Resize decoded pixels and assemble the color spaces and optional landmarks."""
    original = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if original.shape[:2][::-1] == size:
        rgb = original
    else:
        width, height = size
        smaller = width <= original.shape[1] and height <= original.shape[0]
        rgb = cv2.resize(original, size, interpolation=cv2.INTER_AREA if smaller else cv2.INTER_LINEAR)
    landmarks = detector(rgb) if detector is not None else None
    return PreprocessedImage(original, rgb, rgb_to_hsv(rgb), rgb_to_gray(rgb), landmarks)


def create_face_landmarker(model_path: Path, settings: dict[str, Any]) -> Any:
    """Construct the pinned MediaPipe Tasks Face Landmarker in IMAGE mode."""
    import mediapipe as mp

    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model_path.read_bytes()),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=settings["num_faces"],
        min_face_detection_confidence=settings["min_face_detection_confidence"],
        min_face_presence_confidence=settings["min_face_presence_confidence"],
    )
    return vision.FaceLandmarker.create_from_options(options)


@contextmanager
def open_landmark_detector(
    model_path: Path, settings: dict[str, Any]
) -> Iterator[LandmarkDetector]:
    """Open one detector and expose its first face in resized image pixel coordinates."""
    import mediapipe as mp

    with create_face_landmarker(model_path, settings) as detector:
        def detect(rgb: ByteImage) -> FloatImage | None:
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            faces = detector.detect(image).face_landmarks
            if not faces:
                return None
            height, width = rgb.shape[:2]
            return np.array([(p.x * width, p.y * height) for p in faces[0]], dtype=np.float32)

        yield detect
