"""Validate the portrait dataset and optionally preview facial landmarks."""

from __future__ import annotations

import argparse
import logging
import random
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.config import load_config, project_path
from src.preprocess import create_face_landmarker, decode_image

if TYPE_CHECKING:
    from numpy import uint8
    from numpy.typing import NDArray

LOGGER = logging.getLogger(__name__)


@dataclass
class DatasetReport:
    """Results of checking the expected filenames and their image contents."""

    present_count: int = 0
    total_bytes: int = 0
    missing: list[str] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)
    unreadable: dict[str, str] = field(default_factory=dict)
    wrong_size: dict[str, tuple[int, int]] = field(default_factory=dict)
    valid_images: list[Path] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        """Count invalid entries across the mutually exclusive error categories."""
        return len(self.missing) + len(self.unexpected) + len(self.unreadable) + len(self.wrong_size)


def check_dataset(
    images_dir: Path, expected_names: list[str], expected_size: tuple[int, int]
) -> DatasetReport:
    """Inspect all expected images and report file sizes in bytes before decoding."""
    files = {path.name: path for path in images_dir.iterdir() if path.is_file()}
    report = DatasetReport(
        present_count=len(files),
        unexpected=sorted(files.keys() - set(expected_names)),
    )
    for name in expected_names:
        path = files.get(name)
        if path is None:
            report.missing.append(name)
            continue
        try:
            report.total_bytes += path.stat().st_size
            height, width = decode_image(path).shape[:2]
        except (OSError, ValueError) as exc:
            report.unreadable[name] = str(exc)
            continue
        if (width, height) == expected_size:
            report.valid_images.append(path)
        else:
            report.wrong_size[name] = (width, height)
    return report


def log_dataset_report(report: DatasetReport, expected_count: int) -> None:
    """Print counts and identify each filename that needs attention."""
    for name in report.missing:
        LOGGER.warning("Thiếu ảnh: %s", name)
    for name in report.unexpected:
        LOGGER.warning("Tên tệp ngoài danh sách: %s", name)
    for name, error in report.unreadable.items():
        LOGGER.warning("Không đọc được %s: %s", name, error)
    for name, (width, height) in report.wrong_size.items():
        LOGGER.warning("Sai kích thước %s: %d × %d", name, width, height)

    LOGGER.info(
        "Tệp trong thư mục: %d | Ảnh hợp lệ: %d/%d",
        report.present_count, len(report.valid_images), expected_count,
    )
    LOGGER.info(
        "Tổng lỗi: %d | Thiếu: %d | Tên ngoài danh sách: %d | Không đọc được: %d | Sai kích thước: %d",
        report.error_count, len(report.missing), len(report.unexpected),
        len(report.unreadable), len(report.wrong_size),
    )
    LOGGER.info(
        "Tổng dung lượng các tệp có tên hợp lệ: %d byte (%.2f MiB)",
        report.total_bytes, report.total_bytes / (1024 ** 2),
    )


def write_landmark_preview(
    image: NDArray[uint8], points: list[Any], destination: Path
) -> None:
    """Draw normalized landmark positions on a copy and write a PNG."""
    import cv2

    overlay = image.copy()
    height, width = overlay.shape[:2]
    for point in points:
        x = int(point.x * width)
        y = int(point.y * height)
        if 0 <= x < width and 0 <= y < height:
            cv2.circle(overlay, (x, y), 1, (0, 255, 0), -1, cv2.LINE_AA)

    ok, encoded = cv2.imencode(".png", overlay)
    if not ok:
        raise OSError(f"Không mã hóa được ảnh PNG: {destination}")
    destination.write_bytes(encoded.tobytes())


def check_landmarks(valid_images: list[Path], config: dict[str, Any]) -> bool:
    """Detect landmarks on a reproducible sample and export successful previews."""
    paths = config["paths"]
    options = config["landmarks"]
    model_path = project_path(paths["model_file"])
    if not model_path.is_file():
        raise FileNotFoundError(f"Chưa có model {model_path}. Xem cách tải thủ công trong README.md.")

    import cv2
    import mediapipe as mp

    sample_size = options["check_sample_size"]
    preview_count = options["check_preview_count"]
    if not 0 < preview_count <= sample_size <= len(valid_images):
        raise ValueError(
            f"Cần 0 < số PNG ({preview_count}) ≤ số ảnh lấy mẫu ({sample_size}) "
            f"≤ số ảnh hợp lệ ({len(valid_images)})."
        )
    sample = random.Random(config["seed"]).sample(valid_images, sample_size)
    output_dir = project_path(paths["diagrams_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("MediaPipe %s | API: mp.tasks.vision.FaceLandmarker (IMAGE)", version("mediapipe"))
    LOGGER.info("Mẫu seed %s: %s", config["seed"], ", ".join(path.name for path in sample))

    detected = 0
    saved = 0
    with create_face_landmarker(model_path, options) as detector:
        for path in sample:
            image = decode_image(path)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not result.face_landmarks:
                LOGGER.warning("Không phát hiện landmark: %s", path.name)
                continue
            detected += 1
            if saved < preview_count:
                destination = output_dir / f"landmark_check_{path.stem}.png"
                write_landmark_preview(image, result.face_landmarks[0], destination)
                LOGGER.info("Đã xuất %s", destination)
                saved += 1

    LOGGER.info(
        "Phát hiện landmark: %d/%d | Đã xuất PNG: %d/%d",
        detected, sample_size, saved, preview_count,
    )
    return saved == preview_count


def main() -> int:
    """Run dataset checks and return a nonzero exit code on failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--landmarks", action="store_true", help="Chạy thêm phép thử MediaPipe.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        config = load_config()
        dataset = config["dataset"]
        first_id = dataset["first_image_id"]
        expected_names = [
            dataset["filename_template"].format(id=image_id)
            for image_id in range(first_id, first_id + dataset["image_count"])
        ]
        report = check_dataset(
            project_path(config["paths"]["images_dir"]),
            expected_names,
            (dataset["width"], dataset["height"]),
        )
        log_dataset_report(report, len(expected_names))
        landmarks_ok = not args.landmarks or check_landmarks(report.valid_images, config)
    except ImportError as exc:
        LOGGER.error("%s. Hãy cài các gói từ requirements.txt vào .venv.", exc)
        return 1
    except (OSError, ValueError, RuntimeError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return int(bool(report.error_count) or not landmarks_ok)


if __name__ == "__main__":
    raise SystemExit(main())
