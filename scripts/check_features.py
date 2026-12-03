"""Dry-run stage-one feature extraction on the configured dataset without a database."""

import logging
import random
from contextlib import ExitStack

import cv2
import numpy as np
from tqdm import tqdm

from src.config import load_config, project_path
from src.extract_all import extract_all
from src.features.geometry import RATIO_NAMES, FaceGeometry
from src.preprocess import open_landmark_detector, preprocess
from src.viz.geometry_check import draw_geometry

EXPECTED_DIMENSIONS = {"color": 96, "texture": 260, "shape": 1424, "geometry": 5}
LOGGER = logging.getLogger(__name__)


def main() -> int:
    """Extract each portrait, report measured dimensions and audit geometry."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_config()
    dataset, paths = config["dataset"], config["paths"]
    first_id = dataset["first_image_id"]
    ordered_names = [
        dataset["filename_template"].format(id=image_id)
        for image_id in range(first_id, first_id + dataset["image_count"])
    ]
    names = ordered_names.copy()
    random.Random(config["seed"]).shuffle(names)
    images = project_path(paths["images_dir"])
    output = project_path(paths["geometry_check_dir"])
    output.mkdir(parents=True, exist_ok=True)
    preview_target = config["landmarks"]["geometry_preview_count"]
    size = (dataset["width"], dataset["height"])
    dimensions: dict[str, set[int]] = {group: set() for group in EXPECTED_DIMENSIONS}
    ratios = []
    missing = set()
    unreadable = []
    previews = 0

    with ExitStack() as stack:
        try:
            detector = stack.enter_context(
                open_landmark_detector(project_path(paths["model_file"]), config["landmarks"])
            )
        except (OSError, ImportError, RuntimeError, ValueError) as exc:
            LOGGER.error("Không khởi tạo được MediaPipe: %s", exc)
            detector = None
        for name in tqdm(names, desc="Trích đặc trưng"):
            try:
                image = preprocess(images / name, size, detector)
            except (OSError, ValueError, cv2.error) as exc:
                LOGGER.error("%s: %s", name, exc)
                unreadable.append(name)
                continue
            result = extract_all(image, config, landmark_evaluated=detector is not None)
            for group in dimensions:
                vector = result[group]
                if isinstance(vector, np.ndarray):
                    dimensions[group].add(vector.size)
            geometry = result["geometry_details"]
            if isinstance(geometry, FaceGeometry) and image.landmarks is not None:
                ratios.append(geometry.ratios)
                if previews < preview_target:
                    ok, png = cv2.imencode(".png", draw_geometry(image.rgb, image.landmarks, geometry))
                    if not ok:
                        raise OSError(f"Không mã hóa được ảnh kiểm tra {name}")
                    (output / f"{(images / name).stem}.png").write_bytes(png.tobytes())
                    previews += 1
            elif detector is not None:
                missing.add(name)

    checked = len(names) - len(unreadable)
    print(f"Ảnh đã trích đặc trưng: {checked}/{len(names)}")
    for group, expected in EXPECTED_DIMENSIONS.items():
        actual = sorted(dimensions[group])
        status = "khớp" if actual == [expected] else "lệch" if actual else "chưa đo được"
        actual_text = ", ".join(map(str, actual)) if actual else "N/A"
        print(f"{group}: {actual_text} / {expected} ({status})")
    if detector is None:
        print(f"landmark_ok: N/A ({checked} ảnh chưa được đánh giá)")
        print("Danh sách landmark_ok=0: N/A")
    else:
        rate = f"{len(ratios) / checked:.2%}" if checked else "N/A"
        print(f"landmark_ok=1: {len(ratios)}/{checked} ({rate})")
        print("landmark_ok=0: " + (", ".join(name for name in ordered_names if name in missing) or "không có"))
    print("Tỷ lệ          Min        Max       Mean        Std")
    matrix = np.asarray(ratios, dtype=np.float64)
    for index, name in enumerate(RATIO_NAMES):
        if ratios:
            column = matrix[:, index]
            print(f"{name:5} {column.min():10.6f} {column.max():10.6f} {column.mean():10.6f} {column.std():10.6f}")
        else:
            print(f"{name:5}        N/A        N/A        N/A        N/A")
    print(f"PNG đã xuất: {previews}/{preview_target} ({output})")
    all_dimensions_match = all(dimensions[group] == {size} for group, size in EXPECTED_DIMENSIONS.items())
    return int(not (all_dimensions_match and not unreadable and previews == preview_target))


if __name__ == "__main__":
    raise SystemExit(main())
