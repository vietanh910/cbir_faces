"""Extract portrait descriptors and build the raw MySQL index."""

import argparse
import logging
from dataclasses import dataclass
from typing import Any

import cv2
import mysql.connector
import numpy as np
from tqdm import tqdm

from src.config import PROJECT_ROOT, load_config, project_path
from src.database import FeatureDB, ImageRow, Vector
from src.extract_all import extract_all
from src.features.geometry import FaceGeometry
from src.preprocess import open_landmark_detector, preprocess

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class IndexedImage:
    """One image and its feature data, buffered until the geometry mean is known."""

    image: ImageRow
    vectors: dict[str, Vector]
    geometry: FaceGeometry | None


def extract_dataset(config: dict[str, Any]) -> list[IndexedImage]:
    """Extract all readable input images in deterministic numeric filename order."""
    dataset, paths = config["dataset"], config["paths"]
    images_dir = project_path(paths["images_dir"])
    size = (dataset["width"], dataset["height"])
    first, count = dataset["first_image_id"], dataset["image_count"]
    results = []
    with open_landmark_detector(project_path(paths["model_file"]), config["landmarks"]) as detector:
        for image_id in tqdm(range(first, first + count), desc="Trích đặc trưng"):
            path = images_dir / dataset["filename_template"].format(id=image_id)
            try:
                image = preprocess(path, size, detector)
            except (OSError, ValueError, cv2.error) as exc:
                LOGGER.warning("Bỏ qua ảnh %s: %s", path.name, exc)
                continue
            features = extract_all(image, config)
            vectors = {
                group: features[group]
                for group in ("color", "texture", "shape", "geometry")
                if isinstance(features[group], np.ndarray)
            }
            geometry = features["geometry_details"]
            if not isinstance(geometry, FaceGeometry):
                LOGGER.warning("%s: sẽ điền geometry bằng trung bình tập ảnh.", path.name)
            height, width = image.original_rgb.shape[:2]
            stored_path = path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path
            results.append(IndexedImage(
                (path.name, stored_path.as_posix(), width, height, isinstance(geometry, FaceGeometry)),
                vectors, geometry,
            ))
    return results


def write_index(
    db: FeatureDB, records: list[IndexedImage], batch_size: int, *, rebuild: bool
) -> int:
    """Write batches and fill missing geometry from successful measurements only."""
    measured = [record.geometry.ratios for record in records if record.geometry is not None]
    if not measured:
        raise ValueError("Không có geometry hợp lệ để tính trung bình cho bộ dữ liệu.")
    if batch_size < 1:
        raise ValueError("database.batch_size phải lớn hơn 0.")
    mean = np.mean(measured, axis=0, dtype=np.float64).astype(np.float32)
    removed = 0
    with tqdm(total=len(records), desc="Ghi MySQL") as progress:
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            with db.transaction():
                ids = db.upsert_images([record.image for record in batch])
                features, geometry_rows = [], []
                for record in batch:
                    image_id = ids[record.image[0]]
                    ratios = record.geometry.ratios if record.geometry is not None else mean
                    landmarks = record.geometry.landmarks if record.geometry is not None else None
                    vectors = {**record.vectors, "geometry": ratios}
                    features.extend((image_id, group, vector) for group, vector in vectors.items())
                    geometry_rows.append((image_id, ratios, landmarks))
                db.upsert_feature_batch(features)
                db.upsert_geometry(geometry_rows)
                if rebuild and start + len(batch) == len(records):
                    removed = db.remove_stale_images([record.image[0] for record in records])
            progress.update(len(batch))
    return removed


def main() -> int:
    """Connect, initialize the schema, extract the dataset and persist raw features."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild", action="store_true",
        help="Dựng lại toàn bộ và xóa các mục cũ không thuộc lượt dựng thành công.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_config()
    try:
        with FeatureDB() as db, db.index_build_lock():
            records = extract_dataset(config)
            if not records:
                raise ValueError("Không có ảnh hợp lệ để dựng chỉ mục.")
            db.run_sql_file(project_path(config["paths"]["schema_file"]))
            removed = write_index(db, records, config["database"]["batch_size"], rebuild=args.rebuild)
            stats = db.stats()
    except (mysql.connector.Error, OSError, ValueError, RuntimeError, ImportError) as exc:
        LOGGER.error("%s", exc)
        return 1

    total = config["dataset"]["image_count"]
    LOGGER.info("Đã ghi %d/%d ảnh | Bỏ qua: %d | Mục cũ đã xóa: %d",
                len(records), total, total - len(records), removed)
    LOGGER.info("MySQL: %d ảnh, %d vector, %d byte dữ liệu và chỉ mục InnoDB (ước tính)",
                stats["images"], sum(row["vectors"] for row in stats["groups"]), stats["allocated_bytes"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
