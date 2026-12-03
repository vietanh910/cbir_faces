"""Fit and persist per-group Min-Max normalization for the indexed corpus."""

import os
import sys
from dataclasses import dataclass
from functools import cached_property

import mysql.connector
import numpy as np
from numpy.typing import NDArray

from src.config import load_config, project_path
from src.database import GROUP_DIMENSIONS, FeatureDB, ImageRef, Vector


@dataclass(frozen=True)
class MinMaxStats:
    """Minimum and maximum across corpus images for each vector dimension."""

    minimum: Vector
    maximum: Vector

    @classmethod
    def fit(cls, matrix: Vector) -> "MinMaxStats":
        """Fit strictly on a nonempty finite corpus matrix."""
        if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
            raise ValueError("Cần ma trận CSDL hai chiều, hữu hạn và có dữ liệu.")
        return cls(matrix.min(axis=0), matrix.max(axis=0))

    def transform(self, values: Vector) -> tuple[Vector, int]:
        """Scale and clip to [0,1], returning zeros for constant dimensions."""
        values = np.asarray(values, dtype=np.float64)
        if values.ndim not in (1, 2) or values.shape[-1] != self.minimum.size:
            raise ValueError("Số chiều vector không khớp tham số Min-Max.")
        if not np.isfinite(values).all():
            raise ValueError("Vector Min-Max chứa giá trị không hữu hạn.")
        span = self.maximum.astype(np.float64) - self.minimum
        scaled = np.divide(values - self.minimum, span, out=np.zeros_like(values), where=span > 0)
        clipped = np.count_nonzero((scaled < 0) | (scaled > 1))
        return np.clip(scaled, 0, 1).astype(np.float32), int(clipped)


@dataclass(frozen=True)
class NormalizedIndex:
    """Aligned corpus metadata, normalized vectors and fitted Min-Max parameters."""

    image_ids: NDArray[np.int64]
    images: tuple[ImageRef, ...]
    matrices: dict[str, Vector]
    stats: dict[str, MinMaxStats]
    raw_geometry: Vector

    @cached_property
    def rows_by_path(self) -> dict[str, int]:
        """Index canonical stored paths once per in-memory corpus."""
        return {os.path.normcase(os.path.abspath(project_path(image.path))): row
                for row, image in enumerate(self.images)}

    @property
    def geometry_mean(self) -> Vector:
        """Return the corpus mean in raw geometry space for missing query landmarks."""
        return self.raw_geometry.mean(axis=0, dtype=np.float64).astype(np.float32)


def _image_ids(images: tuple[ImageRef, ...]) -> NDArray[np.int64]:
    if not images:
        raise ValueError("CSDL chưa có ảnh. Hãy chạy scripts.build_index.")
    return np.fromiter((image.image_id for image in images), dtype=np.int64, count=len(images))


def _aligned_matrix(
    db: FeatureDB, group: str, ids: NDArray[np.int64], *, normalized: bool = False,
) -> Vector:
    group_ids, matrix = db.get_matrix(group, normalized=normalized)
    if not np.array_equal(group_ids, ids):
        raise ValueError(f"{group}: ma trận không đủ ảnh hoặc ID không khớp với chỉ mục.")
    return matrix


def fit_index(db: FeatureDB, batch_size: int) -> NormalizedIndex:
    """Fit all groups on raw vectors and atomically replace both normalized tables."""
    if batch_size < 1:
        raise ValueError("database.batch_size phải lớn hơn 0.")
    with db.index_build_lock(), db.transaction():
        images = db.get_image_refs()
        ids = _image_ids(images)
        raw = {group: _aligned_matrix(db, group, ids) for group in GROUP_DIMENSIONS}
        stats = {group: MinMaxStats.fit(matrix) for group, matrix in raw.items()}
        matrices = {group: stats[group].transform(matrix)[0] for group, matrix in raw.items()}

        db.invalidate_normalization()
        db.insert_norm_stats([
            (group, j, float(lo), float(hi))
            for group, limits in stats.items()
            for j, (lo, hi) in enumerate(zip(limits.minimum, limits.maximum))
        ])
        for start in range(0, len(ids), batch_size):
            stop = start + batch_size
            db.insert_normalized(
                (int(image_id), group, vector)
                for group, matrix in matrices.items()
                for image_id, vector in zip(ids[start:stop], matrix[start:stop])
            )
    return NormalizedIndex(ids, images, matrices, stats, raw["geometry"])


def load_index(db: FeatureDB, batch_size: int) -> NormalizedIndex:
    """Load a consistent snapshot into RAM, fitting if a raw rebuild cleared it."""
    with db.transaction():
        rows = db.get_norm_stats()
        if rows:
            images = db.get_image_refs()
            ids = _image_ids(images)
            stats = {}
            matrices = {}
            for group, dimension in GROUP_DIMENSIONS.items():
                parameters = [(index, lo, hi) for name, index, lo, hi in rows if name == group]
                if [index for index, _, _ in parameters] != list(range(dimension)):
                    raise ValueError(f"{group}: norm_stats không đủ chiều. Hãy chạy src.normalizer.")
                values = np.array([(lo, hi) for _, lo, hi in parameters], dtype=np.float32)
                low, high = values.T
                if not np.isfinite(values).all() or np.any(low > high):
                    raise ValueError(f"{group}: norm_stats không hợp lệ.")
                stats[group] = MinMaxStats(low, high)
                matrices[group] = _aligned_matrix(db, group, ids, normalized=True)
                matrix = matrices[group]
                if not np.isfinite(matrix).all() or np.any((matrix < 0) | (matrix > 1)):
                    raise ValueError(f"{group}: ma trận chuẩn hóa không hợp lệ.")
            return NormalizedIndex(ids, images, matrices, stats, _aligned_matrix(db, "geometry", ids))
    return fit_index(db, batch_size)


def main() -> int:
    """Fit and persist normalization for the existing raw index."""
    config = load_config()
    try:
        with FeatureDB() as db:
            index = fit_index(db, config["database"]["batch_size"])
    except (mysql.connector.Error, OSError, RuntimeError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"Min-Max: {index.image_ids.size} ảnh, {len(index.matrices)} nhóm.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
