"""MySQL storage for raw portrait descriptors and their geometry."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

import mysql.connector
import numpy as np
from numpy.typing import NDArray

from src.config import load_config, project_path, read_connection_settings

GROUP_DIMENSIONS = {"color": 96, "texture": 260, "shape": 1424, "geometry": 5}
FLOAT32_STORAGE = np.dtype("<f4")
Vector = NDArray[np.float32]
ImageRow = tuple[str, str, int, int, bool]
GeometryRow = tuple[int, Vector, dict[int, list[float]] | None]


@dataclass(frozen=True)
class ImageRef:
    """Image identity and path aligned with the feature matrices."""

    image_id: int
    filename: str
    path: str
    landmark_ok: bool

_UPSERT_IMAGE = """
    INSERT INTO images (filename, path, width, height, landmark_ok)
    VALUES (%s, %s, %s, %s, %s) AS incoming
    ON DUPLICATE KEY UPDATE path = incoming.path, width = incoming.width,
        height = incoming.height, landmark_ok = incoming.landmark_ok
"""
_UPSERT_FEATURE = """
    INSERT INTO features (image_id, group_name, dim, vector)
    VALUES (%s, %s, %s, %s) AS incoming
    ON DUPLICATE KEY UPDATE dim = incoming.dim, vector = incoming.vector
"""
_UPSERT_GEOMETRY = """
    INSERT INTO geometry_ratios (image_id, r1, r2, r3, r4, r5, landmarks_json)
    VALUES (%s, %s, %s, %s, %s, %s, %s) AS incoming
    ON DUPLICATE KEY UPDATE r1 = incoming.r1, r2 = incoming.r2, r3 = incoming.r3,
        r4 = incoming.r4, r5 = incoming.r5, landmarks_json = incoming.landmarks_json
"""


def _validated_vector(group: str, vector: Vector) -> Vector:
    """Convert to finite little-endian float32 and enforce the schema's dimensions."""
    values = np.asarray(vector, dtype=FLOAT32_STORAGE)
    dim = GROUP_DIMENSIONS[group]
    if values.shape != (dim,) or not np.isfinite(values).all():
        raise ValueError(f"{group}: cần vector 1D có {dim} giá trị float32 hữu hạn.")
    return values


def _read_vector(group: str, dim: int, blob: bytes) -> Vector:
    """Decode a stored vector and check the recorded and expected dimensions."""
    if dim != GROUP_DIMENSIONS[group] or len(blob) != dim * FLOAT32_STORAGE.itemsize:
        raise ValueError(f"{group}: số chiều hoặc số byte trong MySQL không hợp lệ ({dim}, {len(blob)}).")
    return np.frombuffer(blob, dtype=FLOAT32_STORAGE)


class FeatureDB:
    """Manage one connection to cbir_faces with explicit batch transactions."""

    def __init__(self, env_file: Path | None = None) -> None:
        if env_file is None:
            env_file = project_path(load_config()["paths"]["env_file"])
        self._env_file = env_file
        self._connection: Any = None
        self._transaction_scope: ExitStack | None = None
        self._normalization_invalidated = False

    def __enter__(self) -> FeatureDB:
        self._connection = mysql.connector.connect(
            **read_connection_settings(self._env_file),
            charset="utf8mb4", collation="utf8mb4_unicode_ci", autocommit=True,
        )
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._connection.close()
        self._connection = None

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Commit the batch together, rolling back partial writes on an error."""
        self._connection.start_transaction()
        with ExitStack() as scope:
            self._transaction_scope = scope
            self._normalization_invalidated = False
            try:
                yield
                self._connection.commit()
            except BaseException:
                self._connection.rollback()
                raise
            finally:
                self._transaction_scope = None

    @contextmanager
    def index_build_lock(self) -> Iterator[None]:
        """Serialize builds and rebuilds of the dataset with a MySQL session lock."""
        lock = "cbir_faces.build_index"
        with self._connection.cursor() as cursor:
            cursor.execute("SELECT GET_LOCK(%s, 0)", (lock,))
            if cursor.fetchone()[0] != 1:
                raise RuntimeError("Đã có tiến trình khác đang dựng chỉ mục cbir_faces.")
        try:
            yield
        finally:
            with self._connection.cursor() as cursor:
                cursor.execute("SELECT RELEASE_LOCK(%s)", (lock,))
                cursor.fetchone()

    def run_sql_file(self, path: Path) -> list[tuple[list[str], list[tuple[Any, ...]]]]:
        """Execute a project SQL file and collect the tabular result sets in order."""
        result = []
        with self._connection.cursor() as cursor:
            cursor.execute(path.read_text(encoding="utf-8"), map_results=True)
            for _, rows in cursor.fetchsets():
                if cursor.with_rows:
                    result.append((list(cursor.column_names), rows))
        return result

    def insert_image(self, filename: str, path: str, width: int, height: int, landmark_ok: bool) -> int:
        """Store an image or update its metadata, preserving its existing ID."""
        return self.upsert_images([(filename, path, width, height, landmark_ok)])[filename]

    def upsert_images(self, rows: Sequence[ImageRow]) -> dict[str, int]:
        """Write a batch and return its filename-to-ID mapping."""
        if not rows:
            return {}
        with self._connection.cursor() as cursor:
            cursor.executemany(_UPSERT_IMAGE, rows)
            cursor.execute("""
                SELECT requested.filename, i.id
                FROM JSON_TABLE(%s, '$[*]' COLUMNS(filename VARCHAR(255) PATH '$')) AS requested
                JOIN images AS i ON i.filename = requested.filename COLLATE utf8mb4_unicode_ci
            """, (json.dumps([row[0] for row in rows]),))
            return dict(cursor.fetchall())

    def upsert_features(self, image_id: int, features: Mapping[str, Vector]) -> None:
        """Insert or replace raw vectors for one image."""
        self.upsert_feature_batch((image_id, group, vector) for group, vector in features.items())

    def upsert_feature_batch(self, rows: Iterable[tuple[int, str, Vector]]) -> None:
        """Write raw vectors and invalidate Min-Max in the same transaction."""
        records = []
        for image_id, group, vector in rows:
            values = _validated_vector(group, vector)
            records.append((image_id, group, values.size, values.tobytes()))
        if not records:
            return
        if self._transaction_scope is None:
            context = self.transaction()
        else:
            context = nullcontext()
        with context:
            if not self._normalization_invalidated:
                # Keep the lock through commit so a concurrent fit sees the new vectors.
                assert self._transaction_scope is not None
                self._transaction_scope.enter_context(self.index_build_lock())
                self.invalidate_normalization()
                self._normalization_invalidated = True
            with self._connection.cursor() as cursor:
                cursor.executemany(_UPSERT_FEATURE, records)

    def upsert_geometry(self, rows: Iterable[GeometryRow]) -> None:
        """Persist the exact raw ratios and coordinates of measured landmarks."""
        records = [
            (image_id, *map(float, _validated_vector("geometry", ratios)),
             None if landmarks is None else json.dumps(landmarks, allow_nan=False))
            for image_id, ratios, landmarks in rows
        ]
        if records:
            with self._connection.cursor() as cursor:
                cursor.executemany(_UPSERT_GEOMETRY, records)

    def invalidate_normalization(self) -> None:
        """Clear derived vectors and statistics when the raw corpus changes."""
        with self._connection.cursor() as cursor:
            cursor.execute("DELETE FROM features_norm")
            cursor.execute("DELETE FROM norm_stats")

    def remove_stale_images(self, filenames: Sequence[str]) -> int:
        """Remove corpus rows absent from a completed rebuild, using cascading foreign keys."""
        if not filenames:
            raise ValueError("Từ chối thay thế chỉ mục bằng tập ảnh rỗng.")
        with self._connection.cursor() as cursor:
            cursor.execute("""
                DELETE i FROM images AS i
                LEFT JOIN JSON_TABLE(%s, '$[*]' COLUMNS(filename VARCHAR(255) PATH '$')) AS keep
                    ON i.filename = keep.filename COLLATE utf8mb4_unicode_ci
                WHERE keep.filename IS NULL
            """, (json.dumps(list(filenames)),))
            return cursor.rowcount

    def get_matrix(self, group: str, *, normalized: bool = False) -> tuple[NDArray[np.int64], Vector]:
        """Read a feature group as aligned IDs and a float32 matrix sorted by ID."""
        dim = GROUP_DIMENSIONS[group]
        with self._connection.cursor() as cursor:
            if normalized:
                cursor.execute("""
                    SELECT n.image_id, f.dim, n.vector FROM features_norm AS n
                    JOIN features AS f ON f.image_id = n.image_id AND f.group_name = n.group_name
                    WHERE n.group_name = %s ORDER BY n.image_id
                """, (group,))
            else:
                cursor.execute("""
                    SELECT image_id, dim, vector FROM features
                    WHERE group_name = %s ORDER BY image_id
                """, (group,))
            rows = cursor.fetchall()
        ids = np.fromiter((row[0] for row in rows), dtype=np.int64, count=len(rows))
        matrix = np.stack([_read_vector(group, size, blob) for _, size, blob in rows]) if rows else (
            np.empty((0, dim), dtype=np.float32)
        )
        return ids, matrix

    def get_image_refs(self) -> tuple[ImageRef, ...]:
        """Read image references in the same order as the feature matrices."""
        with self._connection.cursor() as cursor:
            cursor.execute("SELECT id, filename, path, landmark_ok FROM images ORDER BY id")
            return tuple(ImageRef(image_id, filename, path, bool(ok))
                         for image_id, filename, path, ok in cursor.fetchall())

    def get_norm_stats(self) -> list[tuple[str, int, float, float]]:
        """Read the fitted per-dimension minimum and maximum values."""
        # Binary protocol preserves all bits of the stored float32 values.
        with self._connection.cursor(prepared=True) as cursor:
            cursor.execute("""
                SELECT group_name, dim_index, min_val, max_val
                FROM norm_stats ORDER BY group_name, dim_index
            """)
            return cursor.fetchall()

    def insert_norm_stats(self, rows: Sequence[tuple[str, int, float, float]]) -> None:
        """Save fitted parameters inside the caller's normalization transaction."""
        with self._connection.cursor() as cursor:
            cursor.executemany("""
                INSERT INTO norm_stats (group_name, dim_index, min_val, max_val)
                VALUES (%s, %s, %s, %s)
            """, rows)

    def insert_normalized(self, rows: Iterable[tuple[int, str, Vector]]) -> None:
        """Save a batch of normalized vectors after checking their dimensions and bounds."""
        records = []
        for image_id, group, vector in rows:
            values = _validated_vector(group, vector)
            if np.any((values < 0) | (values > 1)):
                raise ValueError(f"{group}: vector chuẩn hóa nằm ngoài [0,1].")
            records.append((image_id, group, values.tobytes()))
        with self._connection.cursor() as cursor:
            cursor.executemany("""
                INSERT INTO features_norm (image_id, group_name, vector) VALUES (%s, %s, %s)
            """, records)

    def log_query(
        self, query_path: str, top5: Sequence[Mapping[str, Any]], totals: Mapping[str, Any]
    ) -> int:
        """Record the ranked top five and the total distance aligned with each corpus ID."""
        with self._connection.cursor() as cursor:
            cursor.execute("""
                INSERT INTO query_log (query_path, top5_json, d_total_json) VALUES (%s, %s, %s)
            """, (query_path, json.dumps(top5, allow_nan=False), json.dumps(totals, allow_nan=False)))
            return int(cursor.lastrowid)

    def get_by_id(self, image_id: int) -> dict[str, Any] | None:
        """Read image metadata, raw feature vectors and optional stored geometry details."""
        with self._connection.cursor(dictionary=True, buffered=True) as cursor:
            cursor.execute("SELECT * FROM images WHERE id = %s", (image_id,))
            image = cursor.fetchone()
            if image is None:
                return None
            cursor.execute("SELECT group_name, dim, vector FROM features WHERE image_id = %s", (image_id,))
            image["features"] = {
                row["group_name"]: _read_vector(row["group_name"], row["dim"], row["vector"])
                for row in cursor.fetchall()
            }
            cursor.execute("""
                SELECT r1, r2, r3, r4, r5, landmarks_json FROM geometry_ratios WHERE image_id = %s
            """, (image_id,))
            image["geometry"] = cursor.fetchone()
        geometry = image["geometry"]
        if geometry is not None and geometry["landmarks_json"] is not None:
            geometry["landmarks_json"] = json.loads(geometry["landmarks_json"])
        return image

    def stats(self) -> dict[str, Any]:
        """Return exact corpus counts and InnoDB allocated data and index bytes."""
        with self._connection.cursor(dictionary=True) as cursor:
            cursor.execute("SELECT COUNT(*) AS images, COUNT(IF(landmark_ok=1, 1, NULL)) AS landmark_ok FROM images")
            counters = cursor.fetchone()
            cursor.execute("""
                SELECT group_name, COUNT(*) AS vectors, MIN(dim) AS min_dim, MAX(dim) AS max_dim,
                       SUM(OCTET_LENGTH(vector)) AS payload_bytes
                FROM features GROUP BY group_name ORDER BY group_name
            """)
            groups = cursor.fetchall()
            cursor.execute("SET SESSION information_schema_stats_expiry = 0")
            cursor.execute("""
                SELECT TABLE_NAME AS table_name, DATA_LENGTH AS data_bytes, INDEX_LENGTH AS index_bytes
                FROM information_schema.TABLES
                WHERE TABLE_SCHEMA = DATABASE() AND TABLE_TYPE = 'BASE TABLE' ORDER BY TABLE_NAME
            """)
            tables = cursor.fetchall()
        return {
            **counters,
            "groups": groups,
            "tables": tables,
            "allocated_bytes": sum(row["data_bytes"] + row["index_bytes"] for row in tables),
        }

    def tablespace_disk_bytes(self) -> int:
        """Read the physical allocation of the current schema's file-per-table tablespaces."""
        with self._connection.cursor() as cursor:
            cursor.execute("""
                SELECT COALESCE(SUM(ALLOCATED_SIZE), 0)
                FROM information_schema.INNODB_TABLESPACES
                WHERE SUBSTRING_INDEX(NAME, '/', 1) = DATABASE()
            """)
            return int(cursor.fetchone()[0])
