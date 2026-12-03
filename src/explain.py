"""Structured intermediate results shared by ranking and query presentation."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.database import Vector
from src.features.geometry import FaceGeometry
from src.features.shape import ShapeDetails
from src.features.texture import TextureDetails
from src.normalizer import NormalizedIndex
from src.preprocess import PreprocessedImage

DistanceArray = NDArray[np.float64]
GROUP_LABELS = {"color": "màu sắc", "texture": "kết cấu", "shape": "hình dạng", "geometry": "hình học"}


@dataclass(frozen=True)
class RankingRow:
    """One ranked candidate with the group distances used in the weighted total."""

    rank: int
    image_id: int
    filename: str
    D_total: float
    D_color: float
    D_texture: float
    D_shape: float
    D_geometry: float
    similarity: float


@dataclass(frozen=True)
class GroupDistances:
    """All-corpus distances in the aligned order of NormalizedIndex.image_ids."""

    dim: int
    sum_squared: DistanceArray
    raw: DistanceArray
    sqrt_dim: DistanceArray
    scaled: DistanceArray
    divisor: float
    weighted: DistanceArray


@dataclass(frozen=True)
class DistanceRow:
    """One row of the detailed calculation for a selected candidate."""

    group: str
    sum_squared: float
    raw: float
    dim: int
    sqrt_dim: float
    scaled: float
    weight: float
    weighted: float


@dataclass(frozen=True)
class FeatureDetails:
    """Intermediates captured during the same calculation as the raw vectors."""

    color_bins: tuple[int, int]
    texture: TextureDetails
    shape: ShapeDetails


@dataclass(frozen=True)
class QueryTrace:
    """Preprocessing, normalization, candidate distances and ranking of a query."""

    image_path: Path
    image: PreprocessedImage
    geometry: FaceGeometry | None
    landmark_ok: bool
    raw_vectors: dict[str, Vector]
    normalized_vectors: dict[str, Vector]
    clipped_dimensions: dict[str, int]
    feature_details: FeatureDetails
    index: NormalizedIndex
    weights: dict[str, float]
    distance_scaling: str
    distances: dict[str, GroupDistances]
    total_distance: DistanceArray
    query_image_id: int | None
    exclude_self: bool
    top10: tuple[RankingRow, ...]
    top5: tuple[RankingRow, ...]

    def breakdown(self, image_id: int) -> tuple[DistanceRow, ...]:
        """Read the exact values used for a candidate without recalculating distances."""
        ids = self.index.image_ids
        row = int(np.searchsorted(ids, image_id))
        if row == len(ids) or ids[row] != image_id:
            raise KeyError(image_id)
        return tuple(DistanceRow(
            group, float(values.sum_squared[row]), float(values.raw[row]), values.dim,
            float(values.sqrt_dim[row]), float(values.scaled[row]), self.weights[group],
            float(values.weighted[row]),
        ) for group, values in self.distances.items())


def distance_table(trace: QueryTrace, candidate: RankingRow) -> pd.DataFrame:
    """Build the canonical detailed table shared by B4, the CLI and CSV."""
    identity = {"rank": candidate.rank, "image_id": candidate.image_id, "filename": candidate.filename}
    rows = [
        {
            **identity, "Nhóm": row.group, "Σ(Q−I)²": row.sum_squared, "D_g": row.raw,
            "n_g": row.dim, "D_g/√n_g": row.sqrt_dim, "D dùng": row.scaled,
            "Trọng số": row.weight, "Đóng góp": row.weighted,
        }
        for row in trace.breakdown(candidate.image_id)
    ]
    rows.append({**identity, "Nhóm": "Tổng", "D_total": candidate.D_total,
                 "similarity": candidate.similarity})
    return pd.DataFrame(rows)


def similarity_comment(candidate: RankingRow) -> str:
    """Describe the strongest and weakest relative matches using the scaled group distances."""
    values = {group: getattr(candidate, f"D_{group}") for group in GROUP_LABELS}
    best, worst = min(values, key=values.get), max(values, key=values.get)
    if np.isclose(values[best], values[worst], rtol=0, atol=1e-9):
        return "Mức tương đồng gần như nhau ở cả bốn nhóm."
    return f"Giống nhất về {GROUP_LABELS[best]}, khác nhất về {GROUP_LABELS[worst]}."
