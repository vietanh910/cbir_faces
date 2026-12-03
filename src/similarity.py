"""Vectorized retrieval over a normalized corpus."""

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from src.database import GROUP_DIMENSIONS, Vector
from src.explain import FeatureDetails, GroupDistances, QueryTrace, RankingRow
from src.extract_all import extract_all
from src.features.geometry import FaceGeometry
from src.features.shape import ShapeDetails
from src.features.texture import TextureDetails
from src.normalizer import NormalizedIndex
from src.preprocess import LandmarkDetector, PreprocessedImage, preprocess


@dataclass(frozen=True)
class QueryFeatures:
    """Raw descriptors and intermediates from one feature extraction."""

    image: PreprocessedImage
    geometry: FaceGeometry | None
    landmark_ok: bool
    raw_vectors: dict[str, Vector]
    feature_details: FeatureDetails


@dataclass(frozen=True)
class PreparedQuery(QueryFeatures):
    """Extracted query with its weight-independent normalized distances."""

    normalized_vectors: dict[str, Vector]
    clipped_dimensions: dict[str, int]
    distances: dict[str, GroupDistances]
    median_distances: dict[str, GroupDistances]
    self_row: int | None


def validate_weights(weights: Mapping[str, float]) -> dict[str, float]:
    """Check exact group membership, nonnegative finite weights and a unit sum."""
    if weights.keys() != GROUP_DIMENSIONS.keys():
        raise ValueError("Cần đúng bốn trọng số color, texture, shape, geometry.")
    normalized = {group: float(weights[group]) for group in GROUP_DIMENSIONS}
    if any(not math.isfinite(value) or value < 0 for value in normalized.values()):
        raise ValueError("Trọng số phải hữu hạn và không âm.")
    if not math.isclose(math.fsum(normalized.values()), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("Tổng trọng số phải bằng 1.")
    return normalized


def group_distances(
    query: Vector, matrix: Vector, weight: float, mode: str, self_row: int | None,
) -> GroupDistances:
    """Compute the squared sums and both scale conventions with NumPy."""
    diff = np.subtract(matrix, query, dtype=np.float64)
    sum_squared = np.einsum("ij,ij->i", diff, diff)
    raw = np.sqrt(sum_squared)
    dim = matrix.shape[1]
    sqrt_dim_divisor = math.sqrt(dim)
    sqrt_scaled = raw / sqrt_dim_divisor
    base = GroupDistances(dim, sum_squared, raw, sqrt_scaled, sqrt_scaled, sqrt_dim_divisor, sqrt_scaled)
    return _weight_distances(base, weight, mode, self_row)


def _weight_distances(
    base: GroupDistances, weight: float, mode: str, self_row: int | None,
) -> GroupDistances:
    """Apply the selected scale and weight without repeating Euclidean distances."""
    if mode == "sqrt_dim":
        return replace(base, weighted=base.sqrt_dim * weight)
    if mode == "median":
        raw = base.raw
        sample = raw if self_row is None else np.delete(raw, self_row)
        median = float(np.median(sample)) if sample.size else 0.0
        divisor = median if median > 0 else math.sqrt(base.dim)
        scaled = raw / divisor
        return replace(base, scaled=scaled, divisor=divisor, weighted=scaled * weight)
    raise ValueError("distance_scaling phải là sqrt_dim hoặc median.")


def extract_query(image: PreprocessedImage, geometry_mean: Vector, config: dict[str, Any]) -> QueryFeatures:
    """Extract the four raw descriptors and the illustration data once."""
    extracted = extract_all(image, config, geometry_mean=geometry_mean, include_details=True)
    geometry = extracted["geometry_details"]
    texture, shape = extracted["texture_details"], extracted["shape_details"]
    if not isinstance(texture, TextureDetails) or not isinstance(shape, ShapeDetails):
        raise ValueError("Thiếu dữ liệu minh họa cho truy vấn.")
    color_config = config["features"]["color"]
    details = FeatureDetails((color_config["rgb_bins"], color_config["hsv_bins"]), texture, shape)
    raw_vectors = {}
    for group in GROUP_DIMENSIONS:
        raw = extracted[group]
        if not isinstance(raw, np.ndarray):
            raise ValueError(f"{group}: thiếu vector truy vấn.")
        raw_vectors[group] = raw
    return QueryFeatures(
        image, geometry if isinstance(geometry, FaceGeometry) else None,
        bool(extracted["landmark_ok"]), raw_vectors, details,
    )


def prepare_distances(
    features: QueryFeatures, index: NormalizedIndex, *, self_row: int | None = None,
) -> PreparedQuery:
    """Normalize the query and calculate Euclidean distances against the in-memory index."""
    normalized_vectors, clipped, distances = {}, {}, {}
    for group, raw in features.raw_vectors.items():
        normalized_vectors[group], clipped[group] = index.stats[group].transform(raw)
        distances[group] = group_distances(
            normalized_vectors[group], index.matrices[group], 1.0, "sqrt_dim", None
        )
    return PreparedQuery(
        features.image, features.geometry, features.landmark_ok, features.raw_vectors, features.feature_details,
        normalized_vectors, clipped, distances,
        {group: _weight_distances(base, 1.0, "median", self_row) for group, base in distances.items()},
        self_row,
    )


def prepare_query(
    image: PreprocessedImage, index: NormalizedIndex, config: dict[str, Any],
    *, self_row: int | None = None,
) -> PreparedQuery:
    """Extract, normalize and compute weight-independent distances."""
    return prepare_distances(extract_query(image, index.geometry_mean, config), index, self_row=self_row)


def search(
    image_path: Path,
    index: NormalizedIndex,
    config: dict[str, Any],
    detector: LandmarkDetector,
    *,
    weights: Mapping[str, float] | None = None,
    exclude_self: bool | None = None,
    distance_scaling: str | None = None,
) -> QueryTrace:
    """Preprocess a query, score every indexed image and return the full trace."""
    source = image_path.resolve()
    size = config["dataset"]["width"], config["dataset"]["height"]
    self_row = index.rows_by_path.get(os.path.normcase(str(source)))
    prepared = prepare_query(preprocess(source, size, detector), index, config, self_row=self_row)
    return rank_query(
        prepared, source, index, config, weights=weights, exclude_self=exclude_self,
        distance_scaling=distance_scaling,
    )


def rank_query(
    prepared: PreparedQuery, source: Path, index: NormalizedIndex, config: dict[str, Any],
    *, weights: Mapping[str, float] | None = None, exclude_self: bool | None = None,
    distance_scaling: str | None = None,
) -> QueryTrace:
    """Rank a prepared query using cached features and Euclidean distances."""
    options = config["similarity"]
    weights = validate_weights(options["weights"] if weights is None else weights)
    mode = options["distance_scaling"] if distance_scaling is None else distance_scaling
    if mode not in ("sqrt_dim", "median"):
        raise ValueError("distance_scaling phải là sqrt_dim hoặc median.")
    exclude_self = options["exclude_self"] if exclude_self is None else exclude_self
    self_row = prepared.self_row
    self_id = int(index.image_ids[self_row]) if self_row is not None else None

    base_distances = prepared.distances if mode == "sqrt_dim" else prepared.median_distances
    distances = {group: replace(base, weighted=base.scaled * weights[group])
                 for group, base in base_distances.items()}
    totals = np.sum([values.weighted for values in distances.values()], axis=0)
    candidates = np.lexsort((index.image_ids, totals))
    if exclude_self and self_row is not None:
        candidates = candidates[candidates != self_row]

    top_k, trace_k = options["top_k"], options["trace_top_k"]
    rows = []
    for rank, row in enumerate(candidates[:max(top_k, trace_k)], start=1):
        item = index.images[row]
        total = float(totals[row])
        color, texture, shape, ratios = (float(distances[group].scaled[row]) for group in GROUP_DIMENSIONS)
        rows.append(RankingRow(
            rank, item.image_id, item.filename, total, color, texture, shape, ratios, 1 / (1 + total),
        ))
    return QueryTrace(
        image_path=source, image=prepared.image, geometry=prepared.geometry,
        landmark_ok=prepared.landmark_ok, raw_vectors=prepared.raw_vectors,
        normalized_vectors=prepared.normalized_vectors, clipped_dimensions=prepared.clipped_dimensions,
        feature_details=prepared.feature_details, index=index,
        weights=weights, distance_scaling=mode, distances=distances, total_distance=totals,
        query_image_id=self_id, exclude_self=exclude_self, top10=tuple(rows[:trace_k]), top5=tuple(rows[:top_k]),
    )
