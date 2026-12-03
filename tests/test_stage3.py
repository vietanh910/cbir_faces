"""Test Min-Max, vectorized weighting and repeatable MySQL retrieval."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from src.config import load_config, project_path
from src.database import FeatureDB
from src.normalizer import MinMaxStats, NormalizedIndex, load_index
from src.preprocess import LandmarkDetector, open_landmark_detector
from src.similarity import group_distances, search, validate_weights


def test_minmax_clips_and_maps_constant_dimensions_to_zero() -> None:
    matrix = np.array([[1, 2, 7], [3, 6, 7]], dtype=np.float32)
    params = MinMaxStats.fit(matrix)
    np.testing.assert_array_equal(params.transform(matrix)[0], [[0, 0, 0], [1, 1, 0]])
    query, clipped = params.transform(np.array([-1, 8, 20], dtype=np.float32))
    np.testing.assert_array_equal(query, [0, 1, 0])
    assert query.dtype == np.float32 and clipped == 2
    middle, clipped = params.transform(np.array([2, 3, 7], dtype=np.float32))
    np.testing.assert_array_equal(middle, [0.5, 0.25, 0])
    assert clipped == 0


def test_weights_are_finite_nonnegative_and_sum_to_one() -> None:
    weights = load_config()["similarity"]["weights"]
    assert sum(validate_weights(weights).values()) == pytest.approx(1)
    with pytest.raises(ValueError, match="Tổng"):
        validate_weights({**weights, "shape": 0.36})
    with pytest.raises(ValueError, match="không âm"):
        validate_weights({**weights, "shape": -0.1, "color": 0.65})
    with pytest.raises(ValueError, match="hữu hạn"):
        validate_weights({**weights, "shape": np.nan})


def test_distances_and_median_scaling_exclude_only_self_from_reference() -> None:
    query = np.zeros(2, dtype=np.float32)
    matrix = np.array([[0, 0], [0, 1], [1, 1]], dtype=np.float32)
    values = group_distances(query, matrix, 0.25, "median", 0)
    np.testing.assert_array_equal(values.sum_squared, [0, 1, 2])
    np.testing.assert_allclose(values.raw, [0, 1, np.sqrt(2)])
    np.testing.assert_allclose(values.raw, cdist(query[None, :], matrix)[0])
    np.testing.assert_allclose(values.sqrt_dim, [0, 1 / np.sqrt(2), 1])
    assert values.divisor == pytest.approx((1 + np.sqrt(2)) / 2)
    np.testing.assert_allclose(values.weighted, values.raw * 0.25 / values.divisor)
    zero = group_distances(query, np.zeros_like(matrix), 0.25, "median", 0)
    assert zero.divisor == pytest.approx(np.sqrt(2))
    assert not zero.scaled.any()


@pytest.fixture(scope="module")
def query_setup() -> tuple[dict[str, Any], NormalizedIndex, LandmarkDetector]:
    config = load_config()
    if not project_path(config["paths"]["env_file"]).is_file():
        pytest.skip("Cần .env cho kiểm thử truy vấn trên MySQL.")
    with FeatureDB() as db:
        index = load_index(db, config["database"]["batch_size"])
    with open_landmark_detector(project_path(config["paths"]["model_file"]), config["landmarks"]) as detector:
        yield config, index, detector


def test_mysql_self_match_ranking_trace_and_repeatability(query_setup) -> None:
    config, index, detector = query_setup
    source = project_path(index.images[0].path)
    first = search(source, index, config, detector, exclude_self=False)
    second = search(source, index, config, detector, exclude_self=False)
    assert first.top5[0].filename == index.images[0].filename
    assert first.top5[0].D_total == pytest.approx(0, abs=1e-9)
    assert first.top5[0].similarity == pytest.approx(1)
    assert first.top10 == second.top10
    np.testing.assert_array_equal(first.total_distance, second.total_distance)
    assert first.top5 == first.top10[:5]
    assert len(first.top5) == 5 and len(first.top10) == 10
    for group, matrix in index.matrices.items():
        query = first.normalized_vectors[group]
        assert np.isfinite(matrix).all() and ((0 <= matrix) & (matrix <= 1)).all()
        assert np.isfinite(query).all() and ((0 <= query) & (query <= 1)).all()
        assert first.distances[group].raw.shape == (index.image_ids.size,)
        assert np.isfinite(first.distances[group].raw).all()

    excluded = search(source, index, config, detector, exclude_self=True)
    assert excluded.top5 == tuple(
        type(row)(rank, row.image_id, row.filename, row.D_total, row.D_color, row.D_texture,
                  row.D_shape, row.D_geometry, row.similarity)
        for rank, row in enumerate(first.top10[1:6], start=1)
    )
    totals = [row.D_total for row in excluded.top5]
    assert totals == sorted(totals)
    selected = excluded.top5[0]
    details = excluded.breakdown(selected.image_id)
    assert sum(row.weighted for row in details) == pytest.approx(selected.D_total, abs=1e-12)
    for row in details:
        assert row.raw ** 2 == pytest.approx(row.sum_squared)
        assert row.sqrt_dim == pytest.approx(row.raw / np.sqrt(row.dim))
        assert row.weighted == pytest.approx(row.scaled * row.weight)


def test_external_same_filename_does_not_exclude_and_missing_landmark_uses_mean(query_setup, tmp_path: Path) -> None:
    config, index, _ = query_setup
    original = project_path(index.images[0].path)
    external = tmp_path / original.name
    external.write_bytes(original.read_bytes())
    result = search(external, index, config, lambda _: None, exclude_self=True)
    assert result.query_image_id is None and not result.landmark_ok and result.geometry is None
    np.testing.assert_array_equal(result.raw_vectors["geometry"], index.geometry_mean)
