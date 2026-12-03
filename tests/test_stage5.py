"""Verify the evaluation metrics, disjoint ablations and seeded perturbations."""

import numpy as np
import pandas as pd
import pytest

from scripts.run_eval import appearance_gaps, recovery, select_cases, settings_for, source_rank, transform
from src.config import load_config


def test_recovery_metrics_and_the_search_tie_break() -> None:
    ids = np.array([12, 19, 7, 35])
    distances = np.array([0.1, 0.15, 0.1, 0.2])
    assert source_rank(distances, ids, 2) == 1
    assert source_rank(distances, ids, 0) == 2
    assert source_rank(distances, ids, 1) == 3
    summary = recovery(np.array([1, 2, 5, 8]))
    assert summary["top1"] == 0.25
    assert summary["top5"] == 0.75
    assert summary["mrr"] == pytest.approx((1 + 1 / 2 + 1 / 5 + 1 / 8) / 4)


def test_all_twelve_settings_preserve_unit_weight() -> None:
    weights = load_config()["similarity"]["weights"]
    settings = settings_for(weights)
    assert len(settings) == len({setting.key for setting in settings}) == 12
    assert [setting.mode for setting in settings[:4]] == ["sqrt_dim", "sqrt_dim", "median", "raw"]
    for setting in settings:
        assert sum(setting.weights.values()) == pytest.approx(1)
        if setting.key.startswith("only_"):
            assert setting.weights[setting.key.removeprefix("only_")] == 1
        if setting.key.startswith("without_"):
            assert setting.weights[setting.key.removeprefix("without_")] == 0


def test_transforms_are_reproducible_and_keep_uint8_shape() -> None:
    pixels = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
    options = load_config()["evaluation"]
    for kind in ("flip", "brighten", "darken", "noise", "crop", "rotate_pos", "rotate_neg"):
        after, parameter = transform(pixels, kind, options, 42)
        repeat, repeated_parameter = transform(pixels, kind, options, 42)
        assert after.shape == pixels.shape
        assert after.dtype == pixels.dtype
        np.testing.assert_array_equal(after, repeat)
        assert parameter == repeated_parameter
    flipped, _ = transform(pixels, "flip", options, 42)
    np.testing.assert_array_equal(flipped, pixels[:, ::-1])
    bright, _ = transform(np.full_like(pixels, 250), "brighten", options, 42)
    assert (bright == 255).all()
    crop, fraction = transform(pixels, "crop", options, 42)
    assert 0.90 <= fraction <= 0.95 and not np.array_equal(crop, pixels)


def test_appearance_gaps_exclude_unmeasured_geometry() -> None:
    query = np.array([0.5, 0.4, 0.3, 0.3, 1.0, 0.2])
    candidates = np.array([[0.4, 0.3, 0.4, 0.3, 1.2, 0.3],
                           [0.7, 0.4, 0.3, 0.3, np.nan, 0.0]])
    np.testing.assert_allclose(appearance_gaps(query, candidates), [0.15, np.sqrt(0.02) / 2, 0.2, 0.15])


def test_case_selection_uses_source_rank_and_distinct_families() -> None:
    rows = pd.DataFrame({
        "family": ["a", "a", "b", "c", "a", "a", "b", "c"],
        "rank_proposed_sqrt": [1, 1, 1, 1, 20, 100, 10, 2],
        "second_d": [1.0, 2.0, 1.0, 1.0, 0.2, 0.2, 0.2, 0.2],
        "source_d": [0.4, 0.4, 0.6, 0.8, 0.5, 0.7, 0.4, 0.21],
    })
    good, bad = select_cases(rows)
    assert good.index.tolist() == [1, 2, 3]
    assert bad["rank_proposed_sqrt"].tolist() == [100, 10, 2]
