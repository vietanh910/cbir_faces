"""Check storage and rebuilding against cbir_faces with rollback-isolated rows."""

import uuid
from unittest.mock import MagicMock

import numpy as np
import pytest

from scripts.build_index import IndexedImage, write_index
from src.config import load_config, project_path
from src.database import FLOAT32_STORAGE, GROUP_DIMENSIONS, FeatureDB
from src.features.geometry import FaceGeometry


class RollBackTestRows(Exception):
    """Signal that the live MySQL test rows must be rolled back."""


@pytest.fixture
def db():
    config = load_config()
    if not project_path(config["paths"]["env_file"]).is_file():
        pytest.skip("Cần .env để chạy kiểm thử MySQL.")
    with FeatureDB() as connection:
        yield connection


def test_insert_upsert_get_matrix_and_geometry(db):
    """Round-trip raw vectors, preserve the ID on upsert and roll back the fixture rows."""
    filename = f"test-{uuid.uuid4().hex}.jpg"
    vectors = {group: np.linspace(0, 1, size, dtype=np.float32)
               for group, size in GROUP_DIMENSIONS.items()}
    updated = np.full(GROUP_DIMENSIONS["color"], 0.125, dtype=np.float32)

    with pytest.raises(RollBackTestRows), db.transaction():
        image_id = db.insert_image(filename, f"data/images/{filename}", 224, 224, False)
        assert db.insert_image(filename, f"data/images/{filename}", 224, 224, True) == image_id
        db.upsert_features(image_id, vectors)
        db.upsert_geometry([(image_id, vectors["geometry"], {10: [110.0, 25.0]})])
        db.upsert_features(image_id, {"color": updated})

        image = db.get_by_id(image_id)
        assert image["filename"] == filename and image["landmark_ok"] == 1
        assert image["geometry"]["landmarks_json"] == {"10": [110.0, 25.0]}
        assert image["geometry"]["r5"] == pytest.approx(1)
        for group, size in GROUP_DIMENSIONS.items():
            ids, matrix = db.get_matrix(group)
            assert matrix.shape == (ids.size, size)
            assert matrix.dtype == np.float32
            expected = updated if group == "color" else vectors[group]
            np.testing.assert_array_equal(matrix[ids == image_id], expected[None, :])
            np.testing.assert_array_equal(image["features"][group], expected)

        invalid = updated.copy()
        invalid[0] = np.nan
        with pytest.raises(ValueError, match="hữu hạn"):
            db.upsert_features(image_id, {"color": invalid})
        np.testing.assert_array_equal(db.get_by_id(image_id)["features"]["color"], updated)
        raise RollBackTestRows

    assert db.get_by_id(image_id) is None


def test_raw_upsert_invalidates_minmax_in_same_transaction(db):
    original_stats = db.get_norm_stats()
    image = db.get_image_refs()[0]
    original = db.get_by_id(image.image_id)["features"]["color"]

    with pytest.raises(RollBackTestRows), db.transaction():
        db.invalidate_normalization()
        db.insert_norm_stats([("color", 0, 0.0, 1.0)])
        db.insert_normalized([(image.image_id, "color", original)])
        changed = np.roll(original, 1)
        db.upsert_features(image.image_id, {"color": changed})
        assert not db.get_norm_stats()
        assert not db.get_matrix("color", normalized=True)[0].size
        np.testing.assert_array_equal(db.get_by_id(image.image_id)["features"]["color"], changed)
        raise RollBackTestRows

    assert db.get_norm_stats() == original_stats
    np.testing.assert_array_equal(db.get_by_id(image.image_id)["features"]["color"], original)


def test_sql_detects_nan_and_both_signs_of_infinity(db):
    """Inject bytes only within a rolled-back transaction to verify the SQL audit."""
    filename = f"test-{uuid.uuid4().hex}.jpg"
    encoded = np.array([np.nan, np.inf, -np.inf, 0, -1], dtype=FLOAT32_STORAGE)
    config = load_config()
    with pytest.raises(RollBackTestRows), db.transaction():
        image_id = db.insert_image(filename, f"data/images/{filename}", 224, 224, False)
        with db._connection.cursor() as cursor:
            cursor.execute(
                "INSERT INTO features(image_id, group_name, dim, vector) VALUES (%s, %s, %s, %s)",
                (image_id, "geometry", encoded.size, encoded.tobytes()),
            )
        reports = dict((cols[0], rows) for cols, rows in
                       db.run_sql_file(project_path(config["paths"]["verify_index_file"])))
        assert reports["nonfinite_float32"] == [(3,)]
        raise RollBackTestRows

    assert db.get_by_id(image_id) is None


def test_batch_mean_geometry_and_rebuild_pruning():
    """Fit the fallback across batches and prune only after the last batch."""
    database = MagicMock(spec=FeatureDB)
    database.upsert_images.side_effect = [
        {"1.jpg": 1, "2.jpg": 2}, {"3.jpg": 3}
    ]
    database.remove_stale_images.return_value = 1
    left = np.array([0.8, 0.4, 0.3, 0.2, 0.02], dtype=np.float32)
    right = np.array([1.2, 0.6, 0.5, 0.4, 0.04], dtype=np.float32)
    landmarks = {10: [100.0, 20.0]}
    records = []
    for index, ratios in enumerate((left, None, right), start=1):
        geometry = None if ratios is None else FaceGeometry(ratios, {}, {}, {}, landmarks, (10, 152))
        name = f"{index}.jpg"
        rows = {group: np.zeros(size, dtype=np.float32)
                for group, size in GROUP_DIMENSIONS.items() if group != "geometry"}
        records.append(IndexedImage((name, f"data/images/{name}", 224, 224, geometry is not None),
                                    rows, geometry))

    assert write_index(database, records, 2, rebuild=True) == 1
    assert database.transaction.call_count == 2
    first_batch = database.upsert_geometry.call_args_list[0].args[0]
    assert first_batch[1][0] == 2 and first_batch[1][2] is None
    np.testing.assert_allclose(first_batch[1][1], [1, 0.5, 0.4, 0.3, 0.03])
    feature_rows = database.upsert_feature_batch.call_args_list[0].args[0]
    fallback = [vector for image_id, group, vector in feature_rows if image_id == 2 and group == "geometry"]
    np.testing.assert_array_equal(fallback[0], first_batch[1][1])
    database.remove_stale_images.assert_called_once_with(["1.jpg", "2.jpg", "3.jpg"])
