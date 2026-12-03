"""Verify intermediate exports, score reproduction and the Streamlit interaction."""

import json
import cv2
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import warnings
from zipfile import ZipFile

from matplotlib import font_manager, ft2font
import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app import query_archive
from src import similarity
from src.config import PROJECT_ROOT, load_config, project_path
from src.database import FeatureDB
from src.explain import distance_table
from src.normalizer import load_index
from src.preprocess import decode_image, open_landmark_detector
from src.viz import intermediate as viz
from src.viz.intermediate import export_all

EXPECTED_FILES = {
    "01_preprocess_landmarks.png", "01_measurements.csv", "02_color.png", "02_color_values.csv",
    "03_texture.png", "03_texture_values.csv", "04_shape.png", "05_geometry.csv", "05_geometry.png",
    "06_vectors_before_after.png", "06_feature_vector_summary.json", "07_distance_breakdown.csv",
    "08_distance_distribution.png", "09_ranking_top10.csv", "10_top5.png",
    "11_contribution_bar.png", "12_trace.json",
}


@pytest.fixture(scope="module")
def query_and_exports(tmp_path_factory: pytest.TempPathFactory):
    config = load_config()
    if not project_path(config["paths"]["env_file"]).is_file():
        pytest.skip("Cần .env để kiểm tra truy vấn trên dữ liệu MySQL.")
    with FeatureDB() as database:
        index = load_index(database, config["database"]["batch_size"])
    model = project_path(config["paths"]["model_file"])
    with open_landmark_detector(model, config["landmarks"]) as detector:
        trace = similarity.search(project_path(index.images[0].path), index, config, detector, exclude_self=True)
    output = tmp_path_factory.mktemp("intermediate")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r"Glyph .* missing from font")
        files = export_all(trace, output)
    return trace, output, files


def test_exports_and_vietnamese_font(query_and_exports) -> None:
    trace, output, paths = query_and_exports
    assert {path.name for path in paths} == EXPECTED_FILES
    assert {path.name[:2] for path in paths} == {f"{step:02d}" for step in range(1, 13)}
    assert all(path.is_file() and path.stat().st_size for path in paths)
    assert (output / "04_shape.png").read_bytes().startswith(b"\x89PNG")
    summary = json.loads((output / "06_feature_vector_summary.json").read_text(encoding="utf-8"))
    for row in summary["groups"]:
        group = row["Nhóm"]
        for suffix, values in (("thô", trace.raw_vectors[group]), ("chuẩn hóa", trace.normalized_vectors[group])):
            assert row[f"Min {suffix}"] == float(values.min())
            assert row[f"Max {suffix}"] == float(values.max())
            assert row[f"Mean {suffix}"] == float(values.mean(dtype=np.float64))
    font = ft2font.FT2Font(font_manager.findfont("DejaVu Sans"))
    assert all(font.get_char_index(ord(char)) for char in "á à ả ã ạ ắ ặ ế ễ ệ ố ộ ớ ợ ứ ự ỳ ỵ đ Đ Σ √")


def test_top5_plot_survives_missing_portrait(query_and_exports, tmp_path: Path) -> None:
    trace, _, _ = query_and_exports
    first = trace.top5[0]
    images = tuple(replace(image, path=str(tmp_path / "missing.jpg")) if image.image_id == first.image_id else image
                   for image in trace.index.images)
    figure = viz.plot_top5(replace(trace, index=replace(trace.index, images=images)))
    assert [label.get_text() for label in figure.axes[0].texts] == ["Ảnh không đọc được"]
    assert sum(len(axis.images) for axis in figure.axes) == 4
    assert viz.figure_png(figure).startswith(b"\x89PNG")


def test_trace_json_reproduces_totals_and_top_five(query_and_exports) -> None:
    trace, output, _ = query_and_exports
    document = json.loads((output / "12_trace.json").read_text(encoding="utf-8"))
    ids = np.asarray(document["image_ids"])
    totals = np.zeros(ids.shape, dtype=np.float64)
    contributions = np.zeros(ids.shape, dtype=np.float64)
    for group, weight in document["weights"].items():
        diff = np.asarray(document["database_normalized"][group]) - document["query_normalized"][group]
        distances = document["groups"][group]
        totals += weight * np.linalg.norm(diff, axis=1) / distances["divisor"]
        contributions += distances["weighted"]
    np.testing.assert_allclose(totals, trace.total_distance, atol=1e-6, rtol=0)
    np.testing.assert_allclose(contributions, document["D_total"], atol=1e-6, rtol=0)
    order = np.lexsort((ids, totals))
    if document["exclude_self"]:
        order = order[ids[order] != document["query_image_id"]]
    assert ids[order[:5]].tolist() == [row["image_id"] for row in document["top5"]]


def test_b4_rank_one_matches_exported_csv(query_and_exports) -> None:
    trace, output, _ = query_and_exports
    first = trace.top5[0]
    expected = distance_table(trace, first)
    csv = pd.read_csv(output / "07_distance_breakdown.csv")
    match = csv.loc[csv["image_id"] == first.image_id].reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, match, check_dtype=False, atol=1e-12, rtol=0)
    assert abs(expected["Đóng góp"].sum() - first.D_total) < 1e-6
    assert expected.iloc[-1]["similarity"] == first.similarity


def test_streamlit_shows_five_steps_and_reweights_without_extraction(monkeypatch) -> None:
    config = load_config()
    if not project_path(config["paths"]["env_file"]).is_file():
        pytest.skip("Cần .env để chạy ứng dụng qua AppTest.")
    filename = config["dataset"]["filename_template"].format(id=config["dataset"]["first_image_id"])
    path = project_path(config["paths"]["images_dir"]) / filename
    encoded, png = cv2.imencode(".png", decode_image(path))
    assert encoded
    content = png.tobytes()
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs:
                        SimpleNamespace(name="ban-sao.png", getvalue=lambda: content))
    st.cache_data.clear()
    with (
        patch.object(similarity, "extract_all", wraps=similarity.extract_all) as count,
        patch.object(similarity, "group_distances", wraps=similarity.group_distances) as euclid,
    ):
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
        assert not app.exception
        assert count.call_count == 0
        app.button(key="search").click().run()
        assert not app.exception
        assert count.call_count == 1
        step_labels = [tab.label[:2] for tab in app.tabs if tab.label.startswith("B")]
        assert step_labels == ["B1", "B2", "B3", "B4", "B5"]
        first_detail = next(frame.value for frame in app.dataframe if "Đóng góp" in frame.value)
        assert first_detail["rank"].eq(1).all()
        original = next(frame.value for frame in app.dataframe if "Nhận xét" in frame.value)
        assert original.iloc[0]["filename"] == filename
        assert original.iloc[0]["D_total"] == 0.0
        app.number_input(key="weight-color").set_value(0.25).run()
        assert app.button(key="search").proto.disabled
        app.number_input(key="weight-geometry").set_value(0.15).run()
        assert not app.exception
        assert not app.button(key="search").proto.disabled
        updated = next(frame.value for frame in app.dataframe if "Nhận xét" in frame.value)
        assert not np.array_equal(original["D_total"], updated["D_total"])
        app.selectbox(key="distance-scaling").set_value("median")
        app.checkbox(key="exclude-self").set_value(True).run()
        filtered = next(frame.value for frame in app.dataframe if "Nhận xét" in frame.value)
        assert filename not in filtered["filename"].tolist()
        assert any(f"Đã loại {filename}" in item.value for item in app.caption)
        app.number_input(key="weight-shape").set_value(0.40).run()
        assert app.button(key="search").proto.disabled
        next(button for button in app.sidebar.button if button.label == "Khôi phục mặc định").click().run()
        assert not app.exception
        assert not app.warning
        assert not app.button(key="search").proto.disabled
        defaults = config["similarity"]
        assert app.selectbox(key="distance-scaling").value == defaults["distance_scaling"]
        assert app.checkbox(key="exclude-self").value == defaults["exclude_self"]
        for group, weight in defaults["weights"].items():
            assert app.number_input(key=f"weight-{group}").value == weight
        restored = next(frame.value for frame in app.dataframe if "Nhận xét" in frame.value)
        pd.testing.assert_frame_equal(original, restored)
        assert count.call_count == 1
        assert euclid.call_count == 4


def test_zip_contains_the_exact_numbered_artifacts(query_and_exports, monkeypatch) -> None:
    trace, _, paths = query_and_exports
    monkeypatch.setattr(viz, "export_all", lambda *_: paths)
    with ZipFile(BytesIO(query_archive(trace))) as archive:
        assert set(archive.namelist()) == EXPECTED_FILES
        assert archive.read("07_distance_breakdown.csv") == next(
            path.read_bytes() for path in paths if path.name == "07_distance_breakdown.csv"
        )
