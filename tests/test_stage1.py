"""Verify stage-one descriptors, reference implementations and geometry."""

import json

import cv2
import numpy as np
import pytest
from skimage.feature import hog, local_binary_pattern
from skimage.filters import gabor

from src.config import load_config, project_path
from src.extract_all import extract_all
from src.features.geometry import measure_geometry, polygon_area
from src.features.shape import edge_histogram, hog_features
from src.features.texture import gabor_responses, gabor_statistics, lbp_histograms, uniform_lbp
from src.preprocess import PreprocessedImage, preprocess, rgb_to_gray, rgb_to_hsv
from src.viz.geometry_check import draw_geometry


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture
def face_points(config):
    """Provide an ellipse face and two eyes with known distances and named endpoints."""
    settings = config["features"]["geometry"]
    points = np.zeros((478, 2), dtype=np.float32)
    for name, center, axes in (
        ("face_oval", (112, 110), (65, 82)),
        ("left_eye", (141, 90), (14, 6)),
        ("right_eye", (83, 90), (14, 6)),
    ):
        indices = settings[name]
        phase = np.arange(len(indices)) * (2 * np.pi / len(indices))
        points[indices] = center + np.column_stack((np.cos(phase), np.sin(phase))) * axes
    points[settings["face_width"]] = [[47, 104], [177, 110]]
    points[settings["face_height"]] = [[112, 28], [112, 192]]
    points[settings["mouth_width"]] = [[90, 143], [134, 143]]
    points[settings["nose_height"]] = [[112, 83], [112, 123]]
    return points


def test_real_image_dimensions_and_color(config, face_points):
    path = project_path(config["paths"]["images_dir"]) / "1.jpg"
    image = preprocess(path, (224, 224), lambda _: face_points)
    result = extract_all(image, config)
    for group, size in (("color", 96), ("texture", 260), ("shape", 1424), ("geometry", 5)):
        assert result[group].shape == (size,)
        assert result[group].dtype == np.float32
        assert np.isfinite(result[group]).all()
    np.testing.assert_allclose(result["color"].reshape(6, 16).sum(axis=1, dtype=np.float64), 1)
    assert np.all((image.hsv >= 0) & (image.hsv <= 1))


def test_preprocess_resizes_and_converts_rgb(tmp_path):
    path = tmp_path / "ảnh.png"
    red = np.full((11, 17, 3), [0, 0, 255], dtype=np.uint8)
    path.write_bytes(cv2.imencode(".png", red)[1].tobytes())
    image = preprocess(path, (224, 224))
    assert image.original_rgb.shape == (11, 17, 3)
    assert image.rgb.shape == (224, 224, 3)
    np.testing.assert_equal(image.rgb[0, 0], [255, 0, 0])
    np.testing.assert_allclose(image.hsv[0, 0], [0, 1, 1])
    np.testing.assert_allclose(image.gray, 255 * 0.299)


@pytest.mark.parametrize("image_id", [1, 229, 52, 564, 1310])
def test_lbp_matches_reference(image_id, config):
    path = project_path(config["paths"]["images_dir"]) / f"{image_id}.jpg"
    gray = np.rint(preprocess(path, (224, 224)).gray).astype(np.uint8)
    settings = config["features"]["texture"]["lbp"]
    points, radius = settings["points"], settings["radius"]
    result = uniform_lbp(gray, points, radius)
    reference = local_binary_pattern(gray, points, radius, method="nri_uniform")
    np.testing.assert_array_equal(result, reference)
    hist = lbp_histograms(result, tuple(settings["grid"]), settings["bins"])
    assert hist.shape == (4, 59)
    np.testing.assert_allclose(hist.sum(axis=1, dtype=np.float64), 1)


def test_exif_orientation_is_applied():
    from io import BytesIO
    from PIL import Image, ImageOps
    from src.preprocess import decode_image_bytes

    pixels = np.zeros((20, 40, 3), dtype=np.uint8)
    pixels[:, :20, 0] = 255
    image = Image.fromarray(pixels)
    exif = image.getexif()
    exif[274] = 6
    buffer = BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    expected = np.asarray(ImageOps.exif_transpose(Image.open(BytesIO(buffer.getvalue()))))
    decoded = decode_image_bytes(buffer.getvalue())
    np.testing.assert_array_equal(decoded[:, :, ::-1], expected)


def test_gabor_matches_reference(config):
    gray = np.random.default_rng(42).uniform(0, 255, (32, 41)).astype(np.float32)
    settings = config["features"]["texture"]["gabor"]
    responses = gabor_responses(gray, settings["orientations_degrees"], settings["frequencies"])
    from skimage.filters import gabor_kernel
    from src.features.texture import _real_gabor_kernel

    reference = []
    for angle in settings["orientations_degrees"]:
        for frequency in settings["frequencies"]:
            kernel = gabor_kernel(frequency, theta=np.deg2rad(angle)).real
            np.testing.assert_array_equal(_real_gabor_kernel(frequency, angle), kernel[::-1, ::-1].astype(np.float32))
            real, _ = gabor(gray / 255, frequency, theta=np.deg2rad(angle), mode="reflect")
            reference.append(real)
    np.testing.assert_allclose(responses, reference, atol=2e-7)
    stats = gabor_statistics(responses)
    assert stats.shape == (8, 3)
    np.testing.assert_allclose(stats[0], [reference[0].mean(), reference[0].std(),
                                         np.mean(reference[0] ** 2)], atol=2e-7)


def test_hog_matches_reference(config):
    gray = np.random.default_rng(42).uniform(0, 255, (224, 224)).astype(np.float32)
    settings = config["features"]["shape"]["hog"]
    vector, illustration = hog_features(gray, settings, visualize=True)
    expected, expected_image = hog(gray, orientations=9, pixels_per_cell=(32, 32),
                                   cells_per_block=(2, 2), block_norm="L2-Hys", visualize=True)
    assert vector.shape == (1296,)
    np.testing.assert_array_equal(vector, expected)
    np.testing.assert_array_equal(illustration, expected_image)
    edge = edge_histogram(gray, (4, 4), 8).reshape(16, 8)
    assert np.isfinite(edge).all()
    np.testing.assert_allclose(edge.sum(axis=1, dtype=np.float64), 1)


def test_geometry_topology_matches_pinned_mediapipe(config):
    from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections as connections

    settings = config["features"]["geometry"]
    for name, edges in (
        ("left_eye", connections.FACE_LANDMARKS_LEFT_EYE),
        ("right_eye", connections.FACE_LANDMARKS_RIGHT_EYE),
        ("face_oval", connections.FACE_LANDMARKS_FACE_OVAL),
    ):
        cycle = settings[name]
        expected = {frozenset((edge.start, edge.end)) for edge in edges}
        assert {frozenset(pair) for pair in zip(cycle, cycle[1:] + cycle[:1])} == expected
    assert set(settings["face_width"] + settings["face_height"]) <= set(settings["face_oval"])
    lip_points = {point for edge in connections.FACE_LANDMARKS_LIPS for point in (edge.start, edge.end)}
    assert set(settings["mouth_width"]) <= lip_points


def test_shoelace_area_reversing_points():
    points = np.array([[1, 2], [4, 2], [4, 6], [1, 6]], dtype=np.float32)
    assert polygon_area(points) == polygon_area(points[::-1]) == 12


def test_geometry_ratios_overlay_and_json(config, face_points):
    geometry = measure_geometry(face_points, config["features"]["geometry"])
    assert geometry is not None
    np.testing.assert_allclose(geometry.ratios[:4], [130 / 164, 58 / 130, 44 / 130, 40 / 164])
    assert np.isfinite(geometry.ratios).all()
    assert np.all((geometry.ratios > 0) & (geometry.ratios < 1))
    assert geometry.ratios[4] == pytest.approx(geometry.measurements["A_eyes"] / geometry.measurements["A_f"])
    assert json.loads(json.dumps(geometry.landmarks))["10"] == [112, 28]
    rgb = np.zeros((224, 224, 3), dtype=np.uint8)
    overlay = draw_geometry(rgb, face_points, geometry)
    assert overlay.shape[1:] == (224, 3)
    assert overlay[28, 112].any()
    assert overlay[192, 112].any()
    assert cv2.imencode(".png", overlay)[0]


@pytest.mark.parametrize("intensity", [0, 255])
def test_flat_images_and_geometry_mean(intensity, config):
    rgb = np.full((224, 224, 3), intensity, dtype=np.uint8)
    gray = rgb_to_gray(rgb)
    image = PreprocessedImage(rgb, rgb, rgb_to_hsv(rgb), gray, np.zeros((478, 2), dtype=np.float32))
    mean = np.array([0.8, 0.5, 0.4, 0.3, 0.04], dtype=np.float32)
    with np.errstate(divide="raise", invalid="raise"):
        result = extract_all(image, config, geometry_mean=mean)
    assert not result["landmark_ok"]
    np.testing.assert_array_equal(result["geometry"], mean)
    np.testing.assert_allclose(result["color"].reshape(6, 16).sum(axis=1, dtype=np.float64), 1)
    assert np.isfinite(result["texture"]).all()
    assert not result["shape"].any()
    assert extract_all(image, config, landmark_evaluated=False)["geometry"] is None
