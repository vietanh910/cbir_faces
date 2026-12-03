"""Regression tests for stage-zero dataset and configuration checks."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

from scripts.check_dataset import check_dataset, check_landmarks
from scripts.check_mysql import read_connection_settings


class DatasetCheckTests(TestCase):
    def test_reports_missing_unexpected_unreadable_and_wrong_size(self) -> None:
        """Keep failure categories distinct and account for bytes in bad images."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("1.jpg", "2.jpg", "3.jpg", "04.jpg"):
                (root / name).write_bytes(b"sample")

            with patch("scripts.check_dataset.decode_image") as decoder:
                decoder.side_effect = [
                    SimpleNamespace(shape=(224, 224, 3)),
                    ValueError("invalid image"),
                    SimpleNamespace(shape=(240, 200, 3)),
                ]
                report = check_dataset(
                    root, ["1.jpg", "2.jpg", "3.jpg", "4.jpg"], (224, 224)
                )

        self.assertEqual(report.present_count, 4)
        self.assertEqual(report.error_count, 4)
        self.assertEqual(report.total_bytes, 18)
        self.assertEqual(report.valid_images, [root / "1.jpg"])
        self.assertEqual(report.missing, ["4.jpg"])
        self.assertEqual(report.unexpected, ["04.jpg"])
        self.assertEqual(report.unreadable, {"2.jpg": "invalid image"})
        self.assertEqual(report.wrong_size, {"3.jpg": (200, 240)})


class LandmarkCheckTests(TestCase):
    def test_checks_twenty_images_and_previews_six_detections(self) -> None:
        """Keep detecting throughout the sample after the preview quota is met."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "face_landmarker.task"
            model.write_bytes(b"test model data")
            diagrams = root / "diagrams"
            images = [root / f"{index}.jpg" for index in range(1, 21)]
            config = {
                "paths": {"model_file": str(model), "diagrams_dir": str(diagrams)},
                "seed": 42,
                "landmarks": {
                    "check_sample_size": 20,
                    "check_preview_count": 6,
                    "num_faces": 1,
                    "min_face_detection_confidence": 0.5,
                    "min_face_presence_confidence": 0.5,
                },
            }
            mediapipe = MagicMock()
            vision = mediapipe.tasks.vision
            detector = vision.FaceLandmarker.create_from_options.return_value.__enter__.return_value
            success = SimpleNamespace(face_landmarks=[[SimpleNamespace(x=0.5, y=0.5)]])
            detector.detect.side_effect = [SimpleNamespace(face_landmarks=[])] + [success] * 19

            with (
                patch.dict("sys.modules", {"cv2": MagicMock(), "mediapipe": mediapipe}),
                patch("scripts.check_dataset.version", return_value="0.10.32"),
                patch("scripts.check_dataset.decode_image") as decode,
                patch("scripts.check_dataset.write_landmark_preview") as preview,
                self.assertLogs("scripts.check_dataset", level="INFO") as log,
            ):
                self.assertTrue(check_landmarks(images, config))

            sampled = [call.args[0] for call in decode.call_args_list]
            self.assertEqual(len(sampled), 20)
            self.assertEqual(set(sampled), set(images))
            self.assertEqual(detector.detect.call_count, 20)
            self.assertEqual(
                [call.args[2] for call in preview.call_args_list],
                [diagrams / f"landmark_check_{path.stem}.png" for path in sampled[1:7]],
            )
            self.assertIn("Phát hiện landmark: 19/20 | Đã xuất PNG: 6/6", log.output[-1])


class MySQLSettingsTests(TestCase):
    def test_missing_env_stops_before_connection(self) -> None:
        """A missing local credentials file triggers a setup error."""
        with TemporaryDirectory() as directory:
            env_path = Path(directory) / ".env"
            with self.assertRaisesRegex(FileNotFoundError, r"\.env\.example"):
                read_connection_settings(env_path)
