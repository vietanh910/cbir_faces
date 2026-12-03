"""Run an end-to-end query on a lightly cropped portrait from the corpus."""

import argparse
import random
import sys
from pathlib import Path

import cv2
import mysql.connector

from scripts.query_cli import print_trace, run_query
from src.config import load_config, project_path
from src.database import FeatureDB
from src.normalizer import load_index
from src.preprocess import decode_image, open_landmark_detector
from src.viz.intermediate import export_all


def main() -> int:
    """Crop a reproducible source, query the index and write all intermediate artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, help="Thư mục xuất bộ kết quả demo.")
    args = parser.parse_args()
    config = load_config()
    out_dir = args.out_dir or project_path(config["paths"]["queries_dir"]) / "stage4_demo"
    out_dir = out_dir.resolve()
    input_path = out_dir.with_name(f"{out_dir.name}_input.png")
    try:
        with FeatureDB() as db:
            index = load_index(db, config["database"]["batch_size"])
            source = random.Random(config["seed"]).choice(index.images)
            image = decode_image(project_path(source.path))
            h, w = image.shape[:2]
            fraction = config["presentation"]["demo_crop_fraction"]
            if not 0 < fraction <= 1:
                raise ValueError("demo_crop_fraction phải nằm trong (0,1].")
            crop_h, crop_w = max(1, round(h * fraction)), max(1, round(w * fraction))
            y, x = (h - crop_h) // 2, (w - crop_w) // 2
            ok, encoded = cv2.imencode(".png", image[y:y + crop_h, x:x + crop_w])
            if not ok:
                raise OSError("Không mã hóa được ảnh demo.")
            input_path.parent.mkdir(parents=True, exist_ok=True)
            input_path.write_bytes(encoded.tobytes())
            with open_landmark_detector(
                project_path(config["paths"]["model_file"]), config["landmarks"],
            ) as detector:
                trace = run_query(db, input_path, index, config, detector, exclude_self=False)
        print(f"Ảnh nguồn: {source.filename} | Crop: {crop_w} × {crop_h}")
        print_trace(trace, explain=True)
        files = export_all(trace, out_dir)
    except (mysql.connector.Error, OSError, RuntimeError, ValueError, ImportError, cv2.error) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"\nĐã xuất {len(files)} tệp trong {out_dir}")
    for path in files:
        print(f"  {path.name}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
