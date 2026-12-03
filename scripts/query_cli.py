"""Search with a portrait and display the top five results."""

import argparse
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import mysql.connector
import pandas as pd

from src.config import load_config, project_path
from src.database import FeatureDB
from src.explain import QueryTrace, distance_table
from src.normalizer import NormalizedIndex, load_index
from src.preprocess import LandmarkDetector, open_landmark_detector
from src.similarity import search
from src.viz.intermediate import export_all


def run_query(
    db: FeatureDB, path: Path, index: NormalizedIndex, config: dict[str, Any],
    detector: LandmarkDetector, *, exclude_self: bool | None = None,
) -> QueryTrace:
    """Search and persist one query log with distances aligned to corpus IDs."""
    trace = search(path, index, config, detector, exclude_self=exclude_self)
    db.log_query(
        str(trace.image_path), [asdict(row) for row in trace.top5],
        {"image_ids": index.image_ids.tolist(), "D_total": trace.total_distance.tolist()},
    )
    return trace


def print_trace(trace: QueryTrace, explain: bool) -> None:
    """Print ranking and the exact first-candidate calculation in the trace."""
    def precision(value: float) -> str:
        return f"{value:.9f}"

    print(f"Ảnh truy vấn: {trace.image_path}")
    print(f"landmark_ok={int(trace.landmark_ok)} | exclude_self={trace.exclude_self} | "
          f"cân thang={trace.distance_scaling}")
    if not trace.top5:
        print("Không có kết quả sau khi loại ảnh truy vấn.")
        return
    print(pd.DataFrame([asdict(row) for row in trace.top5]).to_string(index=False, float_format=precision))
    if explain:
        first = trace.top5[0]
        detail = distance_table(trace, first).iloc[:-1].drop(
            columns=["rank", "image_id", "filename", "D_total", "similarity"]
        )
        detail["n_g"] = detail["n_g"].astype(int)
        print(f"\nTính chi tiết hạng 1 · {first.filename}")
        print(detail.to_string(index=False, float_format=precision))
        print(f"D_total = {first.D_total:.9f} | similarity = 1/(1+D_total) = {first.similarity:.9f}")


def main() -> int:
    """Load the normalized corpus, execute one query and display its results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path, help="Đường dẫn ảnh truy vấn.")
    parser.add_argument("--exclude-self", action="store_true", default=None, help="Loại chính ảnh truy vấn.")
    parser.add_argument("--explain", action="store_true", help="In bảng tính của kết quả hạng 1.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_config()
    try:
        with FeatureDB() as db:
            index = load_index(db, config["database"]["batch_size"])
            with open_landmark_detector(
                project_path(config["paths"]["model_file"]), config["landmarks"],
            ) as detector:
                trace = run_query(db, args.image, index, config, detector, exclude_self=args.exclude_self)
        print_trace(trace, args.explain)
        out_dir = project_path(config["paths"]["queries_dir"]) / f"cli-{uuid4().hex}"
        files = export_all(trace, out_dir)
        print(f"Đã xuất {len(files)} tệp tại {out_dir}")
    except (mysql.connector.Error, OSError, RuntimeError, ValueError, ImportError, cv2.error) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    # Keep table headings readable when PowerShell redirects the output.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
