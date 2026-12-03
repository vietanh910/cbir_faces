"""Evaluate portrait retrieval using source recovery and unlabeled feature statistics."""

import json
import platform
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import mysql.connector
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import load_config, project_path
from src.database import FeatureDB
from src.explain import GROUP_LABELS, QueryTrace
from src.normalizer import NormalizedIndex, load_index
from src.preprocess import ByteImage, LandmarkDetector, decode_image, open_landmark_detector, prepare_image
from src.similarity import PreparedQuery, extract_query, prepare_distances, rank_query, validate_weights
from src.viz.evaluation import plot_ablation, plot_qualitative, plot_transform_metrics
from src.viz.intermediate import figure_png

TRANSFORMS = {
    "flip": ("flip", "Lật ngang"),
    "brighten": ("brightness", "Tăng sáng"),
    "darken": ("brightness", "Giảm sáng"),
    "noise": ("noise", "Nhiễu Gauss"),
    "crop": ("crop", "Crop / resize"),
    "rotate_pos": ("rotation", "Xoay +"),
    "rotate_neg": ("rotation", "Xoay −"),
}
FAMILIES = {"flip": "Lật ngang", "brightness": "Đổi sáng", "noise": "Nhiễu Gauss",
            "crop": "Crop / resize", "rotation": "Xoay"}
PROFILE_LABELS = {"brightness": "Độ sáng", "tone": "Tông màu", "r1": "R1", "contrast": "Độ tương phản"}


@dataclass(frozen=True)
class Setting:
    """One ablation configuration and the distances it uses."""

    key: str
    label: str
    mode: str
    weights: dict[str, float]


def settings_for(proposed: dict[str, float]) -> list[Setting]:
    """Build four main configurations, each single group and each leave-one-out run."""
    proposed = validate_weights(proposed)
    groups = list(proposed)
    settings = [
        Setting("proposed_sqrt", "Đề xuất · √n", "sqrt_dim", proposed),
        Setting("equal_sqrt", "Đồng đều · √n", "sqrt_dim", {group: 1 / len(groups) for group in groups}),
        Setting("proposed_median", "Đề xuất · median", "median", proposed),
        Setting("proposed_raw", "Đề xuất · khoảng cách thô", "raw", proposed),
    ]
    for group in groups:
        settings.append(Setting(f"only_{group}", f"Chỉ {GROUP_LABELS[group]}", "sqrt_dim",
                                {key: float(key == group) for key in groups}))
    for group in groups:
        total = sum(value for key, value in proposed.items() if key != group)
        if total <= 0:
            raise ValueError("Cần trọng số dương ở ít nhất hai nhóm để chạy ablation.")
        weights = {key: value / total if key != group else 0.0 for key, value in proposed.items()}
        settings.append(Setting(f"without_{group}", f"Bỏ {GROUP_LABELS[group]}", "sqrt_dim", weights))
    return settings


def transform(
    image: ByteImage, kind: str, options: dict[str, Any], seed: int,
) -> tuple[ByteImage, float | None]:
    """Apply one reproducible perturbation and return its parameter."""
    rng = np.random.default_rng(seed)
    h, w = image.shape[:2]
    if kind == "flip":
        return cv2.flip(image, 1), None
    if kind in ("brighten", "darken", "noise"):
        pixels = image.astype(np.float32)
        if kind == "noise":
            amount = options["noise_sigma"]
            pixels += rng.normal(0, amount, image.shape).astype(np.float32)
        else:
            amount = options["brightness_fraction"] * (1 if kind == "brighten" else -1)
            pixels *= 1 + amount
        return np.clip(np.rint(pixels), 0, 255).astype(np.uint8), amount
    if kind == "crop":
        fraction = float(rng.uniform(*options["crop_retention"]))
        crop_h, crop_w = max(1, round(h * fraction)), max(1, round(w * fraction))
        y, x = (h - crop_h) // 2, (w - crop_w) // 2
        return cv2.resize(image[y:y + crop_h, x:x + crop_w], (w, h), interpolation=cv2.INTER_LINEAR), fraction
    if kind in ("rotate_pos", "rotate_neg"):
        amount = options["rotation_degrees"] * (1 if kind == "rotate_pos" else -1)
        matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), amount, 1)
        return cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101), amount
    raise ValueError(f"Biến đổi không hợp lệ: {kind}")


def ablation_totals(prepared: PreparedQuery, setting: Setting) -> np.ndarray:
    """Combine the already-computed distances using the requested ablation weights."""
    base = prepared.median_distances if setting.mode == "median" else prepared.distances
    return np.sum([
        (values.raw if setting.mode == "raw" else values.scaled) * setting.weights[group]
        for group, values in base.items()
    ], axis=0)


def source_rank(totals: np.ndarray, ids: np.ndarray, source: int) -> int:
    """Find the source rank with the same image-ID tie-break as retrieval."""
    tied_before = (totals == totals[source]) & (ids < ids[source])
    return 1 + int(np.count_nonzero((totals < totals[source]) | tied_before))


def recovery(ranks: np.ndarray) -> dict[str, float | int]:
    """Measure Top-1, Top-5 and mean reciprocal rank for one known source per query."""
    return {"queries": int(ranks.size), "top1": float(np.mean(ranks == 1)),
            "top5": float(np.mean(ranks <= 5)), "mrr": float(np.mean(1.0 / ranks))}


def timed_query(
    bgr: ByteImage, name: Path, index: NormalizedIndex, config: dict[str, Any],
    detect: LandmarkDetector, *, self_row: int | None = None,
) -> tuple[PreparedQuery, QueryTrace, dict[str, float]]:
    """Time image processing, descriptor extraction, RAM search and their sum."""
    size = config["dataset"]["width"], config["dataset"]["height"]
    started = perf_counter()
    image = prepare_image(bgr, size, detect)
    preprocessed = perf_counter()
    features = extract_query(image, index.geometry_mean, config)
    extracted = perf_counter()
    prepared = prepare_distances(features, index, self_row=self_row)
    trace = rank_query(prepared, name, index, config, distance_scaling="sqrt_dim",
                       exclude_self=self_row is not None)
    end = perf_counter()
    times = {"preprocess_landmarks_ms": (preprocessed - started) * 1000,
             "descriptor_ms": (extracted - preprocessed) * 1000,
             "search_ram_ms": (end - extracted) * 1000,
             "pixel_to_results_ms": (end - started) * 1000}
    return prepared, trace, times


def evaluate_transforms(
    index: NormalizedIndex, config: dict[str, Any], detect: LandmarkDetector,
    sources: np.ndarray, rng: np.random.Generator, settings: list[Setting],
) -> pd.DataFrame:
    """Run each transform on each sampled source and evaluate every setting on the same pixels."""
    results = []
    for row in tqdm(sources, desc="Truy vấn biến đổi", unit="ảnh nguồn"):
        source = index.images[row]
        bgr = decode_image(project_path(source.path))
        for kind, (family, label) in TRANSFORMS.items():
            seed = int(rng.integers(0, 2**32, dtype=np.uint32))
            pixels, parameter = transform(bgr, kind, config["evaluation"], seed)
            prepared, trace, times = timed_query(pixels, Path(f"{kind}_{source.filename}"), index, config, detect)
            ranks = {"rank_" + setting.key: source_rank(ablation_totals(prepared, setting), index.image_ids, row)
                     for setting in settings}
            first = trace.top5[0]
            results.append({
                "source_row": int(row), "source_id": source.image_id, "source": source.filename,
                "transform": kind, "family": family, "label": label, "seed": seed, "parameter": parameter,
                "landmark_ok": trace.landmark_ok, "first": first.filename, "first_d": first.D_total,
                "source_d": float(trace.total_distance[row]), "second_d": trace.top5[1].D_total,
                **ranks, **times,
            })
    return pd.DataFrame(results)


def profile_corpus(index: NormalizedIndex, config: dict[str, Any]) -> np.ndarray:
    """Measure appearance from the indexed portraits in the pipeline's processed pixel space."""
    size = config["dataset"]["width"], config["dataset"]["height"]
    profiles = []
    for row, item in enumerate(index.images):
        image = prepare_image(decode_image(project_path(item.path)), size)
        channels = image.rgb.mean(axis=(0, 1))
        tone = channels / channels.sum() if channels.sum() else np.zeros(3)
        ratio = index.raw_geometry[row, 0] if item.landmark_ok else np.nan
        profiles.append([image.gray.mean() / 255, *tone, ratio, image.gray.std() / 255])
    return np.asarray(profiles, dtype=np.float64)


def appearance_gaps(query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Return mean absolute metric gaps and Euclidean chromaticity gap for one query."""
    delta = np.abs(candidates - query)
    r1 = delta[:, 4]
    return np.array([delta[:, 0].mean(), np.linalg.norm(delta[:, 1:4], axis=1).mean(),
                     r1[np.isfinite(r1)].mean() if np.isfinite(r1).any() else np.nan, delta[:, 5].mean()])


def evaluate_consistency(
    index: NormalizedIndex, config: dict[str, Any], detect: LandmarkDetector,
    sources: np.ndarray, rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare five neighbors and five uniform non-self draws for each original query."""
    profiles = profile_corpus(index, config)
    positions = np.arange(len(index.images))
    per_query = []
    for row in tqdm(sources, desc="Nhất quán nội tại", unit="ảnh"):
        source = index.images[row]
        path = project_path(source.path)
        _, trace, _ = timed_query(decode_image(path), path, index, config, detect, self_row=int(row))
        top = np.searchsorted(index.image_ids, [candidate.image_id for candidate in trace.top5])
        random_rows = rng.choice(positions[positions != row], size=5, replace=False)
        gaps_top = appearance_gaps(profiles[row], profiles[top])
        gaps_random = appearance_gaps(profiles[row], profiles[random_rows])
        for key, top_gap, random_gap in zip(PROFILE_LABELS, gaps_top, gaps_random):
            per_query.append({"source": source.filename, "metric": key, "top5_gap": top_gap,
                              "random_gap": random_gap, "delta": top_gap - random_gap,
                              "top5_ids": ",".join(map(str, index.image_ids[top])),
                              "random_ids": ",".join(map(str, index.image_ids[random_rows]))})
    detail = pd.DataFrame(per_query)
    summary = []
    for key, label in PROFILE_LABELS.items():
        paired = detail.loc[detail["metric"] == key, ["top5_gap", "random_gap", "delta"]].dropna()
        summary.append({"metric": key, "label": label, "queries": len(paired),
                        **{f"{column}_{stat}": float(getattr(paired[column], stat)(**({"ddof": 1} if stat == "std" else {})))
                           for column in paired for stat in ("mean", "std")}})
    return detail, pd.DataFrame(summary)


def rank_preview(trace: QueryTrace) -> str:
    """Serialize the five filenames and their actual total distances."""
    return " | ".join(f"{row.filename} ({row.D_total:.6f})" for row in trace.top5)


def evaluate_qualitative(
    index: NormalizedIndex, config: dict[str, Any], detect: LandmarkDetector,
    pool: np.ndarray, rng: np.random.Generator, out: Path, external: list[Path],
) -> pd.DataFrame:
    """Save ten indexed-query and five outside-query Top-5 grids."""
    inside = config["evaluation"]["qualitative_inside"]
    picks = rng.choice(pool, size=inside, replace=False)
    grid_dir = out / "qualitative"
    grid_dir.mkdir(exist_ok=True)
    rows = []
    for item, source_row in enumerate(picks, 1):
        filename = f"inside_{item:02d}.png"
        path = project_path(index.images[source_row].path)
        _, trace, _ = timed_query(decode_image(path), path, index, config, detect, self_row=int(source_row))
        (grid_dir / filename).write_bytes(figure_png(plot_qualitative(trace, f"Trong CSDL · {path.name}")))
        rows.append({"kind": "inside", "query": path.name, "source": path.name, "transform": None,
                     "source_rank": None, "landmark_ok": trace.landmark_ok,
                     "grid": filename, "top5": rank_preview(trace)})
    for item, path in enumerate(external, 1):
        filename = f"outside_{item:02d}.png"
        _, trace, _ = timed_query(decode_image(path), path, index, config, detect)
        (grid_dir / filename).write_bytes(figure_png(plot_qualitative(trace, "Ngoài chỉ mục · Ảnh độc lập")))
        rows.append({"kind": "external", "query": path.name,
                     "source": None, "transform": None, "source_rank": None,
                     "landmark_ok": trace.landmark_ok, "grid": filename, "top5": rank_preview(trace)})
    return pd.DataFrame(rows)


def select_cases(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Choose clear successes and lowest source ranks, favoring distinct transform families."""
    ranked = frame.assign(margin=frame["second_d"] - frame["source_d"])
    good = ranked.loc[ranked["rank_proposed_sqrt"] == 1].sort_values("margin", ascending=False, kind="stable")
    bad = ranked.loc[ranked["rank_proposed_sqrt"] > 1].sort_values("rank_proposed_sqrt", ascending=False, kind="stable")

    def diverse(records: pd.DataFrame) -> pd.DataFrame:
        first_of_family = records.drop_duplicates("family")
        return pd.concat([first_of_family, records.drop(first_of_family.index)]).head(3)

    return diverse(good), diverse(bad)


def export_cases(
    results: pd.DataFrame, index: NormalizedIndex, config: dict[str, Any],
    detect: LandmarkDetector, output: Path,
) -> pd.DataFrame:
    """Export the selected case images and source versus rank-one distance breakdowns."""
    folder = output / "cases"
    folder.mkdir(exist_ok=True)
    metrics = []
    for status, group in zip(("good", "bad"), select_cases(results)):
        for number, (_, record) in enumerate(group.iterrows(), 1):
            source_row = int(record["source_row"])
            path = project_path(index.images[source_row].path)
            pixels, _ = transform(decode_image(path), record["transform"], config["evaluation"], int(record["seed"]))
            filename = f"{status}_{number:02d}.png"
            _, trace, _ = timed_query(pixels, Path(filename), index, config, detect)
            first = trace.top5[0]
            actual_rank = source_rank(trace.total_distance, index.image_ids, source_row)
            title = f"{'Ca tốt' if status == 'good' else 'Ca xấu'} · {record['label']} · ảnh nguồn hạng {actual_rank}"
            source_panel = source_row if actual_rank > len(trace.top5) else None
            (folder / filename).write_bytes(figure_png(plot_qualitative(trace, title, source_row=source_panel)))
            for role, image_id in (("source", int(index.image_ids[source_row])), ("top1", first.image_id)):
                position = int(np.searchsorted(index.image_ids, image_id))
                details = trace.breakdown(image_id)
                metrics.append({
                    "case": filename, "status": status, "role": role, "transform": record["transform"],
                    "source": path.name, "source_rank": actual_rank, "image": index.images[position].filename,
                    "landmark_ok": trace.landmark_ok, "D_total": float(trace.total_distance[position]),
                    **{f"D_{detail.group}": detail.scaled for detail in details},
                    **{f"weighted_{detail.group}": detail.weighted for detail in details},
                })
    return pd.DataFrame(metrics)


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Save a spreadsheet-readable UTF-8 CSV."""
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def run_eval(config: dict[str, Any], output: Path) -> None:
    """Run all evaluation tasks and save the tables and figures."""
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with FeatureDB() as db:
        index = load_index(db, config["database"]["batch_size"])
        load_ms = (perf_counter() - started) * 1000
        db_stats = db.stats()
        disk_bytes = db.tablespace_disk_bytes()
    options = config["evaluation"]
    external = [project_path(path) for path in options["external_images"]]
    if len(external) != options["qualitative_outside"]:
        raise ValueError(f"evaluation.external_images cần có đúng {options['qualitative_outside']} đường dẫn.")
    known_images = {sha256(project_path(image.path).read_bytes()).digest() for image in index.images}
    for path in external:
        digest = sha256(path.read_bytes()).digest()
        if digest in known_images:
            raise ValueError(f"Ảnh truy vấn ngoài bị trùng với ảnh trong CSDL hoặc trong danh sách: {path.name}.")
        known_images.add(digest)
        decode_image(path)
    n = len(index.images)
    if n < 6:
        raise ValueError("Cần ít nhất 6 ảnh trong chỉ mục để đánh giá.")
    streams = [np.random.default_rng(seed) for seed in np.random.SeedSequence(config["seed"]).spawn(4)]
    sampler, transform_rng, consistency_rng, qualitative_rng = streams
    sources = sampler.choice(n, size=options["sample_count"], replace=False)
    pool = np.setdiff1d(np.arange(n), sources)
    settings = settings_for(config["similarity"]["weights"])
    with open_landmark_detector(project_path(config["paths"]["model_file"]), config["landmarks"]) as detect:
        results = evaluate_transforms(index, config, detect, sources, transform_rng, settings)
        write_csv(results, output / "transformed_queries.csv")
        detail, consistency = evaluate_consistency(index, config, detect, sources, consistency_rng)
        write_csv(detail, output / "consistency_per_query.csv")
        write_csv(consistency, output / "consistency.csv")
        qualitative = evaluate_qualitative(index, config, detect, pool, qualitative_rng, output, external)
        write_csv(qualitative, output / "qualitative.csv")
        write_csv(export_cases(results, index, config, detect, output), output / "cases.csv")

    rank_column = "rank_proposed_sqrt"
    by_condition = pd.DataFrame([
        {"condition": code, "label": label, **recovery(results.loc[results["transform"] == code, rank_column].to_numpy())}
        for code, (_, label) in TRANSFORMS.items()
    ])
    overall = {"condition": "all", "label": "Tổng", **recovery(results[rank_column].to_numpy())}
    write_csv(pd.concat([pd.DataFrame([overall]), by_condition], ignore_index=True), output / "transform_metrics.csv")
    by_family = pd.DataFrame([
        {"family": code, "label": label, **recovery(results.loc[results["family"] == code, rank_column].to_numpy())}
        for code, label in FAMILIES.items()
    ])
    write_csv(by_family, output / "transform_family_metrics.csv")
    ablation = pd.DataFrame([
        {"setting": setting.key, "label": setting.label, "scale": setting.mode,
         **setting.weights, **recovery(results["rank_" + setting.key].to_numpy())}
        for setting in settings
    ])
    write_csv(ablation, output / "ablation.csv")
    (output / "transform_metrics.png").write_bytes(figure_png(plot_transform_metrics(by_condition)))
    (output / "ablation.png").write_bytes(figure_png(plot_ablation(ablation)))
    timings = {column: {"mean": float(results[column].mean()), "p50": float(results[column].median()),
                        "p95": float(results[column].quantile(0.95))}
               for column in results if column.endswith("_ms")}
    performance = {"seed": config["seed"], "configuration": options, "indexed_images": n,
                   "unique_sources": len(sources), "transformed_queries": len(results),
                   "landmark_ok": int(results["landmark_ok"].sum()), "index_load_ms": load_ms,
                   "timings_ms": timings, "db_estimated_data_index_bytes": db_stats["allocated_bytes"],
                   "db_tablespace_disk_bytes": disk_bytes, "python": platform.python_version(),
                   "system": platform.platform(), "processor": platform.processor()}
    (output / "performance.json").write_text(json.dumps(performance, indent=2, ensure_ascii=False), encoding="utf-8")
    print(pd.DataFrame([overall]).to_string(index=False))
    print(f"Đã xuất báo cáo tại {output}")


def main() -> int:
    """Evaluate the existing normalized index using the configured data and seed."""
    config = load_config()
    try:
        run_eval(config, project_path(config["paths"]["evaluation_dir"]))
    except (mysql.connector.Error, OSError, ValueError, RuntimeError, ImportError, cv2.error) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
