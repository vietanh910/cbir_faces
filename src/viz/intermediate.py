"""Render and export the five query steps from a single QueryTrace."""

from dataclasses import asdict
from io import BytesIO
import json
from pathlib import Path

import cv2
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from src.config import project_path
from src.explain import GROUP_LABELS, QueryTrace, RankingRow, distance_table, similarity_comment
from src.features.geometry import RATIO_NAMES
from src.preprocess import decode_image
from src.viz.geometry_check import draw_geometry

GROUP_COLORS = ["#2563a6", "#d9792a", "#22836e", "#8656a4"]
_GEOMETRY_FORMULAS = (("W_f", "H_f"), ("D_eyes", "W_f"), ("W_m", "W_f"), ("H_n", "H_f"), ("A_eyes", "A_f"))
_MEASUREMENTS = ("W_f", "H_f", "D_eyes", "W_m", "H_n", "A_eyes", "A_f")


def _figure(title: str, width: float, height: float) -> Figure:
    figure = Figure(figsize=(width, height), layout="constrained")
    figure.suptitle(title, fontfamily="DejaVu Sans", fontweight="bold")
    return figure


def result_rgb(trace: QueryTrace, candidate: RankingRow) -> np.ndarray:
    """Read a result image from the path of its aligned corpus row."""
    row = int(np.searchsorted(trace.index.image_ids, candidate.image_id))
    return cv2.cvtColor(decode_image(project_path(trace.index.images[row].path)), cv2.COLOR_BGR2RGB)


def measurements_table(trace: QueryTrace) -> pd.DataFrame:
    """List the measurements actually used for the query geometry."""
    values = {} if trace.geometry is None else trace.geometry.measurements
    return pd.DataFrame([
        {"Đại lượng": name, "Giá trị": values.get(name), "Đơn vị": "px²" if name.startswith("A_") else "px",
         "landmark_ok": int(trace.landmark_ok)}
        for name in _MEASUREMENTS
    ])


def plot_preprocess(trace: QueryTrace) -> Figure:
    """Show the original image, resized image and measured landmark overlay."""
    figure = _figure("Tiền xử lý và điểm mốc", 10, 4)
    for axis, (title, image) in zip(figure.subplots(1, 3), (
        ("Ảnh gốc", trace.image.original_rgb),
        (f"Ảnh tiền xử lý · {trace.image.rgb.shape[1]} × {trace.image.rgb.shape[0]}", trace.image.rgb),
        (f"Đo hình học · landmark_ok={int(trace.landmark_ok)}", trace.image.rgb),
    )):
        if title.startswith("Đo") and trace.geometry is not None and trace.image.landmarks is not None:
            image = cv2.cvtColor(draw_geometry(image, trace.image.landmarks, trace.geometry), cv2.COLOR_BGR2RGB)
        axis.imshow(image)
        axis.set_title(title)
        axis.set_axis_off()
    return figure


def color_table(trace: QueryTrace) -> pd.DataFrame:
    """Show the raw RGB/HSV bins and each channel’s probability sum."""
    rgb_bins, hsv_bins = trace.feature_details.color_bins
    rgb, hsv = np.split(trace.raw_vectors["color"], [3 * rgb_bins])
    channels = list(zip("RGB", rgb.reshape(3, rgb_bins))) + list(zip("HSV", hsv.reshape(3, hsv_bins)))
    values = {name: pd.Series(hist) for name, hist in channels}
    frame = pd.DataFrame(values)
    frame.insert(0, "Bin", frame.index.astype(str))
    frame.loc[len(frame)] = {"Bin": "Tổng", **{name: float(hist.sum(dtype=np.float64)) for name, hist in channels}}
    return frame


def plot_color(trace: QueryTrace) -> Figure:
    """Plot six histograms using the values stored in the raw color vector."""
    figure = _figure("Histogram màu RGB và HSV", 10.5, 5.6)
    frame = color_table(trace).iloc[:-1]
    colors = ["#b74745", "#298153", "#356bb7", "#8557a3", "#ce7a29", "#506277"]
    for axis, (channel, color) in zip(figure.subplots(2, 3).flat, zip("RGBHSV", colors)):
        values = frame[channel].dropna().to_numpy()
        axis.bar(np.arange(len(values)), values, color=color, label=f"Kênh {channel}")
        axis.set(xlabel="Chỉ số bin", ylabel="Tỷ lệ pixel")
        axis.legend(loc="upper right", fontsize="small")
    return figure


def texture_tables(trace: QueryTrace) -> tuple[pd.DataFrame, pd.DataFrame]:
    """List LBP bins by cell and the 24 Gabor statistics."""
    texture = trace.feature_details.texture
    lbp = pd.DataFrame(texture.lbp_histograms.T, columns=[
        f"Ô {row + 1},{col + 1}" for row in range(texture.grid[0]) for col in range(texture.grid[1])
    ])
    lbp.insert(0, "Bin", np.arange(len(lbp)))
    gabor = pd.DataFrame(texture.gabor_statistics, columns=["Trung bình", "Độ lệch chuẩn", "Năng lượng"])
    gabor.insert(0, "Tần số", [frequency for _, frequency in texture.gabor_filters])
    gabor.insert(0, "Góc (°)", [angle for angle, _ in texture.gabor_filters])
    return lbp, gabor


def plot_texture(trace: QueryTrace) -> Figure:
    """Show the LBP map, cell histograms and eight captured Gabor responses."""
    texture = trace.feature_details.texture
    cell_count = len(texture.lbp_histograms)
    figure = _figure("Đặc trưng kết cấu · LBP và Gabor", 12, 8)
    grid = figure.add_gridspec(3, 1)
    top = grid[0].subgridspec(1, cell_count + 1)
    axis = figure.add_subplot(top[0])
    axis.imshow(texture.lbp_codes, cmap="viridis", vmin=0, vmax=texture.lbp_histograms.shape[1] - 1)
    axis.set_title("Ảnh mã LBP")
    axis.set_axis_off()
    for cell, hist in enumerate(texture.lbp_histograms):
        axis = figure.add_subplot(top[cell + 1])
        row, col = divmod(cell, texture.grid[1])
        axis.bar(np.arange(len(hist)), hist, color=GROUP_COLORS[1])
        axis.set(title=f"Ô {row + 1},{col + 1}", xlabel="Bin LBP", ylabel="Tỷ lệ")
    lower = grid[1:].subgridspec(2, (len(texture.gabor_filters) + 1) // 2)
    limit = max(float(np.abs(texture.gabor_responses).max()), np.finfo(np.float32).eps)
    image_axes = []
    for idx, ((angle, frequency), response) in enumerate(zip(texture.gabor_filters, texture.gabor_responses)):
        axis = figure.add_subplot(lower[idx])
        plot = axis.imshow(response, cmap="RdBu_r", vmin=-limit, vmax=limit)
        axis.set_title(f"Gabor {angle:g}° · tần số {frequency:g}")
        axis.set_axis_off()
        image_axes.append(axis)
    figure.colorbar(plot, ax=image_axes, shrink=0.7, label="Đáp ứng thực")
    return figure


def plot_shape(trace: QueryTrace) -> Figure:
    """Show grayscale, actual Sobel magnitude, Edge Histogram heatmaps and HOG."""
    shape = trace.feature_details.shape
    bins = shape.edges.shape[2]
    figure = _figure("Đặc trưng hình dạng · Sobel, histogram cạnh và HOG", 11, 8)
    grid = figure.add_gridspec(3, 1)
    top = grid[0].subgridspec(1, 3)
    for i, (name, values) in enumerate((("Ảnh xám", trace.image.gray), ("Biên độ Sobel", shape.magnitude),
                                        ("Minh họa HOG", shape.hog_image))):
        axis = figure.add_subplot(top[i])
        axis.imshow(values, cmap="gray")
        axis.set_title(name)
        axis.set_axis_off()
    maps = grid[1:].subgridspec(2, (bins + 1) // 2)
    axes = []
    for i in range(bins):
        axis = figure.add_subplot(maps[i])
        heatmap = axis.imshow(shape.edges[:, :, i], cmap="Blues", vmin=0, vmax=1)
        axis.set(title=f"Hướng {180 * i / bins:g}°", xlabel="Cột lưới", ylabel="Hàng lưới")
        axis.set_xticks(range(shape.edges.shape[1]))
        axis.set_yticks(range(shape.edges.shape[0]))
        axes.append(axis)
    figure.colorbar(heatmap, ax=axes, shrink=0.82, label="Tỷ lệ biên độ trong ô")
    return figure


def geometry_table(trace: QueryTrace) -> pd.DataFrame:
    """Show R1–R5 before and after Min-Max for the query and its Top-5."""
    samples = [("Truy vấn", None, trace.raw_vectors["geometry"], trace.normalized_vectors["geometry"])]
    for candidate in trace.top5:
        row = int(np.searchsorted(trace.index.image_ids, candidate.image_id))
        samples.append((candidate.filename, candidate.rank, trace.index.raw_geometry[row],
                        trace.index.matrices["geometry"][row]))
    rows = []
    for name, rank, raw, norm in samples:
        for i, (ratio, (numerator, denominator)) in enumerate(zip(RATIO_NAMES, _GEOMETRY_FORMULAS)):
            formula = f"{numerator}/{denominator}"
            if rank is None:
                if trace.geometry is None:
                    formula = f"{formula} · trung bình CSDL"
                else:
                    values = trace.geometry.measurements
                    formula += f" = {values[numerator]:.3f}/{values[denominator]:.3f} = {raw[i]:.6f}"
            rows.append({"Ảnh": name, "Hạng": rank, "Tỷ lệ": ratio, "Công thức": formula,
                         "Trước Min-Max": float(raw[i]), "Sau Min-Max": float(norm[i])})
    return pd.DataFrame(rows)


def plot_geometry(trace: QueryTrace) -> Figure:
    """Compare facial ratios of the query and Top-5 before and after Min-Max."""
    figure = _figure("R1–R5 của truy vấn và Top-5", 10.5, 4.5)
    table = geometry_table(trace)
    for axis, column in zip(figure.subplots(1, 2), ("Trước Min-Max", "Sau Min-Max")):
        for name, frame in table.groupby("Ảnh", sort=False):
            axis.plot(frame["Tỷ lệ"], frame[column], marker="o", label=name)
        axis.set(title=column, xlabel="Tỷ lệ hình học", ylabel="Giá trị")
        axis.legend(fontsize="small", ncols=2)
    return figure


def vector_summary(trace: QueryTrace) -> pd.DataFrame:
    """Show each group's dimensions, clipping count and whole-vector statistics."""
    rows = []
    for group, raw in trace.raw_vectors.items():
        normalized = trace.normalized_vectors[group]
        rows.append({
            "Nhóm": group, "Số chiều": raw.size, "Số chiều bị clip": trace.clipped_dimensions[group],
            "Min thô": float(raw.min()), "Max thô": float(raw.max()), "Mean thô": float(raw.mean(dtype=np.float64)),
            "Min chuẩn hóa": float(normalized.min()), "Max chuẩn hóa": float(normalized.max()),
            "Mean chuẩn hóa": float(normalized.mean(dtype=np.float64)),
        })
    return pd.DataFrame(rows)


def vector_preview(trace: QueryTrace) -> pd.DataFrame:
    """List the first ten fitted and observed values in each feature group."""
    return pd.DataFrame([
        {"Nhóm": group, "Chiều": j, "Min": float(trace.index.stats[group].minimum[j]),
         "Max": float(trace.index.stats[group].maximum[j]), "Giá trị thô": float(raw[j]),
         "Sau Min-Max": float(trace.normalized_vectors[group][j])}
        for group, raw in trace.raw_vectors.items() for j in range(min(10, raw.size))
    ])


def plot_vectors(trace: QueryTrace) -> Figure:
    """Compare query vector values before and after Min-Max."""
    figure = _figure("Vector truy vấn trước và sau Min-Max", 12, 9)
    axes = figure.subplots(len(trace.raw_vectors), 2, squeeze=False)
    for row, (group, raw) in enumerate(trace.raw_vectors.items()):
        for col, (label, values) in enumerate((("Thô", raw), ("Chuẩn hóa", trace.normalized_vectors[group]))):
            axis = axes[row, col]
            axis.plot(values, linewidth=0.9, color=GROUP_COLORS[row], label=label)
            axis.set(title=GROUP_LABELS[group].capitalize(), xlabel="Chỉ số chiều", ylabel="Giá trị")
            axis.legend(loc="upper right", fontsize="small")
    return figure


def plot_distribution(trace: QueryTrace) -> Figure:
    """Mark the ranked five on the distribution of all corpus totals."""
    count = len(trace.total_distance)
    figure = _figure(f"Phân bố khoảng cách trên {count} ảnh", 9.5, 4)
    axis = figure.subplots()
    axis.hist(trace.total_distance, bins="auto", color="#accce4", edgecolor="#f8fbfd", label="Toàn bộ CSDL")
    for result, color in zip(trace.top5, [*GROUP_COLORS, "#a74555"]):
        axis.axvline(result.D_total, color=color, linewidth=1.5, alpha=0.9,
                     label=f"#{result.rank} · {result.filename}")
    axis.set(xlabel=r"Khoảng cách tổng hợp $D_{\mathrm{total}}$", ylabel="Số ảnh")
    axis.legend(fontsize="small", ncols=2)
    return figure


def ranking_table(trace: QueryTrace) -> pd.DataFrame:
    """Return the original Top-10 values and remarks from group distances."""
    return pd.DataFrame([{**asdict(row), "Nhận xét": similarity_comment(row)} for row in trace.top10])


def plot_top5(trace: QueryTrace) -> Figure:
    """Present ranked result portraits with their calculated metrics."""
    figure = _figure("Năm ảnh tương đồng nhất", 12, 3.6)
    figure.get_layout_engine().set(h_pad=0.10)
    for axis, result in zip(figure.subplots(1, max(1, len(trace.top5)), squeeze=False).flat, trace.top5):
        try:
            axis.imshow(result_rgb(trace, result))
        except (OSError, ValueError):
            axis.text(0.5, 0.5, "Ảnh không đọc được", ha="center", va="center", transform=axis.transAxes)
        axis.set_title(f"#{result.rank} · {result.filename}\n$D_{{\\mathrm{{total}}}} = {result.D_total:.5f}$\nTương đồng = {result.similarity:.5f}")
        axis.set_axis_off()
    return figure


def plot_contributions(trace: QueryTrace) -> Figure:
    """Plot stacked contributions read from the exact score breakdown."""
    figure = _figure(r"Đóng góp có trọng số của bốn nhóm vào $D_{\mathrm{total}}$", 9, 4.5)
    axis = figure.subplots()
    labels = [f"#{candidate.rank} · {candidate.filename}" for candidate in trace.top5]
    rows = [trace.breakdown(candidate.image_id) for candidate in trace.top5]
    bottom = np.zeros(len(rows))
    for i, label in enumerate(GROUP_LABELS.values()):
        values = np.array([row[i].weighted for row in rows])
        axis.bar(labels, values, bottom=bottom, color=GROUP_COLORS[i], label=label.capitalize())
        bottom += values
    axis.set(xlabel="Ảnh trong Top-5", ylabel=r"Đóng góp vào $D_{\mathrm{total}}$")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncols=4, fontsize="small")
    return figure


def figure_png(figure: Figure) -> bytes:
    """Encode a plotted figure as PNG with the same layout used in the UI."""
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=125)
    return buffer.getvalue()


def _trace_json(trace: QueryTrace, path: Path) -> None:
    """Write a self-contained scoring trace with full-precision corpus vectors."""
    geometry = trace.geometry
    payload = {
        "query_path": str(trace.image_path), "query_image_id": trace.query_image_id,
        "landmark_ok": trace.landmark_ok, "exclude_self": trace.exclude_self,
        "landmarks": None if trace.image.landmarks is None else trace.image.landmarks.tolist(),
        "measurements": None if geometry is None else geometry.measurements,
        "weights": trace.weights, "distance_scaling": trace.distance_scaling,
        "clipped_dimensions": trace.clipped_dimensions,
        "image_ids": trace.index.image_ids.tolist(),
        "filenames": [image.filename for image in trace.index.images],
        "query_raw": {group: values.tolist() for group, values in trace.raw_vectors.items()},
        "query_normalized": {group: values.tolist() for group, values in trace.normalized_vectors.items()},
        "database_normalized": {group: values.tolist() for group, values in trace.index.matrices.items()},
        "min_max": {group: {"min": limits.minimum.tolist(), "max": limits.maximum.tolist()}
                    for group, limits in trace.index.stats.items()},
        "groups": {
            group: {"dim": row.dim, "sum_squared": row.sum_squared.tolist(), "raw": row.raw.tolist(),
                    "sqrt_dim": row.sqrt_dim.tolist(), "scaled": row.scaled.tolist(),
                    "divisor": row.divisor, "weighted": row.weighted.tolist()}
            for group, row in trace.distances.items()
        },
        "D_total": trace.total_distance.tolist(),
        "top10": [asdict(candidate) for candidate in trace.top10],
        "top5": [asdict(candidate) for candidate in trace.top5],
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def export_all(trace: QueryTrace, out_dir: Path) -> list[Path]:
    """Write the 17 artifacts in the 12 numbered steps and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "01_preprocess_landmarks.png": plot_preprocess, "02_color.png": plot_color, "03_texture.png": plot_texture,
        "04_shape.png": plot_shape, "05_geometry.png": plot_geometry, "06_vectors_before_after.png": plot_vectors,
        "08_distance_distribution.png": plot_distribution, "10_top5.png": plot_top5,
        "11_contribution_bar.png": plot_contributions,
    }
    names = list(figures)
    for name, render in figures.items():
        (out_dir / name).write_bytes(figure_png(render(trace)))
    lbp, gabor = texture_tables(trace)
    texture = pd.concat([lbp.assign(Đặc_trưng="LBP"), gabor.assign(Đặc_trưng="Gabor")], ignore_index=True)
    details = [distance_table(trace, result) for result in trace.top5]
    tables = {
        "01_measurements.csv": measurements_table(trace), "02_color_values.csv": color_table(trace),
        "03_texture_values.csv": texture, "05_geometry.csv": geometry_table(trace),
        "07_distance_breakdown.csv": pd.concat(details, ignore_index=True) if details else pd.DataFrame(),
        "09_ranking_top10.csv": ranking_table(trace),
    }
    for name, table in tables.items():
        table.to_csv(out_dir / name, index=False, encoding="utf-8-sig")
    names.extend(tables)
    summary = {"groups": vector_summary(trace).to_dict("records"), "preview": vector_preview(trace).to_dict("records")}
    (out_dir / "06_feature_vector_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    _trace_json(trace, out_dir / "12_trace.json")
    return [out_dir / name for name in sorted([*names, "06_feature_vector_summary.json", "12_trace.json"])]
