"""Vietnamese plots for source recovery, ablation and qualitative results."""

from matplotlib.figure import Figure
import cv2
import numpy as np
import pandas as pd

from src.config import project_path
from src.explain import QueryTrace
from src.preprocess import decode_image
from src.viz.intermediate import result_rgb

_METRICS = (("top1", "Top-1"), ("top5", "Top-5"), ("mrr", "MRR"))
_COLORS = ("#2563a6", "#22836e", "#d9792a")


def plot_transform_metrics(frame: pd.DataFrame) -> Figure:
    """Compare recovery for each transformation condition."""
    figure = Figure(figsize=(11.8, 4.6), layout="constrained")
    axis = figure.subplots()
    positions = np.arange(len(frame))
    for i, ((key, label), color) in enumerate(zip(_METRICS, _COLORS)):
        axis.bar(positions + (i - 1) * 0.25, frame[key] * 100, width=0.25, label=label, color=color)
    axis.set_xticks(positions, frame["label"], rotation=15, ha="right")
    axis.set(title="Tìm lại ảnh nguồn theo điều kiện biến đổi", xlabel="Điều kiện biến đổi",
             ylabel="Điểm × 100", ylim=(0, 105))
    axis.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.01))
    return figure


def plot_ablation(frame: pd.DataFrame) -> Figure:
    """Compare the main and ablation settings on identical queries."""
    figure = Figure(figsize=(10.5, 8), layout="constrained")
    axis = figure.subplots()
    positions = np.arange(len(frame))
    for i, ((key, label), color) in enumerate(zip(_METRICS, _COLORS)):
        axis.barh(positions + (i - 1) * 0.24, frame[key] * 100, height=0.24, label=label, color=color)
    axis.set_yticks(positions, frame["label"])
    axis.invert_yaxis()
    axis.set(title="So sánh cấu hình và đóng góp của bốn nhóm", xlabel="Điểm × 100",
             ylabel="Cấu hình", xlim=(0, 105))
    axis.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    return figure


def plot_qualitative(trace: QueryTrace, title: str, *, source_row: int | None = None) -> Figure:
    """Show the query and actual Top-5, with an optional known source for comparison."""
    panels = [(trace.image.rgb, "Ảnh truy vấn")]
    for result in trace.top5:
        panels.append((result_rgb(trace, result),
                       f"#{result.rank} · {result.filename}\n$D_{{\\mathrm{{total}}}} = {result.D_total:.4f}$"))
    if source_row is not None:
        source = trace.index.images[source_row]
        rgb = cv2.cvtColor(decode_image(project_path(source.path)), cv2.COLOR_BGR2RGB)
        panels.append((rgb, f"Ảnh nguồn · {source.filename}\n$D_{{\\mathrm{{total}}}} = {trace.total_distance[source_row]:.4f}$"))
    figure = Figure(figsize=(2.12 * len(panels), 3.3), layout="constrained")
    figure.suptitle(title, fontfamily="DejaVu Sans", fontweight="bold")
    for axis, (image, label) in zip(figure.subplots(1, len(panels), squeeze=False).flat, panels):
        axis.imshow(image)
        axis.set_title(label, fontsize=10)
        axis.set_axis_off()
    return figure
