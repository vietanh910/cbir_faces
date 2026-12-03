"""Streamlit interface for portrait retrieval and its five intermediate steps."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import mysql.connector
from matplotlib.figure import Figure
import pandas as pd
import streamlit as st

from src.config import load_config, project_path
from src.database import FeatureDB
from src.explain import GROUP_LABELS, QueryTrace, distance_table, similarity_comment
from src.normalizer import NormalizedIndex, load_index
from src.preprocess import (
    ByteImage, PreprocessedImage, decode_image, decode_image_bytes, open_landmark_detector, prepare_image,
)
from src.similarity import PreparedQuery, prepare_query, rank_query, validate_weights
from src.viz import intermediate as viz

CONFIG = load_config()
CACHE_ENTRIES = CONFIG["presentation"]["cache_entries"]


@st.cache_resource
def corpus(config: dict[str, Any]) -> NormalizedIndex:
    """Load one shared in-memory index for all Streamlit sessions."""
    with FeatureDB() as db:
        return load_index(db, config["database"]["batch_size"])


def pixel_hash(bgr: ByteImage) -> str:
    """Hash the original-size decoded pixels and their shape."""
    digest = sha256(str(bgr.shape).encode("ascii"))
    digest.update(bgr.tobytes())
    return digest.hexdigest()


@st.cache_resource
def corpus_hashes(index_key: int, _index: NormalizedIndex) -> dict[str, int]:
    """Identify exact decoded copies across file names and lossless formats."""
    rows = {}
    for row, image in enumerate(_index.images):
        try:
            digest = pixel_hash(decode_image(project_path(image.path)))
        except (OSError, ValueError):
            continue
        rows.setdefault(digest, row)
    return rows


@st.cache_data(max_entries=CACHE_ENTRIES, show_spinner=False)
def upload_preview(digest: str, size: tuple[int, int], _content: bytes) -> PreprocessedImage:
    """Validate and resize uploaded bytes before search."""
    return prepare_image(decode_image_bytes(_content), size)


@st.cache_data(max_entries=CACHE_ENTRIES, show_spinner=False)
def cached_query(
    digest: str, index_key: int, config: dict[str, Any], self_row: int | None,
    _preview: PreprocessedImage, _index: NormalizedIndex,
) -> PreparedQuery:
    """Cache descriptors and raw distances by image hash, independently of weights."""
    with open_landmark_detector(project_path(config["paths"]["model_file"]), config["landmarks"]) as detect:
        image = replace(_preview, landmarks=detect(_preview.rgb))
    return prepare_query(image, _index, config, self_row=self_row)


def query_archive(trace: QueryTrace) -> bytes:
    """Persist a downloadable snapshot of the exact ranking displayed on screen."""
    folder = project_path(CONFIG["paths"]["queries_dir"]) / f"app-{uuid4().hex}"
    paths = viz.export_all(trace, folder)
    result = BytesIO()
    with ZipFile(result, "w", compression=ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.name)
    return result.getvalue()


def show_table(frame: pd.DataFrame, filename: str | None = None, *, key: str = "") -> None:
    """Show a DataFrame and optionally allow downloading the same values as CSV."""
    st.dataframe(frame, hide_index=True, width="stretch")
    if filename is not None:
        st.download_button("Tải CSV", frame.to_csv(index=False).encode("utf-8-sig"),
                           filename, mime="text/csv", key=f"csv-{key or filename}", on_click="ignore")


def show_plot(figure: Figure, filename: str) -> None:
    """Show a plotted step and make the same PNG available for download."""
    image = viz.figure_png(figure)
    st.image(image, width="stretch")
    st.download_button("Tải PNG", image, filename, mime="image/png",
                       key=f"png-{filename}", on_click="ignore")


def show_top5(trace: QueryTrace) -> None:
    """Present five portraits with their exact scores and short comments."""
    st.subheader("Top-5 ảnh tương đồng")
    if not trace.top5:
        st.info("Không còn ảnh kết quả sau khi loại chính ảnh truy vấn.")
        return
    for column, row in zip(st.columns(len(trace.top5)), trace.top5):
        with column:
            try:
                st.image(viz.result_rgb(trace, row), width="stretch")
            except (OSError, ValueError) as exc:
                st.warning(f"Không đọc được {row.filename}: {exc}")
            st.markdown(f"**#{row.rank} · {row.filename}**")
            st.markdown(f"Tương đồng: **{row.similarity:.6f}**  \n$D_{{\\text{{total}}}} = {row.D_total:.6f}$")
            st.caption(similarity_comment(row))


def markdown_measurements_table(trace: QueryTrace) -> str:
    """Format landmark pixel measurements as a KaTeX Markdown table."""
    lines = [
        r"| Ký hiệu | Đại lượng & Điểm mốc giải phẫu (MediaPipe) | Giá trị đo | Đơn vị |",
        r"| :---: | :--- | :---: | :---: |",
    ]
    meta = [
        (r"W_f", "Khoảng cách ngang giữa 2 điểm biên mặt (điểm 234 – 454)", "W_f", "px"),
        (r"H_f", "Chiều cao khuôn mặt từ đỉnh trán đến cằm (điểm 10 – 152)", "H_f", "px"),
        (r"D_{\text{eyes}}", "Khoảng cách Euclid giữa hai tâm mắt", "D_eyes", "px"),
        (r"W_m", "Độ rộng khóe miệng (điểm 61 – 291)", "W_m", "px"),
        (r"H_n", "Chiều cao mũi từ gốc mũi đến chân mũi (điểm 168 – 2)", "H_n", "px"),
        (r"A_{\text{eyes}}", "Tổng diện tích 2 đa giác viền mắt (Shoelace formula)", "A_eyes", "px²"),
        (r"A_f", "Diện tích đa giác bao quanh viền mặt (face-oval Shoelace)", "A_f", "px²"),
    ]
    values = {} if trace.geometry is None else trace.geometry.measurements
    for symbol, desc, key, unit in meta:
        val = values.get(key)
        val_str = f"{val:.2f}" if val is not None else "N/A"
        lines.append(rf"| ${symbol}$ | {desc} | **{val_str}** | {unit} |")
    return "\n".join(lines)


def markdown_geometry_table(trace: QueryTrace) -> str:
    """Format query facial ratios with math formulas and substitution as a KaTeX table."""
    lines = [
        r"| Tỷ lệ | Định nghĩa toán học | Ý nghĩa giải phẫu | Thế số pixel (ảnh truy vấn) | Giá trị thô | Sau Min-Max |",
        r"| :---: | :---: | :--- | :---: | :---: | :---: |",
    ]
    definitions = [
        (r"R_1", r"\frac{W_f}{H_f}", "Độ rộng mặt / Chiều cao mặt", "W_f", "H_f"),
        (r"R_2", r"\frac{D_{\text{eyes}}}{W_f}", "Khoảng cách 2 tâm mắt / Độ rộng mặt", "D_eyes", "W_f"),
        (r"R_3", r"\frac{W_m}{W_f}", "Độ rộng khóe miệng / Độ rộng mặt", "W_m", "W_f"),
        (r"R_4", r"\frac{H_n}{H_f}", "Chiều cao mũi (gốc mũi đến chân mũi) / Chiều cao mặt", "H_n", "H_f"),
        (r"R_5", r"\frac{A_{\text{eyes}}}{A_f}", "Diện tích 2 mắt / Diện tích viền mặt (Shoelace)", "A_eyes", "A_f"),
    ]
    raw_vec = trace.raw_vectors["geometry"]
    norm_vec = trace.normalized_vectors["geometry"]
    for i, (symbol, formula, desc, num, den) in enumerate(definitions):
        if trace.geometry is not None:
            m = trace.geometry.measurements
            subst = rf"\frac{{{m[num]:.2f}}}{{{m[den]:.2f}}}"
        else:
            subst = r"\text{Trung bình CSDL}"
        lines.append(
            rf"| ${symbol}$ | ${formula}$ | {desc} | ${subst}$ | ${raw_vec[i]:.4f}$ | ${norm_vec[i]:.4f}$ |"
        )
    return "\n".join(lines)


def markdown_distance_table(trace: QueryTrace, candidate: RankingRow) -> str:
    """Format candidate distance breakdown as a rich KaTeX Markdown table."""
    breakdown = trace.breakdown(candidate.image_id)
    scaling_label = r"\frac{D_g}{\sqrt{n_g}}" if trace.distance_scaling == "sqrt_dim" else r"\frac{D_g}{\mathrm{median}(D_g)}"
    lines = [
        r"| Nhóm đặc trưng | $\sum_j (Q_j - I_j)^2$ | Khoảng cách thô $D_g$ | Số chiều $n_g$ | Cân thang $D_{g,\text{norm}} = " + scaling_label + r"$ | Trọng số $w_g$ | Đóng góp $w_g \cdot D_{g,\text{norm}}$ |",
        r"| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in breakdown:
        label = GROUP_LABELS[row.group].capitalize()
        lines.append(
            rf"| **{label}** (`{row.group}`) | ${row.sum_squared:.6f}$ | ${row.raw:.6f}$ | ${row.dim}$ | ${row.scaled:.6f}$ | ${row.weight:.2f}$ | ${row.weighted:.6f}$ |"
        )
    total_w = sum(row.weight for row in breakdown)
    lines.append(
        rf"| **Tổng cộng** | — | — | — | — | $\sum w = {total_w:.2f}$ | **$D_{{\text{{total}}}} = {candidate.D_total:.6f}$** |"
    )
    return "\n".join(lines)


def show_steps(trace: QueryTrace, digest: str) -> None:
    """Render B1–B5 as visible tabs using the same trace and table builders as export."""
    st.subheader("Quy trình truy vấn")
    pre, features, normalization, distance, ranking = st.tabs([
        "B1 · Tiền xử lý", "B2 · Trích đặc trưng", "B3 · Chuẩn hóa",
        "B4 · Tính độ tương đồng", "B5 · Xếp hạng",
    ])
    with pre:
        show_plot(viz.plot_preprocess(trace), "01_preprocess_landmarks.png")
        st.markdown(r"**Bảng số đo pixel từ 468 điểm mốc (MediaPipe Face Landmarker):**")
        st.markdown(markdown_measurements_table(trace))
        show_table(viz.measurements_table(trace), "01_measurements.csv")
    with features:
        color, texture, shape, geometry = st.tabs(["Màu sắc", "Kết cấu", "Hình dạng", "Hình học"])
        with color:
            st.latex(r"F_{\text{color}} = [\mathbf{h}_{\text{RGB}}, \mathbf{h}_{\text{HSV}}] \in \mathbb{R}^{96}, \quad H_i = \frac{n_i}{N}, \quad \sum_{i=1}^{16} H_i = 1")
            show_plot(viz.plot_color(trace), "02_color.png")
            show_table(viz.color_table(trace), "02_color_values.csv")
        with texture:
            st.latex(r"\text{LBP}_{P=8,R=1}(x_c, y_c) = \sum_{p=0}^7 s(g_p - g_c) \cdot 2^p \implies F_{\text{LBP}} \in \mathbb{R}^{236}; \quad E = \frac{1}{N}\sum r^2 \implies F_{\text{Gabor}} \in \mathbb{R}^{24}")
            show_plot(viz.plot_texture(trace), "03_texture.png")
            lbp, gabor = viz.texture_tables(trace)
            st.markdown("**Histogram LBP theo ô**")
            show_table(lbp, "03_lbp_values.csv")
            st.markdown("**Thống kê Gabor theo bộ lọc**")
            show_table(gabor, "03_gabor_values.csv")
        with shape:
            st.latex(r"I_{\text{gray}} = 0.299\,R + 0.587\,G + 0.114\,B, \quad G = \sqrt{G_x^2 + G_y^2}, \quad \theta = \operatorname{arctan2}(G_y, G_x)")
            st.latex(r"F_{\text{shape}} = [F_{\text{EdgeHist}}, F_{\text{HOG}}] \in \mathbb{R}^{1424} \quad (128 + 1296)")
            show_plot(viz.plot_shape(trace), "04_shape.png")
        with geometry:
            st.latex(r"R_1 = \frac{W_f}{H_f}, \quad R_2 = \frac{D_{\text{eyes}}}{W_f}, \quad R_3 = \frac{W_m}{W_f}, \quad R_4 = \frac{H_n}{H_f}, \quad R_5 = \frac{A_{\text{eyes}}}{A_f}")
            st.markdown(r"**Bảng tỷ lệ hình học kèm công thức toán học và thế số pixel:**")
            st.markdown(markdown_geometry_table(trace))
            table = viz.geometry_table(trace)
            show_table(table.loc[table["Hạng"].isna()].drop(columns="Hạng"), "05_query_geometry.csv")
            show_plot(viz.plot_geometry(trace), "05_geometry.png")
            st.download_button("Tải CSV truy vấn và Top-5", table.to_csv(index=False).encode("utf-8-sig"),
                               "05_geometry.csv", mime="text/csv", on_click="ignore")
    with normalization:
        st.latex(r"x' = \begin{cases} 0 & \text{nếu } x_{\max} = x_{\min} \\ \operatorname{clip}\left(\frac{x - x_{\min}}{x_{\max} - x_{\min}}, 0, 1\right) & \text{ngược lại} \end{cases}")
        show_table(viz.vector_summary(trace))
        show_plot(viz.plot_vectors(trace), "06_vectors_before_after.png")
        show_table(viz.vector_preview(trace), "06_vector_preview.csv")
    with distance:
        if trace.distance_scaling == "median":
            st.latex(r"D_g(Q, I) = \sqrt{\sum_{j=1}^{n_g} (Q_j - I_j)^2}, \quad D_{g,\text{norm}} = \frac{D_g}{\operatorname{median}(D_g)}")
        else:
            st.latex(r"D_g(Q, I) = \sqrt{\sum_{j=1}^{n_g} (Q_j - I_j)^2}, \quad D_{g,\text{norm}} = \frac{D_g}{\sqrt{n_g}}")
        st.latex(r"D_{\text{total}} = \sum_{g} w_g \cdot D_{g,\text{norm}} = w_c D_{\text{c,norm}} + w_t D_{\text{t,norm}} + w_s D_{\text{s,norm}} + w_g D_{\text{g,norm}}")
        st.latex(r"\text{Similarity}(Q, I) = \frac{1}{1 + D_{\text{total}}}")
        if trace.top5:
            results = {row.image_id: row for row in trace.top5}

            def label(image_id: int) -> str:
                row = results[image_id]
                return f"Hạng {row.rank} · {row.filename}"

            selected = st.selectbox("Ảnh để xem bảng tính", list(results), format_func=label,
                                    key=f"distance-{digest}")
            candidate = results[selected]
            st.markdown(r"**Bảng tính chi tiết khoảng cách và đóng góp từng nhóm (KaTeX Math):**")
            st.markdown(markdown_distance_table(trace, candidate))
            st.latex(
                rf"D_{{\text{{total}}}} = {candidate.D_total:.6f} \quad \Longrightarrow \quad "
                rf"\text{{Similarity}} = \frac{{1}}{{1 + D_{{\text{{total}}}}}} = \frac{{1}}{{1 + {candidate.D_total:.6f}}} = {candidate.similarity:.6f}"
            )
            show_table(distance_table(trace, candidate), "07_distance_breakdown.csv")
        show_plot(viz.plot_distribution(trace), "08_distance_distribution.png")
    with ranking:
        st.latex(r"\text{Xếp hạng tăng dần theo } D_{\text{total}} \iff \text{giảm dần theo Similarity} = \frac{1}{1 + D_{\text{total}}}")
        show_table(viz.ranking_table(trace), "09_ranking_top10.csv")
        if trace.top5:
            show_plot(viz.plot_top5(trace), "10_top5.png")
            show_plot(viz.plot_contributions(trace), "11_contribution_bar.png")
    st.download_button("Tải toàn bộ kết quả trung gian (.zip)", lambda: query_archive(trace),
                       "ket_qua_truy_van.zip", mime="application/zip", on_click="ignore", type="primary")


def reset_search_settings() -> None:
    """Restore sidebar widgets from config.yaml for this session."""
    options = CONFIG["similarity"]
    for group in GROUP_LABELS:
        st.session_state[f"weight-{group}"] = float(options["weights"][group])
    st.session_state["distance-scaling"] = options["distance_scaling"]
    st.session_state["exclude-self"] = options["exclude_self"]


def main() -> None:
    """Display upload, settings, ranking and downloadable explanations."""
    st.set_page_config(page_title="Tìm kiếm ảnh chân dung", layout="wide")
    st.title("Tìm kiếm ảnh chân dung tương đồng")
    if "distance-scaling" not in st.session_state:
        reset_search_settings()
    with st.sidebar:
        st.header("Cài đặt tìm kiếm")
        weights = {
            group: st.number_input(label.capitalize(), min_value=0.0, max_value=1.0,
                                   step=0.01,
                                   format="%.2f", key=f"weight-{group}")
            for group, label in GROUP_LABELS.items()
        }
        st.caption(f"Tổng trọng số {sum(weights.values()):.6f}")
        st.caption(r"$D_{\text{total}} = \sum_g w_g \cdot D_{g,\text{norm}} = w_c D_{\text{c}} + w_t D_{\text{t}} + w_s D_{\text{s}} + w_g D_{\text{g}}$")
        modes = ("sqrt_dim", "median")
        mode = st.selectbox("Cân thang đo", modes, key="distance-scaling")
        exclude = st.checkbox("Loại chính ảnh truy vấn", key="exclude-self")
        st.button("Khôi phục mặc định", on_click=reset_search_settings, width="stretch")
    try:
        validate_weights(weights)
        valid_weights = True
    except ValueError as exc:
        st.warning(str(exc))
        valid_weights = False

    upload = st.file_uploader("Tải ảnh chân dung", type=["jpg", "jpeg", "png", "webp", "bmp"])
    if upload is None:
        st.session_state.pop("active_digest", None)
        return
    content = upload.getvalue()
    digest = sha256(content).hexdigest()
    size = CONFIG["dataset"]["width"], CONFIG["dataset"]["height"]
    try:
        preview = upload_preview(digest, size, content)
    except (OSError, ValueError) as exc:
        st.error(f"Tệp tải lên không đọc được như ảnh. {exc}")
        return
    original, processed, _ = st.columns([1, 1, 2])
    original.image(preview.original_rgb, caption="Ảnh gốc", width=280)
    processed.image(preview.rgb, caption=f"Ảnh tiền xử lý · {size[0]} × {size[1]}", width=280)
    if st.button("Tìm kiếm", disabled=not valid_weights, type="primary", key="search"):
        st.session_state.active_digest = digest
    if st.session_state.get("active_digest") != digest or not valid_weights:
        return

    try:
        with st.spinner("Đang tìm ảnh tương đồng…"):
            index = corpus(CONFIG)
            index_key = id(index)
            bgr = preview.original_rgb[:, :, ::-1]
            self_row = corpus_hashes(index_key, index).get(pixel_hash(bgr))
            prepared = cached_query(digest, index_key, CONFIG, self_row, preview, index)
            trace = rank_query(prepared, Path(upload.name), index, CONFIG, weights=weights,
                               distance_scaling=mode, exclude_self=exclude)
    except (mysql.connector.Error, OSError, RuntimeError, ValueError, ImportError) as exc:
        st.error(str(exc))
        return
    if not trace.landmark_ok:
        st.warning("Không phát hiện điểm mốc hợp lệ. Hệ thống dùng trung bình hình học của CSDL.")
    if exclude:
        if self_row is None:
            st.info("Không tìm thấy bản trùng pixel trong chỉ mục. Nếu muốn loại ảnh nguồn, hãy tải tệp gốc.")
        else:
            st.caption(f"Đã loại {index.images[self_row].filename} khỏi danh sách xếp hạng.")
    show_top5(trace)
    show_steps(trace, digest)


if __name__ == "__main__":
    main()
