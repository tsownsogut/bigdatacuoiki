"""
Phần I: Vector Embedding, Cosine Similarity và Trực quan hóa PCA 2D/3D
Học phần: Phân tích dữ liệu tài chính quy mô lớn
Thành viên thực hiện: Nguyễn Thị An

Script hỗ trợ 2 chế độ:
  1. 'taubyte' (mặc định nếu có file taubyte_vectors.json): Sử dụng chính xác các vector 384 chiều
     trích xuất từ công cụ trực tuyến https://taubyte.com/tools/embedder (model all-MiniLM-L6-v2).
  2. 'local': Tính trực tiếp vector bằng thư viện sentence-transformers (model all-MiniLM-L6-v2),
     cho phép tùy biến danh sách tên bất kỳ.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances

# Cấu hình font hiển thị tiếng Việt chuẩn trên Windows/Linux
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Times New Roman"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_TAUBYTE_JSON = BASE_DIR / "taubyte_vectors.json"
OUTPUT_DIR = BASE_DIR / "outputs"

DEFAULT_TARGET_NAME = "Nguyễn Thị An"
DEFAULT_OTHER_NAMES = [
    "Trần Văn Bình",
    "Lê Minh Sơn",
    "Phạm Hoàng Vũ",
]


def load_embeddings_from_taubyte(json_path: Path, names: list[str]) -> tuple[np.ndarray, dict]:
    """Đọc vector 384 chiều đã trích xuất từ https://taubyte.com/tools/embedder."""
    with json_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    vectors = []
    meta = {}
    for name in names:
        if name not in raw:
            raise KeyError(f"Không tìm thấy '{name}' trong {json_path}")
        entry = raw[name]
        vec = np.array(entry["vector"], dtype=np.float64)
        if vec.shape != (384,):
            raise ValueError(f"Vector của '{name}' có kích thước {vec.shape}, kỳ vọng (384,)")
        vectors.append(vec)
        meta[name] = {
            "dimension": int(entry.get("dimension", len(vec))),
            "processing_time": entry.get("processing_time", "N/A"),
            "input_length": int(entry.get("input_length", len(name))),
        }
    return np.vstack(vectors), meta


def compute_embeddings_local(names: list[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> tuple[np.ndarray, dict]:
    """Tính vector embedding trực tiếp bằng sentence-transformers."""
    from sentence_transformers import SentenceTransformer

    try:
        model = SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        model = SentenceTransformer(model_name)

    vectors = model.encode(names, convert_to_numpy=True, normalize_embeddings=True)
    meta = {
        name: {
            "dimension": int(vectors.shape[1]),
            "processing_time": "local",
            "input_length": len(name),
        }
        for name in names
    }
    return vectors.astype(np.float64), meta


def run_analysis(
    target_name: str,
    other_names: list[str],
    mode: str = "taubyte",
    taubyte_json: Path = DEFAULT_TAUBYTE_JSON,
    output_dir: Path = OUTPUT_DIR,
) -> dict:
    """Thực hiện toàn bộ quy trình: Embedding -> Cosine Similarity -> PCA 2D & 3D -> Lưu kết quả & biểu đồ."""
    output_dir.mkdir(parents=True, exist_ok=True)
    names = [target_name] + other_names

    if mode == "taubyte" and taubyte_json.exists():
        embeddings, meta = load_embeddings_from_taubyte(taubyte_json, names)
        source_label = "taubyte.com/tools/embedder (all-MiniLM-L6-v2, 384 dims)"
    else:
        embeddings, meta = compute_embeddings_local(names)
        source_label = "sentence-transformers/all-MiniLM-L6-v2 (384 dims)"

    # 1. Tính ma trận Cosine Similarity (4x4) và Khoảng cách Euclid
    cos_matrix = cosine_similarity(embeddings)
    euc_matrix = euclidean_distances(embeddings)

    cos_df = pd.DataFrame(cos_matrix, index=names, columns=names)
    cos_df.to_csv(output_dir / "cosine_similarity_matrix.csv", encoding="utf-8-sig")

    # 2. Xác định người gần với target_name nhất theo Cosine Similarity
    target_idx = 0
    similarities_to_target = []
    for i, name in enumerate(names):
        if i == target_idx:
            continue
        similarities_to_target.append({
            "name": name,
            "cosine_similarity": float(cos_matrix[target_idx, i]),
            "cosine_distance": float(1.0 - cos_matrix[target_idx, i]),
            "euclidean_distance": float(euc_matrix[target_idx, i]),
        })
    similarities_to_target.sort(key=lambda x: x["cosine_similarity"], reverse=True)
    nearest_person = similarities_to_target[0]

    # 3. Giảm chiều bằng PCA xuống 2D và 3D
    pca_2d = PCA(n_components=2, random_state=42)
    coords_2d = pca_2d.fit_transform(embeddings)

    pca_3d = PCA(n_components=3, random_state=42)
    coords_3d = pca_3d.fit_transform(embeddings)

    pca_df = pd.DataFrame({
        "Name": names,
        "PC1_2D": coords_2d[:, 0],
        "PC2_2D": coords_2d[:, 1],
        "PC1_3D": coords_3d[:, 0],
        "PC2_3D": coords_3d[:, 1],
        "PC3_3D": coords_3d[:, 2],
        "Cosine_Sim_With_Target": cos_matrix[target_idx, :],
    })
    pca_df.to_csv(output_dir / "pca_coordinates.csv", index=False, encoding="utf-8-sig")

    # 4. Vẽ các biểu đồ trực quan (300 DPI)
    plot_cosine_charts(names, cos_matrix, target_name, nearest_person["name"], output_dir / "fig_1_1_cosine_similarity.png")
    plot_pca_2d(names, coords_2d, pca_2d.explained_variance_ratio_, cos_matrix[target_idx, :], target_name, nearest_person["name"], output_dir / "fig_1_2_pca_2d.png")
    plot_pca_3d(names, coords_3d, pca_3d.explained_variance_ratio_, cos_matrix[target_idx, :], target_name, nearest_person["name"], output_dir / "fig_1_3_pca_3d.png")
    plot_pca_combined(
        names,
        coords_2d,
        pca_2d.explained_variance_ratio_,
        coords_3d,
        pca_3d.explained_variance_ratio_,
        cos_matrix[target_idx, :],
        target_name,
        nearest_person["name"],
        output_dir / "fig_1_2_pca_2d_3d.png",
    )
    export_plotly_3d(names, coords_3d, pca_3d.explained_variance_ratio_, cos_matrix[target_idx, :], target_name, nearest_person["name"], output_dir / "pca_3d_interactive.html")

    # 5. Tổng hợp kết quả JSON
    results = {
        "source": source_label,
        "target_name": target_name,
        "names": names,
        "metadata": meta,
        "vector_preview_first_8": {
            name: [round(float(v), 6) for v in embeddings[i, :8]]
            for i, name in enumerate(names)
        },
        "vector_l2_norms": {
            name: round(float(np.linalg.norm(embeddings[i])), 6)
            for i, name in enumerate(names)
        },
        "cosine_similarity_matrix": {
            names[i]: {names[j]: round(float(cos_matrix[i, j]), 6) for j in range(len(names))}
            for i in range(len(names))
        },
        "ranking_relative_to_target": similarities_to_target,
        "nearest_person": nearest_person,
        "pca_2d": {
            "explained_variance_ratio": [round(float(x), 6) for x in pca_2d.explained_variance_ratio_],
            "cumulative_variance": round(float(np.sum(pca_2d.explained_variance_ratio_)), 6),
            "coordinates": {
                names[i]: [round(float(coords_2d[i, 0]), 6), round(float(coords_2d[i, 1]), 6)]
                for i in range(len(names))
            },
        },
        "pca_3d": {
            "explained_variance_ratio": [round(float(x), 6) for x in pca_3d.explained_variance_ratio_],
            "cumulative_variance": round(float(np.sum(pca_3d.explained_variance_ratio_)), 6),
            "coordinates": {
                names[i]: [round(float(coords_3d[i, 0]), 6), round(float(coords_3d[i, 1]), 6), round(float(coords_3d[i, 2]), 6)]
                for i in range(len(names))
            },
        },
    }

    with (output_dir / "analysis_results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return results


def plot_cosine_charts(
    names: list[str],
    cos_matrix: np.ndarray,
    target_name: str,
    nearest_name: str,
    save_path: Path,
) -> None:
    """Vẽ Heatmap ma trận Cosine Similarity (4x4) và biểu đồ cột so sánh với Nguyễn Thị An."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel trái: Heatmap 4x4
    im = ax1.imshow(cos_matrix, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax1.set_xticks(range(len(names)))
    ax1.set_yticks(range(len(names)))
    ax1.set_xticklabels(names, rotation=20, ha="right", fontsize=10)
    ax1.set_yticklabels(names, fontsize=10)
    ax1.set_title("Ma trận Cosine Similarity (4×4)", fontsize=12, fontweight="bold", pad=12)

    for i in range(len(names)):
        for j in range(len(names)):
            val = cos_matrix[i, j]
            text_color = "white" if val > 0.65 else "black"
            weight = "bold" if i == 0 or j == 0 else "normal"
            ax1.text(j, i, f"{val:.4f}", ha="center", va="center", color=text_color, fontsize=10, fontweight=weight)

    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine Similarity", fontsize=10)

    # Panel phải: Bar chart độ tương đồng với target_name
    other_indices = [i for i in range(1, len(names))]
    other_names = [names[i] for i in other_indices]
    other_vals = [cos_matrix[0, i] for i in other_indices]

    # Sắp xếp tăng dần để thanh cao nhất nằm trên cùng trong barh
    order = np.argsort(other_vals)
    sorted_names = [other_names[k] for k in order]
    sorted_vals = [other_vals[k] for k in order]
    colors = ["#1b9e77" if n == nearest_name else "#4c72b0" for n in sorted_names]

    bars = ax2.barh(sorted_names, sorted_vals, color=colors, height=0.52, edgecolor="#222222", linewidth=0.6)
    ax2.set_xlim(0, max(sorted_vals) * 1.25 if max(sorted_vals) > 0 else 1.0)
    ax2.set_xlabel("Cosine Similarity", fontsize=10)
    ax2.set_title(f"Độ tương đồng so với \"{target_name}\"", fontsize=12, fontweight="bold", pad=12)
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bar, val, name in zip(bars, sorted_vals, sorted_names):
        tag = "  (Gần nhất)" if name == nearest_name else ""
        ax2.text(
            val + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}{tag}",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold" if name == nearest_name else "normal",
            color="#0b5345" if name == nearest_name else "#1f2937",
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pca_2d(
    names: list[str],
    coords_2d: np.ndarray,
    var_ratio: np.ndarray,
    cos_with_target: np.ndarray,
    target_name: str,
    nearest_name: str,
    save_path: Path,
) -> None:
    """Trực quan hóa 4 vector tên trên không gian PCA 2 chiều."""
    fig, ax = plt.subplots(figsize=(8.8, 6.2))

    # Vẽ đường nối từ target_name đến 3 người còn lại kèm nhãn Cosine Similarity
    x0, y0 = coords_2d[0]
    for i in range(1, len(names)):
        xi, yi = coords_2d[i]
        is_nearest = names[i] == nearest_name
        ax.plot(
            [x0, xi],
            [y0, yi],
            linestyle="-" if is_nearest else "--",
            linewidth=2.0 if is_nearest else 1.2,
            color="#1b9e77" if is_nearest else "#9ca3af",
            alpha=0.85,
            zorder=1,
        )
        mid_x, mid_y = (x0 + xi) / 2, (y0 + yi) / 2
        # Đẩy nhẹ nhãn cos = 0.5302 xuống dưới để không chạm vào nhãn điểm
        dy_cos = -0.045 if is_nearest else 0.0
        dx_cos = 0.03 if is_nearest else 0.0
        ax.text(
            mid_x + dx_cos,
            mid_y + dy_cos,
            f"cos = {cos_with_target[i]:.4f}",
            fontsize=9,
            color="#0b5345" if is_nearest else "#4b5563",
            fontweight="bold" if is_nearest else "normal",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#d1d5db", alpha=0.92),
            ha="center",
            va="center",
            zorder=2,
        )

    # Vẽ các điểm với vị trí nhãn tránh chồng lấn
    for i, name in enumerate(names):
        xi, yi = coords_2d[i]
        if name == target_name:
            ax.scatter(xi, yi, s=260, marker="*", color="#d62728", edgecolor="black", linewidth=0.9, zorder=4, label=f"{name} (Bản thân)")
            offset = (-18, -34)
        elif name == nearest_name:
            ax.scatter(xi, yi, s=160, marker="o", color="#1b9e77", edgecolor="black", linewidth=0.9, zorder=4, label=f"{name} (Gần nhất)")
            offset = (28, 16)
        else:
            ax.scatter(xi, yi, s=130, marker="s", color="#3b82f6", edgecolor="black", linewidth=0.8, zorder=4, label=name)
            offset = (0, 14 if yi >= y0 else -28)

        ax.annotate(
            f"{name}\n({xi:.3f}, {yi:.3f})",
            xy=(xi, yi),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            fontweight="bold" if name in (target_name, nearest_name) else "normal",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fffbeb" if name == target_name else "white", ec="#9ca3af", alpha=0.92),
            zorder=5,
        )

    ax.axhline(0, color="#d1d5db", linewidth=0.8, zorder=0)
    ax.axvline(0, color="#d1d5db", linewidth=0.8, zorder=0)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.set_xlabel(f"Thành phần chính 1 - PC1 ({var_ratio[0]*100:.2f}% phương sai)", fontsize=10.5)
    ax.set_ylabel(f"Thành phần chính 2 - PC2 ({var_ratio[1]*100:.2f}% phương sai)", fontsize=10.5)
    total_var = np.sum(var_ratio) * 100
    ax.set_title(
        f"Biểu diễn Vector Embedding trên không gian PCA 2D\n(Tổng phương sai giải thích: {total_var:.2f}%)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    # Mở rộng biên nhẹ để nhãn không bị cắt
    x_pad = (coords_2d[:, 0].max() - coords_2d[:, 0].min()) * 0.28 + 0.05
    y_pad = (coords_2d[:, 1].max() - coords_2d[:, 1].min()) * 0.28 + 0.05
    ax.set_xlim(coords_2d[:, 0].min() - x_pad, coords_2d[:, 0].max() + x_pad)
    ax.set_ylim(coords_2d[:, 1].min() - y_pad, coords_2d[:, 1].max() + y_pad)
    ax.legend(loc="best", frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pca_3d(
    names: list[str],
    coords_3d: np.ndarray,
    var_ratio: np.ndarray,
    cos_with_target: np.ndarray,
    target_name: str,
    nearest_name: str,
    save_path: Path,
) -> None:
    """Trực quan hóa 4 vector tên trên không gian PCA 3 chiều."""
    fig = plt.figure(figsize=(9.5, 7.2))
    ax = fig.add_subplot(111, projection="3d")

    z_floor = coords_3d[:, 2].min() - 0.12
    x0, y0, z0 = coords_3d[0]

    for i in range(1, len(names)):
        xi, yi, zi = coords_3d[i]
        is_nearest = names[i] == nearest_name
        ax.plot(
            [x0, xi],
            [y0, yi],
            [z0, zi],
            linestyle="-" if is_nearest else "--",
            linewidth=2.0 if is_nearest else 1.2,
            color="#1b9e77" if is_nearest else "#9ca3af",
            alpha=0.85,
        )

    for i, name in enumerate(names):
        xi, yi, zi = coords_3d[i]
        # Đường chiếu thẳng đứng xuống mặt phẳng đáy giúp dễ định vị độ sâu 3D
        ax.plot([xi, xi], [yi, yi], [z_floor, zi], linestyle=":", color="#9ca3af", linewidth=1.0)
        ax.scatter([xi], [yi], [z_floor], s=30, color="#d1d5db", alpha=0.8)

        if name == target_name:
            ax.scatter([xi], [yi], [zi], s=260, marker="*", color="#d62728", edgecolor="black", linewidth=0.9, label=f"{name} (Bản thân)")
        elif name == nearest_name:
            ax.scatter([xi], [yi], [zi], s=150, marker="o", color="#1b9e77", edgecolor="black", linewidth=0.9, label=f"{name} (Gần nhất)")
        else:
            ax.scatter([xi], [yi], [zi], s=120, marker="s", color="#3b82f6", edgecolor="black", linewidth=0.8, label=name)

        label = f"{name}\n({xi:.2f}, {yi:.2f}, {zi:.2f})"
        if i > 0:
            label += f"\ncos={cos_with_target[i]:.4f}"
        # Căn chỉnh vị trí chữ tránh chạm lề phải của khung hình 3D
        ha_align = "right" if yi > 0.5 else "left"
        dx_lbl = -0.04 if yi > 0.5 else 0.03
        ax.text(xi + dx_lbl, yi, zi + 0.04, label, fontsize=8.8, ha=ha_align, fontweight="bold" if name in (target_name, nearest_name) else "normal")

    ax.set_xlim(coords_3d[:, 0].min() - 0.15, coords_3d[:, 0].max() + 0.15)
    ax.set_ylim(coords_3d[:, 1].min() - 0.15, coords_3d[:, 1].max() + 0.22)
    ax.set_zlim(z_floor, coords_3d[:, 2].max() + 0.18)
    ax.set_xlabel(f"PC1 ({var_ratio[0]*100:.2f}%)", fontsize=10, labelpad=8)
    ax.set_ylabel(f"PC2 ({var_ratio[1]*100:.2f}%)", fontsize=10, labelpad=8)
    ax.set_zlabel(f"PC3 ({var_ratio[2]*100:.2f}%)", fontsize=10, labelpad=8)

    total_var = np.sum(var_ratio) * 100
    ax.set_title(
        f"Biểu diễn Vector Embedding trên không gian PCA 3D\n(Tổng phương sai giải thích: {total_var:.2f}%)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.view_init(elev=22, azim=38)
    ax.legend(loc="upper left", fontsize=8.8)

    fig.subplots_adjust(left=0.14, right=0.92, top=0.88, bottom=0.08)
    plt.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.45)
    plt.close(fig)


def plot_pca_combined(
    names: list[str],
    coords_2d: np.ndarray,
    var_2d: np.ndarray,
    coords_3d: np.ndarray,
    var_3d: np.ndarray,
    cos_with_target: np.ndarray,
    target_name: str,
    nearest_name: str,
    save_path: Path,
) -> None:
    """Ghép PCA 2D (trái) và PCA 3D (phải) thành 1 hình đôi gọn gàng đưa vào báo cáo."""
    fig = plt.figure(figsize=(14.2, 5.8))

    # Panel trái: PCA 2D
    ax1 = fig.add_subplot(1, 2, 1)
    x0, y0 = coords_2d[0]
    for i in range(1, len(names)):
        xi, yi = coords_2d[i]
        is_nearest = names[i] == nearest_name
        ax1.plot(
            [x0, xi],
            [y0, yi],
            linestyle="-" if is_nearest else "--",
            linewidth=2.0 if is_nearest else 1.1,
            color="#1b9e77" if is_nearest else "#9ca3af",
            alpha=0.85,
            zorder=1,
        )
        mid_x, mid_y = (x0 + xi) / 2, (y0 + yi) / 2
        dy_cos = -0.05 if is_nearest else 0.0
        dx_cos = 0.035 if is_nearest else 0.0
        ax1.text(
            mid_x + dx_cos,
            mid_y + dy_cos,
            f"cos={cos_with_target[i]:.4f}",
            fontsize=8.5,
            color="#0b5345" if is_nearest else "#4b5563",
            fontweight="bold" if is_nearest else "normal",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#d1d5db", alpha=0.92),
            ha="center",
            va="center",
            zorder=2,
        )

    for i, name in enumerate(names):
        xi, yi = coords_2d[i]
        if name == target_name:
            ax1.scatter(xi, yi, s=220, marker="*", color="#d62728", edgecolor="black", linewidth=0.9, zorder=4, label=f"{name} (Bản thân)")
            offset = (-12, -30)
        elif name == nearest_name:
            ax1.scatter(xi, yi, s=140, marker="o", color="#1b9e77", edgecolor="black", linewidth=0.9, zorder=4, label=f"{name} (Gần nhất)")
            offset = (26, 15)
        else:
            ax1.scatter(xi, yi, s=115, marker="s", color="#3b82f6", edgecolor="black", linewidth=0.8, zorder=4, label=name)
            offset = (0, 12 if yi >= y0 else -24)

        ax1.annotate(
            f"{name}\n({xi:.2f}, {yi:.2f})",
            xy=(xi, yi),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            fontsize=8.8,
            fontweight="bold" if name in (target_name, nearest_name) else "normal",
            bbox=dict(boxstyle="round,pad=0.2", fc="#fffbeb" if name == target_name else "white", ec="#9ca3af", alpha=0.92),
            zorder=5,
        )

    ax1.axhline(0, color="#d1d5db", linewidth=0.8, zorder=0)
    ax1.axvline(0, color="#d1d5db", linewidth=0.8, zorder=0)
    ax1.grid(True, linestyle=":", alpha=0.55)
    x_pad = (coords_2d[:, 0].max() - coords_2d[:, 0].min()) * 0.28 + 0.05
    y_pad = (coords_2d[:, 1].max() - coords_2d[:, 1].min()) * 0.28 + 0.05
    ax1.set_xlim(coords_2d[:, 0].min() - x_pad, coords_2d[:, 0].max() + x_pad)
    ax1.set_ylim(coords_2d[:, 1].min() - y_pad, coords_2d[:, 1].max() + y_pad)
    ax1.set_xlabel(f"PC1 ({var_2d[0]*100:.2f}%)", fontsize=9.8)
    ax1.set_ylabel(f"PC2 ({var_2d[1]*100:.2f}%)", fontsize=9.8)
    ax1.set_title(f"PCA 2D (Phương sai: {np.sum(var_2d)*100:.2f}%)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True)

    # Panel phải: PCA 3D
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    z_floor = coords_3d[:, 2].min() - 0.12
    x0, y0, z0 = coords_3d[0]
    for i in range(1, len(names)):
        xi, yi, zi = coords_3d[i]
        is_nearest = names[i] == nearest_name
        ax2.plot(
            [x0, xi], [y0, yi], [z0, zi],
            linestyle="-" if is_nearest else "--",
            linewidth=2.0 if is_nearest else 1.1,
            color="#1b9e77" if is_nearest else "#9ca3af",
            alpha=0.85,
        )

    for i, name in enumerate(names):
        xi, yi, zi = coords_3d[i]
        ax2.plot([xi, xi], [yi, yi], [z_floor, zi], linestyle=":", color="#9ca3af", linewidth=0.9)
        ax2.scatter([xi], [yi], [z_floor], s=25, color="#d1d5db", alpha=0.8)
        if name == target_name:
            ax2.scatter([xi], [yi], [zi], s=210, marker="*", color="#d62728", edgecolor="black", linewidth=0.9)
        elif name == nearest_name:
            ax2.scatter([xi], [yi], [zi], s=130, marker="o", color="#1b9e77", edgecolor="black", linewidth=0.9)
        else:
            ax2.scatter([xi], [yi], [zi], s=105, marker="s", color="#3b82f6", edgecolor="black", linewidth=0.8)

        lbl = f"{name}\n({xi:.2f}, {yi:.2f}, {zi:.2f})"
        ha_align = "right" if yi > 0.5 else "left"
        dx_lbl = -0.04 if yi > 0.5 else 0.03
        ax2.text(xi + dx_lbl, yi, zi + 0.04, lbl, fontsize=8.3, ha=ha_align, fontweight="bold" if name in (target_name, nearest_name) else "normal")

    ax2.set_xlim(coords_3d[:, 0].min() - 0.15, coords_3d[:, 0].max() + 0.15)
    ax2.set_ylim(coords_3d[:, 1].min() - 0.15, coords_3d[:, 1].max() + 0.22)
    ax2.set_zlim(z_floor, coords_3d[:, 2].max() + 0.18)
    ax2.set_xlabel(f"PC1 ({var_3d[0]*100:.2f}%)", fontsize=9.2, labelpad=6)
    ax2.set_ylabel(f"PC2 ({var_3d[1]*100:.2f}%)", fontsize=9.2, labelpad=6)
    ax2.set_zlabel(f"PC3 ({var_3d[2]*100:.2f}%)", fontsize=9.2, labelpad=6)
    ax2.set_title(f"PCA 3D (Phương sai: {np.sum(var_3d)*100:.2f}%)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.view_init(elev=22, azim=38)

    fig.subplots_adjust(left=0.05, right=0.96, top=0.90, bottom=0.10, wspace=0.14)
    plt.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def export_plotly_3d(
    names: list[str],
    coords_3d: np.ndarray,
    var_ratio: np.ndarray,
    cos_with_target: np.ndarray,
    target_name: str,
    nearest_name: str,
    save_path: Path,
) -> None:
    """Xuất đồ thị PCA 3D tương tác bằng Plotly (HTML) phục vụ trình bày/demo."""
    fig = go.Figure()
    x0, y0, z0 = coords_3d[0]

    for i in range(1, len(names)):
        xi, yi, zi = coords_3d[i]
        is_nearest = names[i] == nearest_name
        fig.add_trace(
            go.Scatter3d(
                x=[x0, xi],
                y=[y0, yi],
                z=[z0, zi],
                mode="lines",
                line=dict(
                    color="#1b9e77" if is_nearest else "#9ca3af",
                    width=5 if is_nearest else 2,
                    dash="solid" if is_nearest else "dash",
                ),
                name=f"Khoảng cách tới {names[i]} (cos={cos_with_target[i]:.4f})",
                hoverinfo="name",
            )
        )

    colors = []
    sizes = []
    symbols = []
    hover_texts = []
    for i, name in enumerate(names):
        if name == target_name:
            colors.append("#d62728")
            sizes.append(12)
            symbols.append("diamond")
        elif name == nearest_name:
            colors.append("#1b9e77")
            sizes.append(10)
            symbols.append("circle")
        else:
            colors.append("#3b82f6")
            sizes.append(9)
            symbols.append("square")

        hover_texts.append(
            f"<b>{name}</b><br>"
            f"PC1: {coords_3d[i, 0]:.4f}<br>"
            f"PC2: {coords_3d[i, 1]:.4f}<br>"
            f"PC3: {coords_3d[i, 2]:.4f}<br>"
            f"Cosine Similarity với {target_name}: {cos_with_target[i]:.4f}"
        )

    fig.add_trace(
        go.Scatter3d(
            x=coords_3d[:, 0],
            y=coords_3d[:, 1],
            z=coords_3d[:, 2],
            mode="markers+text",
            text=names,
            textposition="top center",
            marker=dict(size=sizes, color=colors, symbol=symbols, line=dict(color="black", width=1)),
            hovertext=hover_texts,
            hoverinfo="text",
            name="Các điểm dữ liệu (Tên)",
        )
    )

    fig.update_layout(
        title=f"Không gian PCA 3D - Embedding Vector (Tổng phương sai: {np.sum(var_ratio)*100:.2f}%)",
        scene=dict(
            xaxis_title=f"PC1 ({var_ratio[0]*100:.2f}%)",
            yaxis_title=f"PC2 ({var_ratio[1]*100:.2f}%)",
            zaxis_title=f"PC3 ({var_ratio[2]*100:.2f}%)",
        ),
        margin=dict(l=0, r=0, b=0, t=50),
    )
    fig.write_html(str(save_path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phân tích Embedding, Cosine Similarity và PCA 2D/3D (Phần I)")
    parser.add_argument("--target", default=DEFAULT_TARGET_NAME, help="Tên của sinh viên thực hiện")
    parser.add_argument("--others", nargs=3, default=DEFAULT_OTHER_NAMES, help="Tên của 3 người khác để so sánh")
    parser.add_argument("--mode", choices=["taubyte", "local"], default="taubyte", help="Nguồn tính embedding")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = run_analysis(args.target, args.others, mode=args.mode)
    print(f"Nguồn embedding: {results['source']}")
    print(f"Người gần '{args.target}' nhất theo Cosine Similarity:")
    print(f"  -> {results['nearest_person']['name']} (Cosine = {results['nearest_person']['cosine_similarity']:.6f})")
    print(f"Đã xuất kết quả & biểu đồ tại: {OUTPUT_DIR}")
