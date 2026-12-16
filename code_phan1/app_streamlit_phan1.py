"""
Ứng dụng Streamlit minh họa Phần I: Vector Embedding, Cosine Similarity và PCA 2D/3D
Thành viên thực hiện: Nguyễn Thị An
Chạy lệnh: streamlit run app_streamlit_phan1.py
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

from embedding_analysis import (
    DEFAULT_OTHER_NAMES,
    DEFAULT_TARGET_NAME,
    DEFAULT_TAUBYTE_JSON,
    compute_embeddings_local,
    load_embeddings_from_taubyte,
)

st.set_page_config(page_title="Phần I - Embedding, Cosine & PCA 2D/3D", layout="wide")

st.title("Phần I: Vector Embedding, Cosine Similarity & Trực quan hóa PCA 2D/3D")
st.caption("Học phần: Phân tích dữ liệu tài chính quy mô lớn | Thành viên: Nguyễn Thị An | Model: all-MiniLM-L6-v2 (384 dims)")

with st.sidebar:
    st.header("Cấu hình đầu vào")
    source_option = st.radio(
        "Nguồn Embedding",
        options=["Dữ liệu trích xuất từ Taubyte.com (Chuẩn báo cáo)", "Tính trực tiếp (Local all-MiniLM-L6-v2)"],
    )

    if source_option.startswith("Dữ liệu"):
        target_name = st.text_input("Tên sinh viên", value=DEFAULT_TARGET_NAME, disabled=True)
        name_1 = st.text_input("Người thứ 1", value=DEFAULT_OTHER_NAMES[0], disabled=True)
        name_2 = st.text_input("Người thứ 2", value=DEFAULT_OTHER_NAMES[1], disabled=True)
        name_3 = st.text_input("Người thứ 3", value=DEFAULT_OTHER_NAMES[2], disabled=True)
    else:
        target_name = st.text_input("Tên sinh viên", value=DEFAULT_TARGET_NAME)
        name_1 = st.text_input("Người thứ 1", value=DEFAULT_OTHER_NAMES[0])
        name_2 = st.text_input("Người thứ 2", value=DEFAULT_OTHER_NAMES[1])
        name_3 = st.text_input("Người thứ 3", value=DEFAULT_OTHER_NAMES[2])

names = [target_name.strip(), name_1.strip(), name_2.strip(), name_3.strip()]

if any(not n for n in names):
    st.warning("Vui lòng nhập đầy đủ cả 4 tên.")
    st.stop()

if source_option.startswith("Dữ liệu") and DEFAULT_TAUBYTE_JSON.exists():
    embeddings, meta = load_embeddings_from_taubyte(DEFAULT_TAUBYTE_JSON, names)
else:
    embeddings, meta = compute_embeddings_local(names)

# Tính Cosine Similarity và PCA
cos_matrix = cosine_similarity(embeddings)
cos_df = pd.DataFrame(cos_matrix, index=names, columns=names)

ranking = [
    {"Tên": names[i], "Cosine Similarity": float(cos_matrix[0, i]), "Cosine Distance": float(1.0 - cos_matrix[0, i])}
    for i in range(1, len(names))
]
ranking_df = pd.DataFrame(ranking).sort_values("Cosine Similarity", ascending=False).reset_index(drop=True)
nearest = ranking_df.iloc[0]

st.success(
    f"**Kết luận nhanh:** Trong không gian vector 384 chiều, người gần với **{target_name}** nhất theo chuẩn "
    f"Cosine Similarity là **{nearest['Tên']}** với độ tương đồng **{nearest['Cosine Similarity']:.4f}**."
)

# 1. Bảng vector embedding
st.subheader("1. Biểu diễn Embedding Vector (384 chiều)")
preview_rows = []
for i, n in enumerate(names):
    preview_rows.append({
        "Họ và tên": n,
        "Số chiều": meta[n]["dimension"],
        "Độ dài chuỗi": meta[n]["input_length"],
        "Chuẩn L2": round(float(np.linalg.norm(embeddings[i])), 6),
        "8 giá trị đầu của Vector": str([round(float(x), 6) for x in embeddings[i, :8]]),
    })
st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)

# 2. Cosine Similarity
st.subheader("2. Ma trận & So sánh Cosine Similarity")
col1, col2 = st.columns(2)
with col1:
    fig_heat = px.imshow(
        cos_matrix,
        x=names,
        y=names,
        text_auto=".4f",
        color_continuous_scale="YlGnBu",
        zmin=0,
        zmax=1,
        title="Ma trận Cosine Similarity (4×4)",
    )
    st.plotly_chart(fig_heat, use_container_width=True)

with col2:
    fig_bar = px.bar(
        ranking_df.sort_values("Cosine Similarity", ascending=True),
        x="Cosine Similarity",
        y="Tên",
        orientation="h",
        text_auto=".4f",
        color="Cosine Similarity",
        color_continuous_scale="Teal",
        title=f"Độ tương đồng so với {target_name}",
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# 3. PCA 2D và 3D
st.subheader("3. Trực quan hóa không gian vector bằng PCA 2D & 3D")
pca_2d = PCA(n_components=2, random_state=42)
coords_2d = pca_2d.fit_transform(embeddings)

pca_3d = PCA(n_components=3, random_state=42)
coords_3d = pca_3d.fit_transform(embeddings)

pcol1, pcol2 = st.columns(2)
with pcol1:
    df_2d = pd.DataFrame({
        "Tên": names,
        "PC1": coords_2d[:, 0],
        "PC2": coords_2d[:, 1],
        "Vai trò": ["Bản thân" if n == target_name else ("Gần nhất" if n == nearest["Tên"] else "Khác") for n in names],
    })
    fig_2d = px.scatter(
        df_2d,
        x="PC1",
        y="PC2",
        color="Vai trò",
        text="Tên",
        title=f"PCA 2D (Tổng phương sai: {pca_2d.explained_variance_ratio_.sum()*100:.2f}%)",
        labels={
            "PC1": f"PC1 ({pca_2d.explained_variance_ratio_[0]*100:.2f}%)",
            "PC2": f"PC2 ({pca_2d.explained_variance_ratio_[1]*100:.2f}%)",
        },
    )
    fig_2d.update_traces(textposition="top center", marker=dict(size=13))
    st.plotly_chart(fig_2d, use_container_width=True)

with pcol2:
    df_3d = pd.DataFrame({
        "Tên": names,
        "PC1": coords_3d[:, 0],
        "PC2": coords_3d[:, 1],
        "PC3": coords_3d[:, 2],
        "Vai trò": ["Bản thân" if n == target_name else ("Gần nhất" if n == nearest["Tên"] else "Khác") for n in names],
    })
    fig_3d = px.scatter_3d(
        df_3d,
        x="PC1",
        y="PC2",
        z="PC3",
        color="Vai trò",
        text="Tên",
        title=f"PCA 3D (Tổng phương sai: {pca_3d.explained_variance_ratio_.sum()*100:.2f}%)",
        labels={
            "PC1": f"PC1 ({pca_3d.explained_variance_ratio_[0]*100:.2f}%)",
            "PC2": f"PC2 ({pca_3d.explained_variance_ratio_[1]*100:.2f}%)",
            "PC3": f"PC3 ({pca_3d.explained_variance_ratio_[2]*100:.2f}%)",
        },
    )
    fig_3d.update_traces(marker=dict(size=8))
    st.plotly_chart(fig_3d, use_container_width=True)
