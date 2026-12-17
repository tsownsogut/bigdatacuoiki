# -*- coding: utf-8 -*-
"""Giao diện Streamlit cho hệ thống RAG hỏi đáp tài liệu tài chính."""
import hashlib
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import dotenv_values

import rag_core as rag

st.set_page_config(page_title="Hỏi đáp tài liệu tài chính", page_icon="📄", layout="wide")
PROJECT_DIR = Path(__file__).resolve().parent
SAMPLE = PROJECT_DIR / "tai_lieu_mau" / "bao_cao_gia_dinh.pdf"


@st.cache_resource(show_spinner="Đang nạp model embedding (lần đầu cần tải về, có thể mất vài phút)...")
def get_embedder():
    return rag.E5Embedder()


st.title("Hỏi đáp tài liệu tài chính bằng RAG")
api_key = os.getenv("GEMINI_API_KEY", "").strip()
if not api_key:
    api_key = (dotenv_values(PROJECT_DIR / ".env").get("GEMINI_API_KEY") or "").strip()
if not api_key:
    st.info("Đặt `GEMINI_API_KEY` trong file `.env` của dự án để bắt đầu.")
    st.stop()


S = st.session_state
S.setdefault("history", [])
S.setdefault("index", None)
S.setdefault("index_key", None)

# ------------------------------------------------------------------ THANH BÊN
with st.sidebar:
    st.header("Tài liệu")
    uploads = st.file_uploader("Tải một hoặc nhiều tệp PDF, DOCX hoặc TXT",
                               type=["pdf", "docx", "txt"], accept_multiple_files=True)
    use_sample = st.checkbox("Dùng tài liệu mẫu (công ty giả định)", value=False, disabled=bool(uploads))

    with st.expander("Cấu hình chia đoạn"):
        size = st.slider("Độ dài mỗi đoạn (ký tự)", 300, 1200, 900, 50)
        overlap = st.slider("Phần chồng lấn (ký tự)", 0, 250, 150, 10)
    k = st.slider("Số đoạn truy xuất (top-k)", 1, 10, 4)
    build = st.button("Xử lý tài liệu", type="primary", width="stretch", disabled=not (uploads or use_sample))

# ------------------------------------------------------------------ LẬP CHỈ MỤC
files = [(f.name, f.getvalue()) for f in uploads] if uploads else \
        ([(SAMPLE.name, SAMPLE.read_bytes())] if use_sample else [])
current_key = hashlib.sha256(repr([(n, hashlib.sha256(d).hexdigest()) for n, d in files] + [size, overlap]).encode()).hexdigest()

if build:
    pages, errors = [], []
    with st.status("Đang xử lý tài liệu...", expanded=True) as status:
        for name, data in files:
            try:
                got = rag.read_document(name, data)
                pages += got
                st.write(f"Đã đọc **{name}**: {sum(len(p.text) for p in got):,} ký tự")
            except Exception as e:
                errors.append(str(e))
        if pages:
            try:
                chunks = rag.split_pages(pages, size, min(overlap, size // 2))
                st.write(f"Đã chia thành **{len(chunks)}** đoạn, đang tạo embedding...")
                S.index = rag.VectorIndex(chunks, get_embedder())
                S.index_key, S.history, S.test_rows = current_key, [], []
                status.update(label="Đã xử lý xong, có thể đặt câu hỏi.", state="complete", expanded=False)
            except Exception as e:
                errors.append(f"Không tạo được chỉ mục: {e}")
        if errors:
            status.update(label="Có lỗi khi xử lý", state="error", expanded=True)
    for e in errors:
        st.error(e)

# ------------------------------------------------------------------ NỘI DUNG CHÍNH
index = S.index
if index is None:
    st.write("Tải tài liệu ở thanh bên rồi bấm **Xử lý tài liệu** để bắt đầu. "
             "Tài liệu nên có nhiều chữ và bôi đen được, ví dụ phần lời văn trong báo cáo thường niên.")
    st.stop()
if files and current_key != S.index_key:
    st.warning("Tài liệu hoặc cấu hình đã thay đổi. Bấm **Xử lý tài liệu** để cập nhật.")


def get_llm():
    return rag.GeminiLLM(api_key)


def show_answer(a):
    st.markdown(a.text.replace("$", "\\$"))
    if a.warning:
        st.warning(a.warning)
    with st.expander(f"Nguồn: {len(a.hits)} đoạn được truy xuất"):
        for i, h in enumerate(a.hits, 1):
            used = " · **được trích dẫn**" if i in a.cited else ""
            st.markdown(f"**[{i}]** {h.chunk.location} · cosine = {h.score:.3f}{used}")
            st.text(h.chunk.text)
    st.caption(f"Thời gian: {a.seconds:.1f} giây")


tab_chat, tab_test = st.tabs(["Hỏi đáp", "Kiểm thử"])

with tab_chat:
    with st.form("ask", clear_on_submit=True):
        q = st.text_input("Câu hỏi", placeholder="Ví dụ: Công ty nêu những rủi ro chính nào?")
        sent = st.form_submit_button("Hỏi", type="primary")
    if sent and q.strip():
        try:
            with st.spinner("Đang tìm đoạn liên quan và trả lời..."):
                S.history.insert(0, rag.ask(q, index, get_llm(), k))
        except Exception as e:
            st.error(rag.explain_error(e))
    for a in S.history:
        with st.container(border=True):
            st.markdown(f"**Câu hỏi:** {a.question}")
            show_answer(a)
    st.caption("Mỗi câu hỏi được xử lý độc lập. Kết quả chỉ hỗ trợ tra cứu, không phải lời khuyên đầu tư.")

with tab_test:
    st.write("Nhập mỗi dòng một câu hỏi. Nên có 1–2 câu mà tài liệu **không** có đáp án để xem app có từ chối đúng không.")
    text = st.text_area("Danh sách câu hỏi", height=180)
    if st.button("Chạy kiểm thử", type="primary", disabled=not text.strip()):
        rows, bar = [], st.progress(0.0)
        questions = [x.strip() for x in text.splitlines() if x.strip()]
        for i, question in enumerate(questions, 1):
            try:
                a = rag.ask(question, index, get_llm(), k)
                out, refused = a.text, "Có" if a.refused else "Không"
                top, score, sec = a.hits[0].chunk.location, round(a.hits[0].score, 3), round(a.seconds, 1)
            except Exception as e:
                out, refused, top, score, sec = f"LỖI: {rag.explain_error(e)}", "", "", None, None
            rows.append({"Câu hỏi": question, "Trả lời": out, "Từ chối": refused, "Đoạn gần nhất": top,
                         "Cosine": score, "Giây": sec, "Đánh giá (Đúng/Sai)": "", "Ghi chú": ""})
            bar.progress(i / len(questions))
        S.test_rows = rows
    if S.get("test_rows"):
        st.write("Bạn đọc câu trả lời, đối chiếu tài liệu rồi tự điền hai cột cuối.")
        edited = st.data_editor(pd.DataFrame(S.test_rows), hide_index=True, width="stretch",
                                disabled=["Câu hỏi", "Trả lời", "Từ chối", "Đoạn gần nhất", "Cosine", "Giây"])
        st.download_button("Tải kết quả (CSV)", edited.to_csv(index=False).encode("utf-8-sig"),
                           "ket_qua_kiem_thu.csv", "text/csv")
