# App RAG hỏi đáp tài liệu tài chính

## Cách chạy
**Windows:** cài Python 3.10 trở lên (python.org, nhớ chọn *Add python.exe to PATH*), giải nén toàn bộ thư mục rồi bấm đúp `chay_app.bat`.

**Cách khác (mọi hệ điều hành):**
```
pip install -r requirements.txt
python -m streamlit run app.py
```
Lần đầu cần mạng để cài thư viện và tải model embedding, có thể mất nhiều phút.
Trên macOS Apple Silicon, nếu app thoát khi tạo embedding, chạy lại bằng `OMP_NUM_THREADS=1 python -m streamlit run app.py`.

## Cách dùng
1. Tạo file `.env` ở thư mục dự án với dòng `GEMINI_API_KEY="key-cua-ban"`. Biến môi trường `GEMINI_API_KEY` được ưu tiên nếu đã đặt. [Tạo key trong Google AI Studio](https://aistudio.google.com/apikey).
2. Tải một hoặc nhiều tệp lên (PDF bôi đen được chữ, DOCX, TXT), hoặc chọn tài liệu mẫu. Bấm **Xử lý tài liệu** để lập chỉ mục chung cho các tệp đã tải.
3. Đặt câu hỏi ở tab **Hỏi đáp**. Tab **Kiểm thử** chạy nhiều câu hỏi một lúc.

Không ghi API key vào code hay đưa lên GitHub. Nội dung các đoạn trích được gửi tới Gemini, nên không dùng tài liệu mật.

## Quy trình
| Bước | Hàm trong `rag_core.py` | Công cụ |
|---|---|---|
| Đọc tài liệu, bỏ header/footer lặp | `read_document` | PyMuPDF, python-docx |
| Chia đoạn, giữ số trang | `split_pages` | RecursiveCharacterTextSplitter (900 ký tự, chồng lấn 150) |
| Embedding | `E5Embedder` | multilingual-e5-small, 384 chiều |
| Lưu và tìm kiếm | `VectorIndex` | FAISS IndexFlatIP trên vector chuẩn hóa, tương đương cosine similarity |
| Tạo prompt, trả lời | `build_prompt`, `GeminiLLM` | Gemini |

Điểm cosine của model E5 thường cao, kể cả với đoạn ít liên quan. Nên dùng để so thứ hạng giữa các đoạn, không coi là phần trăm chính xác.

## Hạn chế
- Không đọc được PDF scan. Bảng số bị chuyển thành chữ nên có thể mất cấu trúc.
- Mỗi câu hỏi độc lập, app không nhớ câu trước.

## Kiểm thử logic
`python tests/test_rag.py` (dùng model giả, không đánh giá chất lượng trả lời)

## Nguồn tham khảo
Ý tưởng luồng RAG và cách gắn số nguồn được phát triển từ dự án mã nguồn mở
[ai-agent-moat](https://github.com/eriktaylor/ai-agent-moat) (Erik Taylor, giấy phép MIT). Tài liệu mẫu là văn bản giả định.
