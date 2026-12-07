# Chatbot Tư vấn Dinh dưỡng cho Người bệnh Chạy thận nhân tạo chu kỳ (MHD)

Hệ thống hỏi đáp dinh dưỡng sử dụng kiến trúc **Hybrid RAG (Vector + BM25 + RRF + GPU Rerank)** trên nền **LlamaIndex + LlamaParse + ChromaDB + FastAPI SSE**, dành cho người bệnh đang **chạy thận nhân tạo chu kỳ** và người nhà tại Việt Nam.

## Nguồn tri thức (5 file PDF trong `data/raw/`)

1. `KDOQI 2020 MHD.pdf` (10 trang – hướng dẫn KDOQI 2020 đã làm sạch cho phạm vi chạy thận nhân tạo)
2. `Assessment of nutritional status in patients on hemodialysis - UpToDate.pdf` (13 trang)
3. `Pathogenesis and treatment of malnutrition in patients on maintenance hemodialysis - UpToDate.pdf` (12 trang)
4. `Protein intake in patients on maintenance hemodialysis - UpToDate.pdf` (6 trang)
5. `VTN_FCT_2007.pdf` (554 trang – Bảng thành phần thực phẩm Việt Nam 2007, Viện Dinh dưỡng)

## Kiến trúc Pipeline RAG (Gọn chuẩn LlamaIndex)

- **Giai đoạn Indexing (Offline):**
  1. `src/indexing/parse_document.py`: Dùng **LlamaParse (`LlamaCloud`)** parse PDF sang Markdown (`tier="agentic"` cho 4 tài liệu y khoa tiếng Anh; `tier="cost_effective"` cho bảng thực phẩm VN để giữ đúng dấu tiếng Việt in hoa), lưu tại `data/parsed/documents.jsonl`.
  2. `src/indexing/chunking.py`: Dùng **`IngestionPipeline` (`MarkdownNodeParser` + `SentenceSplitter`)** chia riêng theo đặc thù dữ liệu: **512 tokens (overlap 64)** cho 4 tài liệu y khoa và **1024 tokens (overlap 128)** cho bảng thực phẩm (giữ trọn 100% bảng không bị cắt ngang), lưu tại `data/chunks/nodes.jsonl`.
  3. `src/indexing/vector_store.py`: Nhúng chunks bằng `AITeamVN/Vietnamese_Embedding_v2` vào ChromaDB (`nutrition_v1`).
- **Giai đoạn Online (Query → Answer):**
  1. **Always-on Bilingual Query Rewriting** (Gemini 2.5 Flash): chuyển câu hỏi bình dân tiếng Việt sang truy vấn song ngữ Việt–Anh (y khoa) hoặc bổ sung tên món Bắc/Nam (thực phẩm).
  2. **Hybrid Retrieval + RRF:** Vector (`top_k=10`) + `FilteredBM25` (`top_k=10`) → RRF (`top_k=10`).
  3. **GPU Reranking (`AITeamVN/Vietnamese_Reranker`, `top_n=5`)** với khóa `_rerank_lock` an toàn cho GPU 4 GB VRAM.
  4. **Grounded Generation (`gemini-2.5-flash`, `temperature=0.15`):** diễn đạt bình dân tiếng Việt, trích dẫn tên file + số trang, và áp dụng Guardrails từ chối sai giai đoạn bệnh / kê liều thuốc / cấp cứu.

## Chạy ứng dụng

Chạy tại thư mục gốc dự án bằng Python 3.11 (cấu hình `GEMINI_API_KEY` và `LLAMA_PARSE_API_KEY` trong `.env`):

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
~~~

- Giao diện Web: <http://127.0.0.1:8000>
- Swagger API: <http://127.0.0.1:8000/docs>

### Các endpoint REST API v1

- `POST /api/v1/chat/stream` — Hỏi đáp dinh dưỡng dạng streaming SSE cho Web UI (`200 OK`)
- `DELETE /api/v1/sessions/{session_id}` — Xóa lịch sử phiên hội thoại (`204 No Content` / `404 Not Found`)

## Lập chỉ mục lại & Đánh giá

~~~powershell
# 1. Parse 5 file PDF bằng LlamaParse -> data/parsed/documents.jsonl
.\.venv\Scripts\python.exe src/indexing/parse_document.py

# 2. Chia chunks bằng LlamaIndex (y khoa: 512, bảng thực phẩm: 1024)
.\.venv\Scripts\python.exe src/indexing/chunking.py

# 3. Nhúng chunks vào ChromaDB (collection: nutrition_v1)
.\.venv\Scripts\python.exe src/indexing/vector_store.py

# 4. Đánh giá tầng truy xuất trên bộ Golden Test Set
.\.venv\Scripts\python.exe src/evaluation/eval_retrieval.py
~~~
