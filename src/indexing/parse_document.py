import json
import logging
import os
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from llama_cloud import LlamaCloud
from llama_index.core.schema import Document

RAW_PATH = Path("data/raw/quy_che_hoc_vu.pdf")
PARSED_PATH = Path("data/parsed/ketqua.jsonl")
logger = logging.getLogger(__name__)


def parse_document() -> list[Document]:
    """Upload PDF → parse từng trang → lưu JSONL. Chạy từ thư mục gốc dự án."""
    load_dotenv()
    api_key = os.getenv("LLAMA_PARSE_API_KEY") or os.getenv("LLAMA_CLOUD_API_KEY")
    if not api_key:
        raise ValueError("Thiếu LLAMA_PARSE_API_KEY hoặc LLAMA_CLOUD_API_KEY trong .env.")
    if not RAW_PATH.is_file():
        raise FileNotFoundError(f"Không tìm thấy PDF: {RAW_PATH}")

    # 1. Upload PDF và lấy kết quả parse.
    with LlamaCloud(api_key=api_key, max_retries=2, timeout=60) as client:
        uploaded_file = client.files.create(file=RAW_PATH, purpose="parse")
        result = client.parsing.parse(
            file_id=uploaded_file.id,
            tier="cost_effective",
            version="latest",
            expand=["markdown"],
            timeout=600,
        )

    if result.job.status != "COMPLETED" or result.markdown is None:
        raise RuntimeError("LlamaParse chưa hoàn thành hoặc không trả nội dung markdown.")

    # 2. Mỗi trang hợp lệ trở thành một Document.
    documents = []
    for page in result.markdown.pages:
        text = page.markdown or ""
        if not page.success or not text.strip():
            raise ValueError(f"Trang {page.page_number} parse thất bại hoặc không có nội dung.")
        documents.append(Document(text=text, metadata={
            "page_number": page.page_number,
            "source_file": RAW_PATH.name,
        }))

    page_numbers = sorted(doc.metadata["page_number"] for doc in documents)
    if not documents or page_numbers != list(range(1, len(documents) + 1)):
        raise ValueError("Kết quả parse rỗng, thiếu hoặc trùng số trang.")

    # 3. Ghi file tạm; chỉ thay JSONL cũ sau khi ghi thành công.
    PARSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = PARSED_PATH.with_name(f".{PARSED_PATH.name}.{uuid4().hex}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as stream:
            stream.writelines(
                json.dumps(doc.to_dict(), ensure_ascii=False) + "\n" for doc in documents
            )
            stream.flush()
            os.fsync(stream.fileno())
        temporary_path.replace(PARSED_PATH)
    finally:
        temporary_path.unlink(missing_ok=True)

    logger.info("Đã lưu %s trang tại %s", len(documents), PARSED_PATH)
    return documents


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parse_document()
