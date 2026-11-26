import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from llama_cloud import LlamaCloud
from llama_index.core.schema import Document

# Hỗ trợ cả chạy file trực tiếp và import dưới dạng module.
SRC_DIR = str(Path(__file__).resolve().parents[1])
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from utils.logging_config import configure_file_logging

RAW_PATH = Path("data/raw/quy_che_hoc_vu.pdf")
PARSED_PATH = Path("data/parsed/ketqua.jsonl")
logger = logging.getLogger(__name__)


def parse_document() -> list[Document]:
    #Upload PDF → parse từng trang → lưu JSONL.
    load_dotenv()
    api_key = os.getenv("LLAMA_PARSE_API_KEY")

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

    # 2. Chuyển mỗi trang parsed thành một Document -> list Document
    documents = []
    for i,page in enumerate(result.markdown.pages):
        document = Document(
            text=page.markdown,
            metadata={
                "page_number": page.page_number,
                "file_name": RAW_PATH.name,
            },
            id_=f"{RAW_PATH.name}_{page.page_number}",
        )
        documents.append(document)

    # 3. Lưu thành JSONL, mỗi dòng là một Document.
    if not documents:
        configure_file_logging(logger)
        message = "Không có Document để lưu; giữ nguyên file JSONL cũ."
        logger.error("%s PDF: %s; JSONL: %s", message, RAW_PATH, PARSED_PATH)
        raise ValueError(message)

    PARSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PARSED_PATH.open("w", encoding="utf-8") as file:
        for doc in documents:
            file.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n") #doc.to_dict() -> return về dict | json.dumps -> return về json.

    logger.info("Đã lưu %s trang tại %s", len(documents), PARSED_PATH)
    return documents


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parse_document()

#output format : https://developers.llamaindex.ai/llamaparse/parse/guides/response-format/
#example
# {
#   "job": {
#     "id": "job_abc123",
#     "status": "COMPLETED"
#   },
#   "markdown": {
#     "pages": [
#       {
#         "page_number": 1,
#         "markdown": "# Tiêu đề báo cáo\n\nĐây là đoạn văn bản trên trang 1.",
#         "header": "BÁO CÁO TÀI CHÍNH QUÝ 1",
#         "footer": "Trang 1 / 10",
#         "success": true
#       },
#       {
#         "page_number": 2,
#         "markdown": "Nội dung trang 2...",
#         "success": true
#       }
#     ]
#   }
# }
