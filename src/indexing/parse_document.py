import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from llama_cloud import LlamaCloud
from llama_index.core.schema import Document

# Hỗ trợ cả chạy trực tiếp `python src/indexing/parse_document.py` và chạy dạng module.
PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.utils.logging_config import configure_file_logging

RAW_DIR = Path("data/raw")
PARSED_PATH = Path("data/parsed/documents.jsonl")
logger = logging.getLogger(__name__)


def parse_document() -> list[Document]:
    load_dotenv()
    api_key = os.getenv("LLAMA_PARSE_API_KEY")
    pdf_files = sorted(RAW_DIR.glob("*.pdf"))
    documents: list[Document] = []

    # 1. Upload từng PDF và lấy kết quả parse từ LlamaCloud.
    with LlamaCloud(api_key=api_key, max_retries=2, timeout=120) as client:
        for pdf_path in pdf_files:
            is_food = "VTN_FCT" in pdf_path.name
            if is_food:
                parse_tier = "cost_effective"
            else:
                parse_tier = "agentic"

            logger.info("Đang parse %s (tier=%s)...", pdf_path.name, parse_tier)
            uploaded_file = client.files.create(file=pdf_path, purpose="parse")
            result = client.parsing.parse(
                file_id=uploaded_file.id,
                tier=parse_tier,
                version="latest",
                expand=["markdown"],
                output_options={
                    "markdown": {
                        "tables": {
                            "output_tables_as_markdown": True,
                            "compact_markdown_tables": True,
                        }
                    }
                },
                timeout=1200,
            )
            if result.job.status != "COMPLETED" or result.markdown is None:
                raise RuntimeError(
                    f"LlamaParse chưa hoàn thành hoặc không trả nội dung markdown: {pdf_path.name}"
                )

            # 2. Chuyển mỗi trang parsed thành một Document -> list Document.
            for page in result.markdown.pages:
                if page.success is not True:
                    continue
                text = page.markdown.strip()
                if not text:
                    continue
                if is_food and "STT:" not in text:
                    continue
                doc_type = "food" if is_food else "clinical"
                document = Document(
                    text=text,
                    metadata={
                        "page_number": page.page_number,
                        "file_name": pdf_path.name,
                        "doc_type": doc_type,
                    },
                    id_=f"{pdf_path.name}_{page.page_number}",
                )
                documents.append(document)

    # 3. Lưu thành JSONL, mỗi dòng là một Document.
    if not documents:
        configure_file_logging(logger)
        message = "Không có Document để lưu; giữ nguyên file JSONL cũ."
        logger.error("%s Thư mục PDF: %s; JSONL: %s", message, RAW_DIR, PARSED_PATH)
        raise ValueError(message)

    PARSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PARSED_PATH.open("w", encoding="utf-8") as file:
        for doc in documents:
            file.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n")

    logger.info("Đã lưu %s trang tại %s", len(documents), PARSED_PATH)
    return documents


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parse_document()
