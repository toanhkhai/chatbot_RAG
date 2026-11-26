import json
import logging
from pathlib import Path

from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.core.schema import BaseNode, Document

PARSED_PATH = Path("data/parsed/ketqua.jsonl")
CHUNKS_PATH = Path("data/chunks/nodes.jsonl")
logger = logging.getLogger(__name__)


def _load_documents() -> list[Document]:
    documents: list[Document] = []
    with PARSED_PATH.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            document = Document.from_dict(json.loads(line))
            documents.append(document)
    return documents


def chunk_documents() -> list[BaseNode]:
    """Đọc tài liệu → chia chunks → lưu JSONL."""
    documents = _load_documents()
    pipeline = IngestionPipeline(
        transformations=[
            MarkdownNodeParser(),
            SentenceSplitter(chunk_size=300, chunk_overlap=50)
        ]
    )
    nodes = pipeline.run(documents=documents)
    if not nodes:
        raise ValueError("Pipeline không tạo được chunk nào.")
    save_nodes(nodes)
    logger.info("Đã chia %s trang thành %s chunks tại %s", len(documents), len(nodes), CHUNKS_PATH)
    return nodes


def save_nodes(nodes: list[BaseNode]) -> None:
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CHUNKS_PATH.open("w", encoding="utf-8") as stream:
        for node in nodes:
            stream.write(json.dumps(node.to_dict(), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    chunk_documents()
