import json
import logging
from pathlib import Path

from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.core.schema import BaseNode, Document

PARSED_PATH = Path("data/parsed/documents.jsonl")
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


def _run_pipeline(documents: list[Document], chunk_size: int, chunk_overlap: int) -> list[BaseNode]:
    if not documents:
        return []
    pipeline = IngestionPipeline(
        transformations=[
            MarkdownNodeParser(),
            SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap),
        ]
    )
    return list(pipeline.run(documents=documents))


def chunk_documents() -> list[BaseNode]:
    """Đọc tài liệu -> chia chunks (y khoa: 512, bảng thực phẩm: 2048) -> lưu JSONL."""
    documents = _load_documents()

    # Tách riêng tài liệu y khoa và bảng thực phẩm để áp dụng chunk_size phù hợp.
    clinical_docs: list[Document] = []
    food_docs: list[Document] = []
    for doc in documents:
        if doc.metadata.get("doc_type") == "food":
            food_docs.append(doc)
        else:
            clinical_docs.append(doc)
    # Y khoa chia nhỏ (512) để bám sát từng khuyến cáo; bảng thực phẩm giữ 2048 để gom trọn 1 trang (cả 2 bảng) vào 1 chunk.
    clinical_nodes = _run_pipeline(clinical_docs, chunk_size=512, chunk_overlap=64)
    food_nodes = _run_pipeline(food_docs, chunk_size=2048, chunk_overlap=128)
    nodes = clinical_nodes + food_nodes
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
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    chunk_documents()
