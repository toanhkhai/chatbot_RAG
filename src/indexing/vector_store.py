import json
import logging
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

CHUNKS_PATH = Path("data/chunks/nodes.jsonl")
VECTOR_STORE_PATH = Path("vector_database/chroma_db")
COLLECTION_NAME = "nutrition_v1"
logger = logging.getLogger(__name__)


def load_nodes() -> list[TextNode]:
    """Đọc các TextNode đã lưu trong JSONL để nạp vào Chroma."""
    nodes: list[TextNode] = []
    with CHUNKS_PATH.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                nodes.append(TextNode.from_dict(json.loads(line)))
    if not nodes:
        raise ValueError("File chunks rỗng; cần chạy chunking trước.")
    return nodes


def build_vector_store() -> VectorStoreIndex:
    """Nạp toàn bộ nodes.jsonl vào collection nutrition_v1."""
    load_dotenv(".env")
    nodes = load_nodes()
    embedding_model = HuggingFaceEmbedding(
        model_name="AITeamVN/Vietnamese_Embedding_v2",
        device="cuda:0",
        embed_batch_size=4,
    )
    db = chromadb.PersistentClient(path=str(VECTOR_STORE_PATH))
    for col in db.list_collections():
        if col.name == COLLECTION_NAME:
            db.delete_collection(name=COLLECTION_NAME)
            break
    collection = db.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Adapter để LlamaIndex làm việc với Chroma.
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # LlamaIndex tự tạo embedding, chuyển metadata và ghi nodes vào Chroma.
    index = VectorStoreIndex(
        nodes=nodes,
        storage_context=storage_context,
        embed_model=embedding_model,
        show_progress=True,
    )
    logger.info("Đã nạp %s chunks vào collection %s", len(nodes), collection.name)
    return index


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    build_vector_store()
