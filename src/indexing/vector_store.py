import json
import logging
import chromadb
from pathlib import Path
from dotenv import load_dotenv
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

CHUNKS_PATH = Path("data/chunks/nodes.jsonl")
VECTOR_STORE_PATH = Path("vector_database/chroma_db")
logger = logging.getLogger(__name__)


def load_nodes() -> list[TextNode]:
    """Đọc các TextNode đã lưu trong JSONL để nạp vào Chroma."""
    nodes = []
    with open(CHUNKS_PATH, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                nodes.append(TextNode.from_dict(json.loads(line)))
    if not nodes:
        raise ValueError("File chunks rỗng; cần chạy chunking trước.")
    return nodes


def build_vector_store() -> VectorStoreIndex:
    """Nạp thêm nodes.jsonl vào collection hiện có; giữ nguyên dữ liệu cũ."""
    load_dotenv(".env")
    nodes = load_nodes()
    embedding_model = HuggingFaceEmbedding(
        model_name="AITeamVN/Vietnamese_Embedding_v2",
        device=0,
        embed_batch_size=2,
    )
    db = chromadb.PersistentClient(path=VECTOR_STORE_PATH)
    collection = db.get_or_create_collection(
        name="chatbot_luan_van", metadata={"hnsw:space": "cosine"},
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
    logging.basicConfig(level=logging.INFO)
    build_vector_store()
