"""Truy xuất Hybrid (ChromaDB Vector + BM25 + RRF) và Rerank trên GPU."""

import json
from functools import lru_cache
from pathlib import Path

import chromadb
from llama_index.core import VectorStoreIndex
from llama_index.core.llms import MockLLM
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.schema import BaseNode, TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from src.utils.filter_scope_bm25 import FilteredBM25Retriever

CHROMA_DB_PATH = "vector_database/chroma_db"
COLLECTION_NAME = "nutrition_v1"
CHUNKS_PATH = Path("data/chunks/nodes.jsonl")


@lru_cache(maxsize=1)
def get_retrieval_components():
    embed_model = HuggingFaceEmbedding(
        model_name="AITeamVN/Vietnamese_Embedding_v2",
        device="cpu",  # Chừa GPU 4 GB cho reranker.
        embed_batch_size=2,
    )

    # 1. Vector search đọc dữ liệu từ ChromaDB.
    db = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = db.get_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embed_model,
    )
    vector_retriever = index.as_retriever(similarity_top_k=10)

    # 2. BM25 search đọc các TextNode từ nodes.jsonl.
    nodes: list[BaseNode] = []
    with CHUNKS_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                nodes.append(TextNode.from_dict(json.loads(line)))
    bm25_retriever = FilteredBM25Retriever.from_defaults(
        nodes=nodes,
        similarity_top_k=10,
    )

    # 3. Gộp hai nhánh bằng Reciprocal Rank Fusion (RRF), lấy top 10 chunks.
    hybrid_retriever = QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        similarity_top_k=10,
        num_queries=1,
        mode=FUSION_MODES.RECIPROCAL_RANK,
        use_async=False,
        llm=MockLLM(),
    )

    # 4. Reranker trên GPU chọn top 5 chunks liên quan nhất.
    reranker = SentenceTransformerRerank(
        model="AITeamVN/Vietnamese_Reranker",
        top_n=5,
        device="cuda:0",
        trust_remote_code=False,
    )
    return hybrid_retriever, reranker
