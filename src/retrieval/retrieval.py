import json
from functools import lru_cache

import chromadb
from utils.filter_scope_bm25 import FilteredBM25Retriever
from llama_index.core import VectorStoreIndex
from llama_index.core.llms import MockLLM
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore


@lru_cache(maxsize=1)
def get_retrieval_components():
    embed_model = HuggingFaceEmbedding(
        model_name="AITeamVN/Vietnamese_Embedding_v2",
        device="cpu",  # Chừa GPU 4 GB cho reranker.
        embed_batch_size=2,
    )

    #Vector search đọc dữ liệu từ ChromaDB.
    db = chromadb.PersistentClient(path="vector_database/chroma_db")
    collection = db.get_collection("chatbot_luan_van")
    vector_store = ChromaVectorStore(chroma_collection=collection)
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embed_model,
    )
    vector_retriever = index.as_retriever(similarity_top_k=10)

    #BM25 search đọc các TextNode từ nodes.jsonl.
    nodes = []
    with open("data/chunks/nodes.jsonl", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                nodes.append(TextNode.from_dict(json.loads(line)))
    bm25_retriever = FilteredBM25Retriever.from_defaults(
        nodes=nodes,
        similarity_top_k=10,
    )

    #Gộp hai nhánh bằng Reciprocal Rank Fusion (RRF), lấy 10 nodes.
    hybrid_retriever = QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        similarity_top_k=10,
        num_queries=1,
        mode="reciprocal_rerank",
        use_async=False,
        llm=MockLLM(),
    )

    # 5. Reranker chọn 3 nodes từ kết quả hybrid search.
    reranker = SentenceTransformerRerank(
        model="AITeamVN/Vietnamese_Reranker",
        top_n=3,
        device="cuda:0",
        trust_remote_code=False,
    )
    return hybrid_retriever, reranker
