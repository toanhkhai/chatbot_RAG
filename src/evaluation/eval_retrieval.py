"""Đánh giá tự động tầng Truy xuất (Query Rewrite -> Hybrid -> Rerank) trên bộ Golden Test Set.

Chạy từ thư mục gốc dự án:
    python src/evaluation/eval_retrieval.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.generation.llm import get_gemini_client, rewrite_query_sync
from src.retrieval.retrieval import get_retrieval_components

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_test_set.json"


def evaluate_retrieval() -> None:
    cases = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    retrieval_cases: list[dict] = []
    for case in cases:
        if case["expected_doc_type"] != "guardrail":
            retrieval_cases.append(case)

    gemini_client = get_gemini_client()
    hybrid_retriever, reranker = get_retrieval_components()

    passed = 0
    for case in retrieval_cases:
        raw_question = case["question"]
        search_query = rewrite_query_sync(gemini_client, [], raw_question)
        retrieved_chunks = hybrid_retriever.retrieve(search_query)
        selected_chunks = reranker.postprocess_nodes(retrieved_chunks, query_str=search_query)

        text_parts: list[str] = []
        for chunk in selected_chunks:
            text_parts.append(chunk.node.get_content())
        combined_text = "\n".join(text_parts).lower()

        missing: list[str] = []
        for keyword in case["expected_keywords_in_context"]:
            if keyword.lower() not in combined_text:
                missing.append(keyword)

        if not missing:
            passed += 1
            status = "PASS"
        else:
            status = "MISS"

        top_sources: list[str] = []
        for chunk in selected_chunks[:3]:
            file_name = chunk.node.metadata.get("file_name")
            page_num = chunk.node.metadata.get("page_number")
            score = chunk.score if chunk.score is not None else 0.0
            top_sources.append(f"{file_name} p.{page_num} ({score:.3f})")

        print(f"[{status}] {case['id']} ({case['category']}) | Top Chunks: {top_sources}")
        if missing:
            print(f"       Query viết lại: {search_query}")
            print(f"       Thiếu từ khóa kỳ vọng: {missing}")

    total = len(retrieval_cases)
    hit_rate = (passed / total * 100.0) if total else 0.0
    print(f"\nKết quả Retrieval Hit Rate (Hybrid + Rerank): {passed}/{total} ({hit_rate:.1f}%)")


if __name__ == "__main__":
    evaluate_retrieval()
