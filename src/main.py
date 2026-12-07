"""Giao diện dòng lệnh (CLI) để hỏi đáp trực tiếp với chatbot RAG."""

import asyncio
import sys
import uuid
from pathlib import Path

# Hỗ trợ cả `python src/main.py` và `python -m src.main`.
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.generation.llm import generate_answer


async def main() -> None:
    # 1. Tạo mã phiên hội thoại (dùng chung để chatbot nhớ ngữ cảnh giữa các câu hỏi).
    session_id = str(uuid.uuid4())
    print(f"=== CHATBOT TƯ VẤN DINH DƯỠNG NGƯỜI CHẠY THẬN NHÂN TẠO (Session: {session_id[:8]}) ===")
    print("Lưu ý: Thông tin mang tính tham khảo, chỉ áp dụng cho người chạy thận nhân tạo chu kỳ.")
    print("Gõ 'q' để thoát.\n")

    # 2. Vòng lặp nhận câu hỏi từ người dùng.
    while True:
        question = input("Người dùng: ").strip()
        if not question:
            continue
        if question.lower() == "q":
            break

        # 3. Gọi pipeline RAG bất đồng bộ và in từng mảnh văn bản dạng stream.
        token_stream, source_nodes = await generate_answer(
            session_id=session_id,
            question=question,
        )
        print("\nBot: ", end="", flush=True)
        async for token in token_stream:
            print(token, end="", flush=True)

        # 4. In danh sách nguồn tài liệu tham khảo đã dùng.
        print("\n\n--- Nguồn tham khảo ---")
        for i, node in enumerate(source_nodes, 1):
            page = node.metadata.get("page_number", "?")
            file_name = node.metadata.get("file_name", "?")
            if node.score is not None:
                score = f"{node.score:.4f}"
            else:
                score = "N/A"
            print(f"[{i}] Trang {page} ({file_name}) | Điểm Rerank: {score}")
        print("-" * 40 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
