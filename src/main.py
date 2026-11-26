"""CLI: mở phiên -> nhận câu hỏi -> chạy RAG -> hiển thị câu trả lời và nguồn."""

import sys
import uuid
from pathlib import Path

from llama_index.core.chat_engine.types import StreamingAgentChatResponse

# Hỗ trợ cả `python src/main.py` và `python -m src.main`.
SRC_DIR = str(Path(__file__).resolve().parent)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from generation.llm import generate_answer


def read_question() -> str | None:
    """Bỏ qua câu hỏi trống; trả về None khi người dùng gõ 'q'."""
    while True:
        question = input("Sinh viên: ").strip()
        if question.lower() == "q":
            return None
        if question:
            return question


def run_rag(session_id: str, question: str) -> StreamingAgentChatResponse:
    """Gọi pipeline RAG; để ngoại lệ truyền ra nếu xử lý thất bại.

    generate_answer thực hiện theo thứ tự:
    kiểm tra đầu vào -> lấy lịch sử -> viết lại truy vấn nếu cần
    -> truy xuất hybrid -> rerank -> ghép ngữ cảnh -> sinh câu trả lời
    -> lưu lịch sử sau khi đọc hết stream.
    """
    return generate_answer(session_id=session_id, question=question)


def display_answer(response: StreamingAgentChatResponse) -> None:
    """Hiển thị câu trả lời cùng các nguồn đã truy xuất."""
    print("\nBot: ", end="", flush=True)
    for delta in response.response_gen:
        print(delta, end="", flush=True)
    print("\n")
    print("--- Nguồn tham khảo ---")
    for i, node in enumerate(response.source_nodes, 1):
        page = node.metadata.get("page_number", "?")
        file_name = node.metadata.get("file_name", "?")
        score = f"{node.score:.4f}" if node.score is not None else "N/A"
        print(f"[{i}] Trang {page} ({file_name}) | Điểm Rerank: {score}")
    print("-" * 40 + "\n")


def main() -> None:
    # 1. Mở phiên hội thoại; các lượt hỏi dùng chung session_id.
    session_id = str(uuid.uuid4())
    print(f"=== CHATBOT QUY CHẾ HỌC VỤ (Session: {session_id[:8]}) ===")
    print("Gõ 'q' để thoát.\n")

    while True:
        # 2. Nhận câu hỏi; kết thúc phiên nếu người dùng gõ 'q'.
        question = read_question()
        if question is None:
            break

        # 3. Chạy pipeline RAG cho câu hỏi trong phiên hiện tại.
        response = run_rag(session_id, question)

        # 4. Hiển thị câu trả lời và nguồn tham khảo.
        display_answer(response)


if __name__ == "__main__":
    main()
