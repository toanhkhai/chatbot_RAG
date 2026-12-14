r"""BƯỚC 1 - Hỏi chatbot 50 câu trong Golden Dataset và lưu kết quả cho RAGAS.

Luồng chạy:
    golden_dataset.json -> gọi generate_answer() trong llm.py -> lưu rag_answers.json

Chạy từ thư mục gốc dự án:
    .\.venv\Scripts\python.exe src/evaluation/generate_answers.py
"""

import asyncio
import json
import sys
import uuid
from pathlib import Path

# Cho phép import `src.*` khi chạy trực tiếp file này.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from llama_index.core.schema import MetadataMode

from src.generation.llm import generate_answer

# --- KHỐI 1: Cấu hình đường dẫn ---
GOLDEN_PATH = Path("src/evaluation/golden_dataset.json")
OUTPUT_PATH = Path("data/evaluation/rag_answers.json")


async def main() -> None:
    # --- KHỐI 2: Đọc bộ câu hỏi mẫu (Golden Dataset) ---
    cases = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    results = []

    # --- KHỐI 3: Lần lượt gọi hàm generate_answer() của llm.py cho từng câu ---
    for case in cases:
        print(f"Đang hỏi {case['id']}: {case['question']}", flush=True)
        token_stream, chunks = await generate_answer(str(uuid.uuid4()), case["question"])

        # Gom từng mảnh chữ (token) thành câu trả lời hoàn chỉnh.
        answer = ""
        async for token in token_stream:
            answer = answer + token

        # Lấy nội dung văn bản của các đoạn tài liệu đã truy xuất.
        contexts = [chunk.node.get_content(metadata_mode=MetadataMode.LLM) for chunk in chunks]

        # Lưu đúng tên cột mà thư viện RAGAS yêu cầu.
        results.append(
            {
                "id": case["id"],
                "group": case["group"],
                "user_input": case["question"],
                "reference": case["reference"],
                "response": answer,
                "retrieved_contexts": contexts,
            }
        )

    # --- KHỐI 4: Ghi toàn bộ kết quả ra file JSON cho Bước 2 ---
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã lưu {len(results)} câu trả lời tại {OUTPUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
