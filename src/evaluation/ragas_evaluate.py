r"""BƯỚC 2 - Chấm điểm câu trả lời bằng hàm evaluate() chuẩn của thư viện RAGAS.

Luồng chạy:
    rag_answers.json -> EvaluationDataset -> ragas.evaluate(4 tiêu chí) -> ragas_scores.csv

4 tiêu chí đánh giá (thang 0 -> 1, càng cao càng tốt):
    1. Context Precision : Đoạn tài liệu đúng có nằm ở đầu danh sách không?
    2. Context Recall    : Tài liệu tìm được có đủ ý như đáp án chuẩn không?
    3. Faithfulness      : Câu trả lời có trung thực, không bịa ngoài tài liệu không?
    4. Answer Relevancy  : Câu trả lời có đúng trọng tâm câu hỏi không?

Chạy từ thư mục gốc dự án:
    .\.venv\Scripts\python.exe src/evaluation/ragas_evaluate.py
"""
import json
import os
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from openai import AsyncOpenAI
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.dataset_schema import EvaluationResult
from ragas.llms import llm_factory
from ragas.metrics._answer_relevance import ResponseRelevancy
from ragas.metrics._context_precision import LLMContextPrecisionWithReference
from ragas.metrics._context_recall import LLMContextRecall
from ragas.metrics._faithfulness import Faithfulness

# --- KHỐI 1: Cấu hình đường dẫn dữ liệu ---
INPUT_PATH = Path("data/evaluation/rag_answers.json")
OUTPUT_CSV = Path("data/evaluation/ragas_scores.csv")


def main() -> None:
    # --- KHỐI 2: Đọc file kết quả từ Bước 1 và nạp vào EvaluationDataset của RAGAS ---
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Chưa có file {INPUT_PATH}. Hãy chạy src/evaluation/generate_answers.py trước."
        )
    samples = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    dataset = EvaluationDataset.from_list(samples)

    # --- KHỐI 3: Khởi tạo LLM giám khảo (GPT) và Embedding tiếng Việt cho RAGAS ---
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY") or ""
    judge_llm = llm_factory(
        "gpt-6.1-terra",
        client=AsyncOpenAI(api_key=api_key, timeout=180.0, max_retries=3),
        max_tokens=16384,
    )
    embeddings = HuggingFaceEmbeddings(
        model_name="AITeamVN/Vietnamese_Embedding_v2",
        model_kwargs={"device": "cpu"},  # Chạy trên CPU để không tranh VRAM GPU 4 GB.
    )

    # --- KHỐI 4: Khai báo 4 tiêu chí có sẵn của thư viện RAGAS ---
    metrics = [
        LLMContextPrecisionWithReference(),  # 1. Context Precision
        LLMContextRecall(),                  # 2. Context Recall
        Faithfulness(),                      # 3. Faithfulness
        ResponseRelevancy(),                 # 4. Answer Relevancy
    ]

    # --- KHỐI 5: Gọi hàm evaluate() chuẩn của RAGAS để tự động chấm toàn bộ tập dữ liệu ---
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=judge_llm,
        embeddings=embeddings,
        run_config=RunConfig(max_workers=8, max_retries=5, max_wait=60, timeout=180),
    )
    if not isinstance(result, EvaluationResult):
        raise TypeError("RAGAS không trả về đối tượng EvaluationResult.")

    # --- KHỐI 6: Xuất kết quả sang DataFrame, gắn mã câu hỏi (id), in và lưu CSV ---
    score_cols = [
        "llm_context_precision_with_reference",
        "context_recall",
        "faithfulness",
        "answer_relevancy",
    ]
    df = pd.DataFrame(result.to_pandas()[score_cols])
    df.columns = ["context_precision", "context_recall", "faithfulness", "answer_relevancy"]
    df.insert(0, "id", [s["id"] for s in samples])
    df.insert(1, "group", [s.get("group", "") for s in samples])

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    print("\n=== KẾT QUẢ CHẤM ĐIỂM RAGAS (THANG 0 -> 1) ===")
    print(df.to_string(index=False))
    print("\n--- Điểm trung bình ---")
    for col in ["context_precision", "context_recall", "faithfulness", "answer_relevancy"]:
        print(f"  {col:<20}: {df[col].mean():.4f}")
    print(f"\nĐã lưu bảng điểm tại {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
