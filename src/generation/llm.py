"""Luồng xử lý RAG: viết lại câu hỏi -> tìm kiếm & rerank -> sinh câu trả lời -> lưu lịch sử."""
import asyncio
import logging
import os
from collections.abc import AsyncIterator
from functools import lru_cache
from cachetools import TTLCache
from dotenv import load_dotenv
from fastapi.concurrency import run_in_threadpool
from llama_index.core.base.llms.generic_utils import messages_to_history_str
from llama_index.core.llms import ChatMessage, ChatResponse, MessageRole
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.schema import MetadataMode, NodeWithScore
from llama_index.llms.openai import OpenAI
from src.generation.prompt import CONDENSE_PROMPT, CONTEXT_PROMPT, SYSTEM_PROMPT
from src.retrieval.retrieval import get_retrieval_components

logger = logging.getLogger(__name__)

# Lưu lịch sử riêng cho từng phiên chat (tối đa 500 phiên, tự xóa sau 30 phút = 1800 giây).
session_memories = TTLCache(maxsize=500, ttl=1800)

# Khóa async của Python: chỉ cho phép 1 yêu cầu chạy tìm kiếm/rerank trên GPU 4 GB tại một thời điểm.
gpu_lock = asyncio.Lock()

# Khởi tạo kết nối OpenAI (chỉ tạo 1 lần nhờ @lru_cache)
@lru_cache(maxsize=1)
def get_llm_client() -> OpenAI:
    """Tạo client OpenAI bằng lớp OpenAI có sẵn của LlamaIndex."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    return OpenAI(
        model="gpt-6-luna",
        api_key=api_key,
        temperature=0.5,
        max_tokens=4096,
        timeout=60.0,
        max_retries=2,
    )


# Viết lại câu hỏi (Query Rewriting) trước khi tìm kiếm
async def rewrite_question(llm_client: OpenAI,chat_history: list[ChatMessage],question: str) -> str:
    if len(chat_history) > 0:
        history_text = messages_to_history_str(chat_history)
    else:
        history_text = "Chưa có lịch sử trò chuyện."

    rewrite_prompt = CONDENSE_PROMPT.format(
        chat_history=history_text,
        question=question,
    )

    try:
        response = await llm_client.acomplete(rewrite_prompt)
        rewritten_text = str(response).strip()
        if rewritten_text != "":
            return rewritten_text
        return question
    except Exception:
        logger.warning("Không viết lại được câu hỏi, dùng lại câu hỏi gốc.", exc_info=True)
        return question


# Truy xuất tài liệu (Hybrid Search + Rerank trên GPU)
def search_and_rerank(search_query: str) -> list[NodeWithScore]:
    """Tìm top 10 đoạn bằng Hybrid Search rồi Rerank chọn top 5; tách theo doc_type nếu là câu hỏi ghép."""
    retrievers, reranker = get_retrieval_components()

    # Nếu câu hỏi ghép cả thực phẩm và lâm sàng (ngăn bởi '|'), lấy 3 đoạn thực phẩm + 2 đoạn lâm sàng.
    if "|" in search_query:
        food_part, clinical_part = [part.strip() for part in search_query.split("|", 1)]
        if food_part and clinical_part:
            food_hits = retrievers["food"].retrieve(food_part)
            food_top = reranker.postprocess_nodes(food_hits, query_str=food_part)[:3]

            clinical_hits = retrievers["clinical"].retrieve(clinical_part)
            clinical_top = reranker.postprocess_nodes(clinical_hits, query_str=clinical_part)[:2]
            return food_top + clinical_top

    # Luồng tiêu chuẩn: Hybrid Search trên toàn kho (top 10) -> Rerank (top 5).
    retrieved_chunks = retrievers["all"].retrieve(search_query)
    return reranker.postprocess_nodes(retrieved_chunks, query_str=search_query)


# Hàm chính xử lý 1 lượt hỏi đáp RAG.
async def generate_answer(session_id: str,question: str) -> tuple[AsyncIterator[str], list[NodeWithScore]]:
    # --- Bước 1: Kiểm tra đầu vào hợp lệ ---
    user_question = question.strip()
    if session_id == "" or len(session_id) > 128:
        raise ValueError("Session ID không được rỗng và không quá 128 ký tự.")
    if user_question == "" or len(user_question) > 4000:
        raise ValueError("Câu hỏi không được rỗng và không quá 4000 ký tự.")

    # --- Bước 2: Lấy lịch sử chat của phiên (nếu là phiên mới thì tạo bộ nhớ mới) ---
    session_memory = session_memories.get(session_id)
    if session_memory is None:
        session_memory = ChatMemoryBuffer.from_defaults(token_limit=3000)

    chat_history = session_memory.get(input=user_question)
    llm_client = get_llm_client()

    # --- Bước 3: Viết lại câu hỏi bằng LLM để tối ưu cho bước tìm kiếm ---
    search_query = await rewrite_question(llm_client, chat_history, user_question)

    # --- Bước 4: Đẩy việc tìm kiếm & rerank sang threadpool của FastAPI (không làm đơ server) ---
    async with gpu_lock:
        selected_chunks = await run_in_threadpool(search_and_rerank, search_query)

    # --- Bước 5: Ghép 5 đoạn tài liệu thành ngữ cảnh + lắp danh sách tin nhắn gửi OpenAI ---
    context_parts: list[str] = []
    for chunk in selected_chunks:
        chunk_text = chunk.node.get_content(metadata_mode=MetadataMode.LLM)
        context_parts.append(chunk_text)
    context_text = "\n\n---\n\n".join(context_parts)

    system_content = SYSTEM_PROMPT + "\n\n" + CONTEXT_PROMPT.format(context_str=context_text)
    system_message = ChatMessage(role=MessageRole.SYSTEM, content=system_content)
    user_message = ChatMessage(role=MessageRole.USER, content=user_question)

    messages: list[ChatMessage] = []
    messages.append(system_message)
    messages.extend(chat_history)
    messages.append(user_message)

    # Mở luồng trả lời bất đồng bộ (streaming) từ OpenAI.
    llm_stream = await llm_client.astream_chat(messages)

    # --- Bước 6: Đọc từng mảnh chữ trả về cho Web UI và lưu lịch sử khi trả lời xong ---
    async def stream_tokens() -> AsyncIterator[str]:
        last_reply: ChatResponse | None = None

        async for reply in llm_stream:
            last_reply = reply
            if reply.delta is not None and reply.delta != "":
                yield reply.delta

        # Chỉ lưu lịch sử hội thoại sau khi model trả lời hoàn tất.
        if last_reply is not None:
            session_memory.put(user_message)
            session_memory.put(last_reply.message)
            session_memories[session_id] = session_memory

    return stream_tokens(), selected_chunks
