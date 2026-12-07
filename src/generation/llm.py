"""Luồng xử lý RAG cốt lõi theo mô hình Async Event Loop:
- Tác vụ chờ mạng (gọi Gemini) chạy bất đồng bộ bằng `await` trên Event Loop, không tốn thread.
- Tác vụ tính toán nặng trên máy (Embed CPU + Rerank GPU 4 GB) đẩy sang worker thread
  bằng `anyio.to_thread.run_sync` để KHÔNG chặn Event Loop chính.
"""

import logging
import os
import threading
from collections.abc import AsyncIterator
from contextlib import aclosing
from functools import lru_cache

import anyio
from cachetools import TTLCache
from dotenv import load_dotenv
from google.genai import types
from llama_index.core.base.llms.generic_utils import messages_to_history_str
from llama_index.core.llms import ChatMessage, ChatResponse, MessageRole
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.schema import MetadataMode, NodeWithScore
from llama_index.llms.google_genai import GoogleGenAI

from src.generation.prompt import CONDENSE_PROMPT, CONTEXT_PROMPT, SYSTEM_PROMPT
from src.retrieval.retrieval import get_retrieval_components

logger = logging.getLogger(__name__)

# Bộ nhớ lịch sử theo từng phiên chat, tự hết hạn sau 30 phút (1800 giây) không hoạt động.
session_memories = TTLCache(maxsize=500, ttl=1800)

# Bảo vệ tài nguyên máy khi nhiều người hỏi cùng lúc trên nhiều worker thread:
# - _init_lock: đảm bảo model Embedding/Reranker chỉ khởi tạo đúng 1 lần.
# - _retrieve_semaphore: giới hạn tối đa 2 luồng chạy Embed/BM25 trên CPU cùng lúc (tránh CPU 100%).
# - _rerank_lock: chỉ cho phép 1 luồng dùng GPU 4 GB tại 1 thời điểm (tránh lỗi CUDA Out of Memory).
_init_lock = threading.Lock()
_retrieve_semaphore = threading.Semaphore(2)
_rerank_lock = threading.Lock()


@lru_cache(maxsize=1)
def get_gemini_client() -> GoogleGenAI:
    """Khởi tạo Gemini client một lần (temperature=0.15 để đảm bảo độ chính xác y khoa)."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    return GoogleGenAI(
        model="gemini-2.5-flash",
        api_key=api_key,
        temperature=0.15,
        max_tokens=4096,
        max_retries=0,
        http_options=types.HttpOptions(
            timeout=60000,
            retry_options=types.HttpRetryOptions(attempts=2, max_delay=4),
        ),
    )


def _build_rewrite_prompt(chat_history: list[ChatMessage], question: str) -> str:
    """Tạo prompt viết lại câu hỏi (luôn chạy kể cả lượt 1 để ánh xạ ngôn ngữ bình dân -> từ khóa chuẩn)."""
    if chat_history:
        history_str = messages_to_history_str(chat_history)
    else:
        history_str = "Chưa có lịch sử trò chuyện."
    return CONDENSE_PROMPT.format(chat_history=history_str, question=question)


def rewrite_query_sync(
    gemini_client: GoogleGenAI, chat_history: list[ChatMessage], question: str
) -> str:
    """Bản đồng bộ viết lại câu hỏi (dùng cho script đánh giá eval_retrieval.py)."""
    rewrite_prompt = _build_rewrite_prompt(chat_history, question)
    try:
        rewritten = str(gemini_client.complete(rewrite_prompt)).strip()
        if rewritten:
            return rewritten
        return question
    except Exception:
        logger.warning("Không viết lại được truy vấn, dùng nguyên câu hỏi gốc.", exc_info=True)
        return question


async def rewrite_query_async(
    gemini_client: GoogleGenAI, chat_history: list[ChatMessage], question: str
) -> str:
    """Bản bất đồng bộ viết lại câu hỏi: dùng `await acomplete` để chờ mạng Gemini ngay trên Event Loop."""
    rewrite_prompt = _build_rewrite_prompt(chat_history, question)
    try:
        rewritten = str(await gemini_client.acomplete(rewrite_prompt)).strip()
        if rewritten:
            return rewritten
        return question
    except Exception:
        logger.warning("Không viết lại được truy vấn, dùng nguyên câu hỏi gốc.", exc_info=True)
        return question


def _retrieve_and_rerank(search_query: str) -> list[NodeWithScore]:
    """Chạy Hybrid Retrieval (CPU) và Rerank (GPU) bên trong worker thread để không chặn Event Loop."""
    with _init_lock:
        hybrid_retriever, reranker = get_retrieval_components()

    # Tối đa 2 luồng tìm kiếm CPU cùng lúc để máy không bị quá tải CPU.
    with _retrieve_semaphore:
        retrieved_chunks = hybrid_retriever.retrieve(search_query)

    # Từng luồng vào GPU 4 GB một để không tràn VRAM.
    with _rerank_lock:
        return reranker.postprocess_nodes(retrieved_chunks, query_str=search_query)


async def generate_answer(
    session_id: str, question: str
) -> tuple[AsyncIterator[str], list[NodeWithScore]]:
    """Xử lý 1 lượt hỏi đáp RAG bất đồng bộ; trả về (luồng từng chữ, danh sách nguồn tham khảo)."""
    # 1. Kiểm tra đầu vào.
    user_question = question.strip()
    if not session_id or len(session_id) > 128:
        raise ValueError("Session ID phải có nội dung và không quá 128 ký tự.")
    if not user_question or len(user_question) > 4000:
        raise ValueError("Câu hỏi phải có nội dung và không quá 4000 ký tự.")

    # 2. Lấy lịch sử phiên và Gemini client đã cache.
    session_memory = session_memories.get(session_id)
    if session_memory is None:
        session_memory = ChatMemoryBuffer.from_defaults(token_limit=3000)
    chat_history = session_memory.get(input=user_question)
    gemini_client = get_gemini_client()

    # 3. Viết lại truy vấn bằng `await` trên Event Loop (không tốn thread lúc chờ mạng Gemini).
    search_query = await rewrite_query_async(gemini_client, chat_history, user_question)

    # 4. Đẩy tác vụ nặng CPU/GPU (Vector + BM25 + Rerank) sang worker thread -> Event Loop luôn rảnh.
    selected_chunks = await anyio.to_thread.run_sync(_retrieve_and_rerank, search_query)

    # 5. Ghép ngữ cảnh từ top 5 chunks và mở luồng trả lời bất đồng bộ từ Gemini.
    context_parts: list[str] = []
    for chunk in selected_chunks:
        context_parts.append(chunk.node.get_content(metadata_mode=MetadataMode.LLM))
    context_text = "\n\n---\n\n".join(context_parts)

    context_prompt = CONTEXT_PROMPT.format(context_str=context_text)
    user_message = ChatMessage(role=MessageRole.USER, content=user_question)
    answer_messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=f"{SYSTEM_PROMPT}\n\n{context_prompt}"),
        *chat_history,
        user_message,
    ]
    gemini_stream = await gemini_client.astream_chat(answer_messages)

    async def stream_tokens() -> AsyncIterator[str]:
        """Đọc từng mảnh văn bản từ Gemini trên Event Loop; tự đóng stream nếu client ngắt kết nối."""
        last_reply: ChatResponse | None = None
        # `aclosing` đảm bảo đóng kết nối Gemini sạch sẽ ngay cả khi người dùng tắt tab giữa chừng.
        async with aclosing(gemini_stream):
            async for reply in gemini_stream:
                last_reply = reply
                token = reply.delta or ""
                if token:
                    yield token

        # 6. Chỉ lưu lịch sử và gia hạn phiên sau khi trả lời hoàn tất thành công.
        if last_reply is not None:
            session_memory.put(user_message)
            session_memory.put(last_reply.message)
            session_memories[session_id] = session_memory

    return stream_tokens(), selected_chunks
