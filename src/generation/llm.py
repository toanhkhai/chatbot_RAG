import os
from functools import lru_cache

from cachetools import TTLCache
from dotenv import load_dotenv
from google.genai import types
from llama_index.core.base.llms.generic_utils import messages_to_history_str
from llama_index.core.chat_engine.types import StreamingAgentChatResponse
from llama_index.core.llms import ChatMessage, ChatResponseGen, MessageRole
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.schema import MetadataMode
from llama_index.llms.google_genai import GoogleGenAI

from generation.prompt import CONDENSE_PROMPT, CONTEXT_PROMPT, SYSTEM_PROMPT
from retrieval.retrieval import get_retrieval_components

# Lịch sử riêng cho từng phiên, hết hạn sau 30 phút không có lượt trả lời mới.
session_memories = TTLCache(maxsize=500, ttl=1800)


@lru_cache(maxsize=1)
def get_gemini_client() -> GoogleGenAI:
    #Khởi tạo Gemini một lần, dùng cho viết lại truy vấn và trả lời
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    return GoogleGenAI(
        model="gemini-2.5-flash",
        api_key=api_key,
        temperature=0.5,
        max_tokens=10000,
        max_retries=0,
        http_options=types.HttpOptions(
            timeout=60000,
            retry_options=types.HttpRetryOptions(attempts=2, max_delay=4),
        ),
    )


def generate_answer(session_id: str, question: str) -> StreamingAgentChatResponse:
    """Xử lý một lượt hỏi đáp theo thứ tự các bước RAG bên dưới."""
    # 1. Kiểm tra đầu vào.
    user_question = question.strip()
    if not session_id or len(session_id) > 128:
        raise ValueError("Session ID phải có nội dung và không quá 128 ký tự.")
    if not user_question or len(user_question) > 4000:
        raise ValueError("Câu hỏi phải có nội dung và không quá 4000 ký tự.")

    # 2. Lấy lịch sử phiên và các model đã cache.
    session_memory = session_memories.get(session_id)
    if session_memory is None:
        session_memory = ChatMemoryBuffer.from_defaults(token_limit=3000)
    chat_history = session_memory.get(input=user_question)
    gemini_client = get_gemini_client()
    hybrid_retriever, reranker = get_retrieval_components()

    # 3. Nhờ gehihi viết lại câu hỏi nếu có lịch sử.
    search_query = user_question
    if chat_history:
        rewrite_prompt = CONDENSE_PROMPT.format(
            chat_history=messages_to_history_str(chat_history),
            question=user_question,
        )
        search_query = str(gemini_client.complete(rewrite_prompt))

    # 4. Tìm chunks bằng vector search + BM25; nhánh vector tự embed search_query.
    retrieved_chunks = hybrid_retriever.retrieve(search_query)

    # 5. Rerank để chọn các chunks liên quan nhất.
    selected_chunks = reranker.postprocess_nodes(retrieved_chunks, query_str=search_query)

    # 6. Ghép nội dung và metadata nguồn, rồi trả lời câu hỏi gốc.
    context_text = "\n\n".join(
        chunk.node.get_content(metadata_mode=MetadataMode.LLM)
        for chunk in selected_chunks
    )
    context_prompt = CONTEXT_PROMPT.format(context_str=context_text)
    user_message = ChatMessage(role=MessageRole.USER, content=user_question)
    answer_messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=f"{SYSTEM_PROMPT}\n\n{context_prompt}"),
        *chat_history,
        user_message,
    ]
    gemini_stream = gemini_client.stream_chat(answer_messages)

    def stream_answer() -> ChatResponseGen:
        gemini_reply = None
        for gemini_reply in gemini_stream:
            yield gemini_reply

        # 7. Chỉ lưu lịch sử và gia hạn phiên sau khi trả lời thành công.
        if gemini_reply is not None:
            session_memory.put(user_message)
            session_memory.put(gemini_reply.message)
            session_memories[session_id] = session_memory

    return StreamingAgentChatResponse(
        chat_stream=stream_answer(),
        source_nodes=selected_chunks,
        is_writing_to_memory=False,  # Lịch sử được lưu trong stream_answer.
    )
