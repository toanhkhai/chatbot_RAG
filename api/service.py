"""Tầng Service (Nghiệp vụ): chuẩn hóa nguồn trích dẫn và gọi `generate_answer()` bất đồng bộ."""

import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from llama_index.core.schema import NodeWithScore

from api.schemas import SourceItem
from src.generation.llm import generate_answer, session_memories

logger = logging.getLogger(__name__)
DEFAULT_ERROR_MESSAGE = "Chưa thể trả lời câu hỏi. Vui lòng thử lại sau."


def _build_sources(source_nodes: list[NodeWithScore]) -> list[SourceItem]:
    """Lấy tên file, số trang và 1000 ký tự đầu của từng chunk từ LlamaIndex."""
    sources: list[SourceItem] = []
    for node in source_nodes:
        raw_name = str(node.metadata.get("file_name") or "Tài liệu dinh dưỡng chạy thận")
        page = node.metadata.get("page_number")
        if page is not None:
            page_str = str(page)
        else:
            page_str = None
        sources.append(
            SourceItem(
                file_name=Path(raw_name).name,
                page_number=page_str,
                excerpt=node.get_content()[:1000],
            )
        )
    return sources


async def stream_chat(session_id: str, question: str) -> AsyncIterator[dict[str, Any]]:
    """Gọi `await generate_answer()` trên Event Loop và đẩy dần từng sự kiện SSE về Web UI."""
    try:
        token_stream, source_nodes = await generate_answer(session_id, question)

        # Sự kiện 1: Báo mã phiên cho trình duyệt.
        yield {"type": "session", "session_id": session_id}

        # Sự kiện 2..N: Đẩy từng chữ vừa sinh từ Gemini.
        has_content = False
        async for token in token_stream:
            if token.strip():
                has_content = True
            yield {"type": "token", "content": token}

        if not has_content:
            raise ValueError("Pipeline trả về câu trả lời rỗng.")

        # Sự kiện cuối: Đính kèm danh sách nguồn tham khảo và kết thúc stream.
        sources: list[dict[str, Any]] = []
        for item in _build_sources(source_nodes):
            sources.append(item.model_dump())
        yield {"type": "done", "sources": sources}
    except Exception:
        logger.exception("Không thể trả lời câu hỏi RAG")
        yield {"type": "error", "message": DEFAULT_ERROR_MESSAGE}


def delete_session(session_id: str) -> bool:
    """Xóa lịch sử hội thoại theo mã phiên; trả về True nếu phiên tồn tại."""
    removed = session_memories.pop(session_id, None)
    return removed is not None
