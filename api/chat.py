"""Tầng Controller / Router (REST API v1): nhận request, gọi Service và trả mã HTTP."""

from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Response, status
from fastapi.sse import EventSourceResponse

from api.schemas import ChatRequest
from api.service import delete_session, stream_chat

router = APIRouter(prefix="/api/v1", tags=["Nutrition Chatbot"])


@router.post("/chat/stream", response_class=EventSourceResponse, summary="Hỏi đáp dạng streaming (SSE)")
async def create_chat_stream(payload: ChatRequest) -> AsyncIterator[dict[str, Any]]:
    session_id = str(payload.session_id or uuid4())
    async for event in stream_chat(session_id, payload.question):
        yield event


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Xóa phiên hội thoại")
async def remove_session(session_id: UUID) -> Response:
    if not delete_session(str(session_id)):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Không tìm thấy phiên hội thoại.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
