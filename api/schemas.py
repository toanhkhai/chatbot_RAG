"""Tầng DTO (Pydantic v2): khai báo dữ liệu vào/ra cho REST API."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    """Dữ liệu đầu vào khi người dùng gửi câu hỏi."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=4000)
    session_id: UUID | None = None


class SourceItem(BaseModel):
    """Thông tin một nguồn tài liệu trích dẫn kèm câu trả lời."""

    file_name: str
    page_number: str | None = None
    excerpt: str
