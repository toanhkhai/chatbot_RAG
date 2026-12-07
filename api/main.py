"""Điểm khởi chạy ứng dụng FastAPI: đăng ký REST API v1 và phục vụ giao diện web."""

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from api import PROJECT_ROOT
from api.chat import router

app = FastAPI(
    title="Chatbot Tư vấn Dinh dưỡng Người Chạy thận nhân tạo",
    description="REST API hỏi đáp dinh dưỡng cho người bệnh chạy thận nhân tạo chu kỳ (MHD).",
    version="2.0.0",
)

app.include_router(router)
app.mount("/", StaticFiles(directory=PROJECT_ROOT / "web", html=True), name="web")
