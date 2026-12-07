// Client gọi API /api/v1/chat/stream (POST) và đọc luồng sự kiện SSE trả về.
// Callback `onEvent` lần lượt nhận các sự kiện: `session`, `token`, `done`.
// Mọi lỗi mạng, lỗi HTTP hoặc sự kiện `error` từ server đều được ném ra để UI xử lý tập trung.
export async function streamChat(payload, onEvent) {
  // ===========================================================================
  // 1. GỬI YÊU CẦU POST /api/v1/chat/stream VÀ KIỂM TRA PHẢN HỒI HTTP
  // ===========================================================================
  const response = await fetch("/api/v1/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const data = await response.json().catch(() => null);
    const message = typeof data?.detail === "string" ? data.detail
      : response.status === 422 ? "Câu hỏi chưa hợp lệ. Hãy nhập từ 1 đến 4.000 ký tự."
      : "Chưa thể gửi câu hỏi. Vui lòng thử lại sau ít phút.";
    throw new Error(message);
  }
  if (!response.body) throw new Error("Chưa nhận được luồng trả lời. Vui lòng thử lại.");

  // ===========================================================================
  // 2. KHỞI TẠO BỘ ĐỌC STREAM VÀ BIẾN TRẠNG THÁI PARSER SSE
  // ===========================================================================
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let dataLines = [];
  let completed = false;

  // ===========================================================================
  // 3. PHÂN TÍCH JSON VÀ KIỂM TRA HỢP LỆ TỪNG SỰ KIỆN SSE
  // ===========================================================================
  function processEvent(data) {
    let event;
    try {
      event = JSON.parse(data);
    } catch {
      throw new Error("Luồng trả lời chưa hợp lệ. Vui lòng thử lại.");
    }
    if (event?.type === "error") {
      throw new Error(typeof event.message === "string" ? event.message : "Không thể hoàn tất câu trả lời. Vui lòng thử lại.");
    }
    const valid = (event?.type === "session" && typeof event.session_id === "string")
      || (event?.type === "token" && typeof event.content === "string")
      || (event?.type === "done" && Array.isArray(event.sources));
    if (!valid) throw new Error("Luồng trả lời chưa hợp lệ. Vui lòng thử lại.");
    completed = event.type === "done";
    onEvent(event);
  }

  // ===========================================================================
  // 4. GOM CÁC DÒNG `data:` THEO CHUẨN SSE CHO ĐẾN KHI GẶP DÒNG TRỐNG
  // ===========================================================================
  function processLine(line) {
    line = line.replace(/\r$/, "");
    // Một dòng trống kết thúc sự kiện; bỏ qua comment keep-alive và các trường khác.
    if (line === "") {
      if (dataLines.length) processEvent(dataLines.join("\n"));
      dataLines = [];
    } else if (line === "data" || line.startsWith("data:")) {
      dataLines.push(line.slice(5).replace(/^ /, ""));
    }
  }

  // ===========================================================================
  // 5. ĐỌC TỪNG GÓI DỮ LIỆU TỪ STREAM VÀ DỌN DẸP KẾT NỐI KHI KẾT THÚC
  // ===========================================================================
  try {
    while (!completed) {
      const { value, done } = await reader.read();
      // stream:true giữ nguyên ký tự tiếng Việt bị chia giữa hai gói mạng.
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
      let newline;
      while (!completed && (newline = buffer.indexOf("\n")) !== -1) {
        processLine(buffer.slice(0, newline));
        buffer = buffer.slice(newline + 1);
      }
      if (done) break;
    }
    if (!completed) {
      throw new Error("Kết nối bị gián đoạn trước khi trả lời xong. Vui lòng thử lại câu hỏi.");
    }
  } finally {
    // Kết thúc cả khi callback hoặc luồng báo lỗi, không để reader giữ kết nối.
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

export async function deleteSession(sessionId) {
  if (!sessionId) return;
  await fetch(`/api/v1/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  }).catch(() => {});
}
