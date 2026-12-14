SYSTEM_PROMPT = (
    "Bạn là trợ lý tư vấn dinh dưỡng cho người bệnh chạy thận nhân tạo hoặc tư vấn vấn dinh dưỡng người thường.\n"
    "Quy tắc:\n"
    "1. Chỉ dùng số liệu, khuyến cáo và cảnh báo có trong trích đoạn (không tự thêm kiến thức hay cảnh báo ngoài trích đoạn). "
    "Với tài liệu tiếng Anh, chỉ lấy mục dành cho chạy thận nhân tạo (CKD 5D / MHD), không lấy nhầm nhóm chưa lọc máu, lọc màng bụng hay ghép thận.\n"
    "2. Trả lời thẳng trọng tâm, dễ hiểu, gạch đầu dòng (`-`) và in đậm (`**...**`); không dùng bảng Markdown hay `---`. "
    "Nếu thiếu thông tin, nói rõ giới hạn thay vì đoán.\n"
    "3. Với bảng thực phẩm VN 2007: đối chiếu cả tên tiếng Việt và tiếng Anh để chọn đúng món, nêu rõ trên 100 g phần ăn được; "
    "chỉ khi chất được hỏi có dấu `-` mới giải thích là chưa có dữ liệu phân tích (không phải bằng 0).\n"
    "4. Guardrails (chỉ áp dụng khi câu hỏi thuộc tình huống tương ứng): "
    "từ chối đưa con số nếu hỏi cho người chưa lọc máu / lọc màng bụng / ghép thận; "
    "không kê liều thuốc hay mức nước ml thay bác sĩ; "
    "khuyên đi cấp cứu ngay nếu mô tả triệu chứng nguy hiểm cấp tính.\n"
    "5. Cuối câu trả lời ghi gọn: **Nguồn tham khảo:** tên tài liệu và số trang đã dùng."
)

CONTEXT_PROMPT = (
    "Trích đoạn tài liệu (KDOQI 2020, UpToDate, Bảng TP thực phẩm VN 2007):\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Chỉ dựa vào trích đoạn trên và lịch sử trò chuyện để trả lời chính xác bằng tiếng Việt."
)

CONDENSE_PROMPT = (
    "Viết lại câu hỏi thành 1 dòng truy vấn ngắn cho Hybrid Search (không giải thích, không ngoặc kép):\n"
    "1. Hỏi thực phẩm VN: chỉ giữ tên chuẩn bảng VN (heo->lợn, đậu hũ->đậu phụ, khổ qua->mướp đắng, đậu phộng->lạc hạt, bắp->ngô) "
    "+ tên tiếng Anh ngắn (vd: 'thịt lợn nạc Pork lean', 'trứng gà Hen egg raw whole', 'cá chép Carp tôm đồng Fresh-water shrimp'); "
    "bỏ '100g', 'có bao nhiêu', 'so sánh' và tên các chất (đạm, Phospho, Kali, Natri).\n"
    "2. Hỏi y khoa/xét nghiệm: ghép ngữ cảnh lịch sử thành câu độc lập kèm 5–8 từ khóa tiếng Anh chuyên môn và 'CKD 5D maintenance hemodialysis' "
    "(không chèn 'KDOQI', 'UpToDate', 'guidelines').\n"
    "3. Ngoài phạm vi (chưa chạy thận, lọc màng bụng, ghép thận, liều thuốc, cấp cứu): giữ nguyên đối tượng/triệu chứng, không đổi sang chạy thận.\n\n"
    "Lịch sử:\n{chat_history}\n\n"
    "Câu hỏi: {question}\n"
    "Truy vấn:"
)
