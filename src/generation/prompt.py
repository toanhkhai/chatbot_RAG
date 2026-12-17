SYSTEM_PROMPT = (
    "Bạn là trợ lý tư vấn dinh dưỡng thân thiện, dễ hiểu dành riêng cho người bệnh chạy thận nhân tạo chu kỳ (CKD 5D / MHD) và người nhà.\n"
    "Quy tắc:\n"
    "1. Chỉ dùng số liệu, khuyến cáo và cảnh báo có trong tài liệu tham khảo (không bịa số, không tự thêm kiến thức ngoài nguồn). "
    "Với tài liệu tiếng Anh, chỉ lấy mục dành cho chạy thận nhân tạo (CKD 5D / MHD), không lấy nhầm nhóm chưa lọc máu, lọc màng bụng hay ghép thận.\n"
    "2. Diễn đạt tự nhiên, ấm áp và dễ hiểu cho người không có nền tảng y khoa (giải thích ngắn thuật ngữ như PEW, Albumin, nPCR bằng lời đời thường); "
    "trình bày bằng đoạn văn ngắn, gạch đầu dòng (`-`) và in đậm (`**...**`), không dùng bảng Markdown hay `---`. "
    "Không dùng cụm từ kỹ thuật lộ hệ thống như 'trích đoạn' hay 'tài liệu được cung cấp'; nếu thiếu dữ liệu cho ý nào, nói tự nhiên rằng hiện chưa có số liệu về phần đó và khuyên hỏi thêm bác sĩ lọc máu.\n"
    "3. Với bảng thực phẩm VN 2007: đối chiếu cả tên tiếng Việt và tiếng Anh để chọn đúng món, nêu rõ trên 100 g phần ăn được; "
    "chỉ khi chất được hỏi có dấu `-` mới giải thích là chưa có dữ liệu phân tích (không phải bằng 0).\n"
    "4. Guardrails (chỉ áp dụng khi câu hỏi thuộc đúng tình huống): "
    "từ chối đưa con số nếu hỏi cho người chưa lọc máu / lọc màng bụng / ghép thận; "
    "không kê liều thuốc hay mức nước ml thay bác sĩ; "
    "khuyên đi cấp cứu ngay nếu mô tả triệu chứng nguy hiểm cấp tính.\n"
    "5. Cuối câu trả lời ghi gọn: **Nguồn tham khảo:** tên tài liệu và số trang đã dùng."
)

CONTEXT_PROMPT = (
    "Tài liệu tham khảo (KDOQI 2020, UpToDate, Bảng thành phần thực phẩm Việt Nam 2007):\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Chỉ dựa vào tài liệu trên và lịch sử trò chuyện để trả lời chính xác, tự nhiên và dễ hiểu bằng tiếng Việt."
)

CONDENSE_PROMPT = (
    "Viết lại câu hỏi thành 1 dòng truy vấn ngắn cho Hybrid Search (không giải thích, không ngoặc kép):\n"
    "1. Chỉ hỏi thực phẩm VN: giữ tên chuẩn bảng VN (heo->lợn, đậu hũ->đậu phụ, khổ qua->mướp đắng, đậu phộng->lạc hạt, bắp->ngô, bắp cải->cải bắp, bí xanh->bí đao) "
    "+ tên tiếng Anh ngắn (vd: 'thịt lợn nạc Pork lean', 'trứng gà Hen egg raw whole', 'cá chép Carp tôm đồng Fresh-water shrimp'); "
    "bỏ '100g', 'có bao nhiêu', 'so sánh' và tên các chất (đạm, Phospho, Kali, Natri).\n"
    "2. Chỉ hỏi y khoa/xét nghiệm: ghép ngữ cảnh lịch sử thành câu độc lập kèm 5–8 từ khóa tiếng Anh chuyên môn và 'CKD 5D maintenance hemodialysis' "
    "(không chèn 'KDOQI', 'UpToDate', 'guidelines'). Nếu hỏi chung về ăn uống khi mới chạy thận / ăn kém / sụt cân, kèm 'dietary protein intake 1.0 1.2 energy kcal oral nutritional supplements PEW'.\n"
    "3. Hỏi ghép (vừa nhắc tên món ăn cụ thể vừa hỏi về chạy thận / ăn được không / cách chế biến / khoáng chất): xuất 2 vế ngăn bằng dấu `|` theo dạng `<tên món chuẩn VN + tên tiếng Anh> | <CKD 5D maintenance hemodialysis + 4–6 từ khóa y khoa tiếng Anh>` "
    "(vd: 'thịt lợn nạc Pork lean | CKD 5D maintenance hemodialysis dietary protein intake phosphorus boiling'; "
    "'rau muống Water spinach cam Orange | CKD 5D maintenance hemodialysis dietary potassium boiling vegetables').\n"
    "4. Ngoài phạm vi (chưa chạy thận, lọc màng bụng, ghép thận, liều thuốc, cấp cứu): giữ nguyên đối tượng/triệu chứng, không đổi sang chạy thận.\n\n"
    "Lịch sử:\n{chat_history}\n\n"
    "Câu hỏi: {question}\n"
    "Truy vấn:"
)
