# Chương 1: Giới thiệu

## 1.1. Đặt vấn đề và bối cảnh ứng dụng
Trong thương mại điện tử trực tuyến (livestream e-commerce), người mua liên tục gửi các bình luận ngắn chứa nhiều ký hiệu đặc thù tiếng Việt như giá rút gọn (`149k`, `275k/thùng`), tỷ lệ khuyến mãi (`-43%`), số đo cơ thể (`1m70`, `65kg`, `sz XL`), quy cách đóng gói nông sản (`500g`, `5kg`), chứng nhận chất lượng (`OCOP 4 sao`, `VietGAP`) và từ viết tắt (`fs`, `bn`, `ko`, `đc`). Việc xây dựng một trợ lý ảo phản hồi tức thì bằng cả văn bản, giọng nói tiếng Việt và hình ảnh nhân vật 2D đồng bộ khẩu hình ngay trên **một máy tính cá nhân cục bộ (Local Multimodal AI)** đặt ra ba thách thức kỹ thuật cốt lõi:

1. **Ngăn chặn ảo giác thông số (Fact Hallucination):** Các mô hình ngôn ngữ nhỏ (SLM `1B–3B` tham số) khi sinh tự do có thể báo sai giá khuyến mãi, tư vấn sai kích cỡ ngoài bảng chuẩn hoặc tự gán chứng nhận/báo giá cho sản phẩm đã hết hạn cập nhật (`valid_until`).
2. **Chuẩn hóa ngữ âm tiếng Việt thương mại điện tử cho TTS:** Nếu đưa trực tiếp chuỗi chứa chữ số, dấu gạch chéo (`/thùng`, `anh/chị`), khoảng số (`48-78kg`, `20-25 độ C`) hoặc từ viết tắt vào mô hình tổng hợp tiếng nói (TTS), hệ thống phát âm dễ đọc sai hoặc bỏ sót thông tin.
3. **Ngân sách tài nguyên và độ trễ đa phương thức:** Đồng bộ hóa cả ba mô hình học sâu (SLM + TTS + 2D Lip-Sync) trên một thiết bị cục bộ đòi hỏi phân tải hợp lý giữa GPU/NPU và CPU để tránh tràn bộ nhớ và giữ thời gian sẵn sàng âm thanh ở mức tương tác trực tiếp (`< 2.0 giây`).

## 1.2. Mục tiêu và phạm vi nghiên cứu
Đề tài tập trung thiết kế, hiện thực hóa và đánh giá định lượng kiến trúc **Golden Stack v2.0** vận hành độc lập trên máy cá nhân với một lõi xử lý dùng chung cho **hai miền kịch bản** được cấu hình hoàn toàn qua tệp YAML/JSON:
- **Miền 1 — Bán hàng Thời trang (`configs/domains/fashion_sample.yaml`):** Tư vấn kích cỡ theo chiều cao/cân nặng, giá khuyến mãi, chất liệu và chính sách đổi trả/vận chuyển.
- **Miền 2 — Thí điểm Nông sản & Sản phẩm OCOP Đồng Nai (`configs/domains/dongnai_ocop_sample.yaml`):** Tư vấn quy cách, nguồn gốc, hạng sao OCOP/VietGAP, cách bảo quản và kiểm soát chặt thời hạn hiệu lực dữ liệu giá (`valid_until`) trên bộ hồ sơ mẫu gắn nhãn minh bạch (`is_sample_data: true`).

**Giới hạn phạm vi:** Hệ thống là nguyên mẫu nghiên cứu chạy hoàn chỉnh trên **01 máy tính cá nhân** (hỗ trợ chế độ 100% offline và tùy chọn mở đường hầm HTTPS tạm thời để trình diễn từ xa); không bao gồm hệ thống SaaS đa khách hàng, cổng thanh toán trực tuyến hay kết nối chốt đơn tự động vào sàn thương mại điện tử thực tế.

## 1.3. Các đóng góp kỹ thuật chính
1. **Bộ chuẩn hóa văn bản đa miền `VietEcomTextNormalizer`:** Mở rộng toàn diện số lớn tới hàng trăm triệu, số thập phân, khoảng số, ngày tháng (`DD/MM/YYYY` & `YYYY-MM-DD`), đơn vị nông sản/OCOP, danh sách kích cỡ và từ viết tắt tiếng Việt TMĐT, đưa tỷ lệ rò rỉ ký hiệu thô sang TTS từ `90.0%` về **`0.0%`** trên tập kiểm thử 180 mẫu.
2. **Kiến trúc `Pre-generation Slot Locking` kết hợp `SchemaDrivenFactSlotVerifier`:** Khóa trước sự thật từ hồ sơ JSON trước khi gọi SLM và hậu kiểm đa trường (giá `...k`/VNĐ/triệu, `%` giảm, size, quy cách đóng gói, chứng nhận `OCOP`/`VietGAP`, hạn `valid_until`), nâng độ chính xác thông số và tỷ lệ từ chối an toàn của `Qwen2.5-3B` lên **`100.0%`**.
3. **Đường ống đa phương thức phân tải bất đối xứng & giao diện hai chặng (`Two-Stage WebSocket A/V`):** Kết hợp `Ollama` (SLM lượng tử hóa `Q4_K_M`), `Piper-VN ONNX` chạy 100% CPU (`mean RTF = 0.0356`), `Wav2Lip-96 ONNX` dùng bộ đệm vùng miệng `.npz` (`32.91 FPS`, tăng `+33.8%` so với không cache) kèm mặt nạ biên mờ Gaussian/elliptical và `FFmpeg` H.264/AAC.
4. **Bộ dữ liệu & Khung thực nghiệm `Single-Factor Ablation`:** Xây dựng `1.200` mẫu hội thoại huấn luyện QLoRA và `180` mẫu kiểm thử độc lập (`0%` trùng lặp, `20%` ca bẫy từ chối an toàn) kèm công cụ đo tự động từng nhân tố.

## 1.4. Bố cục báo cáo
- **Chương 1:** Đặt vấn đề, mục tiêu, phạm vi và đóng góp của đề tài.
- **Chương 2:** Cơ sở lý thuyết về SLM/QLoRA, kiểm chứng tri thức có cấu trúc, TTS tiếng Việt và đồng bộ khẩu hình 2D.
- **Chương 3:** Phương pháp đề xuất và chi tiết kiến trúc hệ thống `viet-live-sales-local-ai` (v2.0).
- **Chương 4:** Thiết lập thực nghiệm, kết quả định lượng 3 bảng Single-Factor Ablation trên 180 mẫu và thảo luận.
- **Chương 5:** Kết luận, hạn chế hiện tại và lộ trình mở rộng thí điểm tại Đồng Nai.
