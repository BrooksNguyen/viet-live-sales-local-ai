# Chương 3: Phương pháp đề xuất và kiến trúc hệ thống

## 3.1. Kiến trúc tổng thể và chiến lược phân tải phần cứng
Hệ thống `viet-live-sales-local-ai` (v2.0) được tổ chức thành 5 tầng tách biệt:
1. **Tầng cấu hình đa miền & đa hồ sơ phần cứng (`configs/`):** Tách rời cấu hình phần cứng (`lite_4gb`, `standard_6gb`, `cpu_fallback`, `cloud_gpu_hourly`) và cấu hình miền kịch bản (`fashion_sample.yaml`, `dongnai_ocop_sample.yaml`).
2. **Tầng tri thức có cấu trúc (`data/knowledge_base/*.json`):** Lưu trữ danh mục sản phẩm Thời trang (5 mặt hàng) và Nông sản/OCOP Đồng Nai mẫu (6 mặt hàng, gắn cờ `is_sample_data: true`, có trường `updated_at` và `valid_until`).
3. **Tầng điều phối NLP & Kiểm chứng sự thật (`src/nlp/`):** Gồm `VietnameseCommentAnalyzer`, `SchemaDrivenFactSlotVerifier` và `OllamaLocalSLM` (kết nối streaming NDJSON `/api/chat`, tự động phát hiện mô hình sẵn có và đo `TTFT` thực).
4. **Tầng chuẩn hóa ngữ âm & Tổng hợp đa phương thức (`src/preprocessing/` & `src/audio_visual/`):**
   - **CPU đảm nhiệm:** `VietEcomTextNormalizer`, `SchemaDrivenFactSlotVerifier`, `Piper-VN ONNX` (`0 MB VRAM`), ghép mặt nạ biên mờ `OpenCV` và đóng gói `FFmpeg` (`libx264` + `aac` + `yuv420p`).
   - **GPU / CoreML đảm nhiệm:** Suy luận SLM trên `Ollama` (`keep_alive = -1`, `num_ctx = 2048`, `num_predict = 64`) và suy luận theo lô `Wav2Lip-96 ONNX` (`batch_size = 4..8`).
5. **Tầng giao diện thời gian thực (`src/app/local_demo_ui.py`):** Ứng dụng `FastAPI + WebSocket + HTML5` vận hành theo mô hình **Idle Loop + Two-Stage Chunked A/V** — gửi tức thì sự kiện `text_ready` (câu trả lời đã kiểm chứng + bảng `LockedFactSlots`) trước khi đẩy sự kiện `av_ready` (luồng video nhân vật nói đồng bộ âm thanh).

## 3.2. Xây dựng bộ dữ liệu 2 miền và `VietEcomTextNormalizer`
- **Tập dữ liệu (`src/domain/dataset_builder.py`):**
  - `data/processed/test_benchmark.jsonl`: **180 mẫu kiểm thử độc lập** (`90` Thời trang + `90` OCOP Đồng Nai), trong đó có **36 mẫu (`20.0%`)** là các ca bẫy an toàn (cân nặng/chiều cao vượt bảng size chuẩn, sản phẩm hết hạn `valid_until`, câu hỏi ngoài phạm vi như đặt tour/vé máy bay/vay tiền).
  - `data/processed/viet_live_sales.jsonl`: **1.200 mẫu hội thoại huấn luyện QLoRA** (`600` Thời trang + `600` OCOP Đồng Nai, `20.0%` ca từ chối an toàn) áp dụng biến thiên giá động để buộc mô hình đọc từ `LOCKED_FACTS` thay vì học thuộc lòng một mức giá cố định, đảm bảo **`0.0%` trùng lặp** với tập kiểm thử.
- **Chuẩn hóa văn bản (`src/preprocessing/text_normalizer.py`):** Thực thi chuỗi 9 bước biến đổi tuần tự: ngày tháng (`DD/MM/YYYY`, `YYYY-MM-DD`) → hạng sao & nhiệt độ (`4*`, `20-25 độ C`) → khoảng số (`48-78kg`, `10-14 ngày`) → tiền tệ & chiết khấu (`149k`, `1.250.000đ`, `1,2tr`, `-43%`) → chiều cao/khối lượng/thể tích (`1m7`, `1m05`, `500g`, `500ml`, `1,5 lít`) → đơn vị gạch chéo (`/thùng`, `/hộp`) → danh sách kích cỡ (`size M/L/XL`, `gồm M, L, XL, 2XL`) → từ mượn/viết tắt (`freeship`, `fs`, `OCOP`, `VietGAP`, `đc`, `ko`) & gạch chéo từ (`anh/chị` → `anh chị`) → số nguyên/thập phân còn sót.

## 3.3. Khóa khe thông tin và hậu kiểm `SchemaDrivenFactSlotVerifier`
Trước khi gọi SLM, `SchemaDrivenFactSlotVerifier.lock_facts()` đối chiếu bình luận với `ProductRecord` để xác định `matched_size`, `out_of_range_size`, `is_expired` (`valid_until < reference_date`) và `is_out_of_scope`. Sau khi SLM sinh câu trả lời ứng viên, `verify_and_repair()` kiểm tra 6 nhóm ràng buộc:
1. Chặn hoàn toàn mọi tuyên bố giá khi `is_out_of_scope` hoặc `is_expired` bật.
2. Đối chiếu và sửa sai lệch giá dạng rút gọn (`...k`), VNĐ đầy đủ (`99.000đ`) và hàng triệu (`1,2tr`).
3. Đối chiếu phần trăm giảm giá (`-XX%`, `giảm XX%`) mà không làm hỏng thông số thành phần vải (`Spandex 3%`).
4. Đối chiếu mã size hoặc chặn tư vấn bừa size khi `out_of_range_size = True`.
5. Chặn ảo giác chứng nhận (`OCOP 1–5 sao`, `VietGAP`, `GlobalGAP`, `Organic`) đối với sản phẩm chưa có chứng nhận tương ứng (ví dụ mẫu mít sấy chưa gắn sao OCOP).
6. Chặn sai lệch định lượng quy cách đóng gói nông sản (`Túi 250g` bị nói nhầm thành `Túi 1kg`) và giới hạn ngân sách số từ.

## 3.4. Tiền xử lý ROI vùng miệng và đường ống `Piper-VN` + `Wav2Lip-96 ONNX`
Công cụ `preprocess_face_roi.py` trích xuất trước khung khuôn mặt trên toàn bộ các khung hình của `sample_avatar.mp4` (`25 FPS`) lưu vào `mouth_roi_256.npz`. Khi có bình luận mới, `LocalVietTTSEngine` tổng hợp tệp `.wav` (`22.050 Hz`) trên CPU; `LocalLipSyncEngine` lấy mẫu lại về `16.000 Hz`, tính các cửa sổ Log-Mel `(80, 16)`, ghép lô tensor ảnh mặt 6 kênh `(B, 6, 96, 96)` từ tọa độ `.npz`, chạy suy luận ONNX, hòa trộn vùng miệng bằng mặt nạ mờ Gaussian hình elip và gọi `FFmpeg` xuất tệp `.mp4` (`H.264 yuv420p` + `AAC 128kbps` + `+faststart`) phát trực tiếp trên trình duyệt.
