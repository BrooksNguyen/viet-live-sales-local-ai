# Chương 5: Kết luận và hướng phát triển

## 5.1. Tổng kết các kết quả đạt được
Đề tài đã nghiên cứu, thiết kế và xây dựng hoàn chỉnh hệ thống **Trợ lý ảo tương tác tiếng Việt thời gian thực vận hành cục bộ (`viet-live-sales-local-ai` v2.0)** đáp ứng đầy đủ các mục tiêu kỹ thuật đề ra:
- **Độ tin cậy thông tin sản phẩm:** Cơ chế `Pre-generation Slot Locking` kết hợp `SchemaDrivenFactSlotVerifier` hoạt động đa miền (Thời trang & Nông sản/OCOP Đồng Nai mẫu), triệt tiêu `100%` sai lệch thông số giá/kích cỡ/chứng nhận/quy cách và đạt `100%` tỷ lệ từ chối an toàn trên `180` mẫu kiểm thử độc lập với độ trễ hậu kiểm dưới `1 ms`.
- **Chuẩn hóa ngữ âm tiếng Việt TMĐT:** Mô-đun `VietEcomTextNormalizer` loại bỏ hoàn toàn (`0.0%` rò rỉ) chữ số thô, khoảng số, ngày tháng, dấu gạch chéo đơn vị và từ viết tắt trước khi tổng hợp giọng nói.
- **Hiệu năng đa phương thức trên một máy cá nhân:** Tích hợp thành công `Ollama` (`qwen2.5:3b` `Q4_K_M`, `TTFT` trung vị `241.36 ms`), `Piper-VN ONNX` trên CPU (`mean RTF = 0.0356`, thời gian sẵn sàng âm thanh toàn trình trung vị `~1.42 giây`) và `Wav2Lip-96 ONNX` dùng bộ đệm ROI `.npz` (`32.91 FPS`, ghép sẵn H.264/AAC) trên giao diện `FastAPI + WebSocket + HTML5` hai chặng.
- **Tính tái lập và kiểm soát chất lượng mã nguồn:** Toàn bộ `14/14` bài kiểm thử đơn vị và tích hợp, bộ sinh dữ liệu `1.200` mẫu train / `180` mẫu test (`0%` rò rỉ dữ liệu) và `6` quy tắc kiểm duyệt trước khi đẩy mã nguồn (`GITHUB_PUSH_RULES.md`, `.githooks/pre-push`, GitHub Actions CI) vận hành tự động không lỗi.

## 5.2. Hạn chế hiện tại và hướng phát triển tiếp theo
1. **Hạn chế hiện tại:**
   - Dữ liệu kịch bản Nông sản / OCOP Đồng Nai hiện tại là hồ sơ mẫu phục vụ nghiên cứu (`is_sample_data: true`), chưa kết nối trực tiếp với hệ thống quản lý tồn kho và đơn hàng thực tế của hợp tác xã/doanh nghiệp.
   - Luồng tạo video khẩu hình hiện thực thi theo từng lượt câu trả lời ngắn (Turn-Based Chunked A/V `~5.2s` cho một clip hoàn chỉnh `~6.8s`) thay vì phát luồng WebRTC từng khung hình ngay khi đang tổng hợp dở câu.
   - Video nhân vật chờ (`sample_avatar.mp4`) yêu cầu góc quay chính diện ít xoay đầu để khớp tối ưu với bộ đệm tọa độ `.npz` và độ phân giải vùng miệng `96x96` của `Wav2Lip` chuẩn.
2. **Hướng phát triển sau khóa luận:**
   - Thực hiện tinh chỉnh QLoRA chuyên sâu trên tập `viet_live_sales.jsonl` (`1.200` mẫu) và chấm đối sánh `WER/CER` mở rộng giữa `Piper-VN`, `mms-tts-vie` và `VieNeu-TTS` qua `vinai/PhoWhisper-medium` trên hạ tầng GPU Colab/Kaggle.
   - Gối đầu theo mệnh đề (Clause-level Streaming WebRTC/HLS) để phát khung hình khẩu hình đầu tiên song song với quá trình sinh vế câu tiếp theo.
   - Phối hợp khảo sát thực tế tại đơn vị sản xuất/kinh doanh sản phẩm OCOP tại Đồng Nai để kiểm chứng mức độ hữu ích với người dùng thật khi có thỏa thuận dữ liệu và quy trình phê duyệt nội dung chính thức.
