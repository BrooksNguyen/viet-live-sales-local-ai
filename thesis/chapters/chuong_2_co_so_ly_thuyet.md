# Chương 2: Cơ sở lý thuyết và các nghiên cứu liên quan

## 2.1. Mô hình ngôn ngữ nhỏ (SLM), QLoRA và lượng tử hóa GGUF
Các mô hình ngôn ngữ nhỏ kích thước `1B–3B` tham số như `Qwen2.5-3B-Instruct` và `Sailor2-1B-Chat` cho phép suy luận cục bộ với mức tiêu thụ bộ nhớ thấp khi được nén sang định dạng **`GGUF` 4-bit (`Q4_K_M`)** và thực thi qua nhân `llama.cpp` / `Ollama`. Trong pha huấn luyện thích nghi miền trên GPU đám mây (Google Colab / Kaggle), kỹ thuật **QLoRA** đóng băng trọng số gốc ở dạng 4-bit NormalFloat (`NF4`) và chỉ cập nhật các ma trận hạng thấp (`r = 16`) trên các lớp chiếu chú ý và MLP, giúp tinh chỉnh văn phong trả lời ngắn gọn (1–2 câu) bám sát ngữ cảnh mà không vượt quá giới hạn `15 GB VRAM` của GPU T4.

## 2.2. Truy xuất tri thức có cấu trúc và kiểm soát tính xác thực (Neuro-Symbolic Verification)
Khác với RAG dựa trên tìm kiếm vector văn bản tự do dễ kéo theo đoạn văn mơ hồ, bài toán tư vấn sản phẩm livestream đòi hỏi độ chính xác tuyệt đối trên các thuộc tính định lượng (giá bán, mức giảm giá, dải cân nặng/chiều cao của từng mã size, chứng nhận chất lượng và ngày hết hạn bảng giá). Sự kết hợp giữa:
- **Khóa khe thông tin trước khi sinh (`Pre-generation Slot Locking`):** Tính toán tất định bằng quy tắc nghiệp vụ từ bản ghi JSON để tạo đối tượng `LockedFactSlots` đưa vào system/user prompt.
- **Hậu kiểm theo lược đồ (`Schema-Driven Post-Verification`):** Đối chiếu biểu thức chính quy có ngữ cảnh và quy tắc miền trên chuỗi đầu ra của SLM để sửa lỗi số liệu hoặc kích hoạt mẫu từ chối/chuyển tiếp an toàn khi `is_expired`, `out_of_range_size` hoặc `is_out_of_scope` bật.

## 2.3. Tổng hợp tiếng nói tiếng Việt độ trễ thấp
Các hướng tiếp cận TTS tiếng Việt mã nguồn mở hiện nay gồm ba nhóm chính:
1. **Kiến trúc VITS xuất ONNX (`Piper-VN` `vi_VN-vais1000-medium`, `facebook/mms-tts-vie`):** Suy luận phi tự hồi quy tốc độ rất cao ngay trên CPU (`RTF < 0.10`), chiếm `0 MB VRAM`, đặc biệt phù hợp để chạy song song với SLM và mô hình thị giác trên máy cá nhân giới hạn bộ nhớ đồ họa.
2. **Kiến trúc Neural Audio Codec + Compact LM (`VieNeu-TTS`):** Hỗ trợ nhân bản giọng và đọc từ mượn tiếng Anh tự nhiên, song đòi hỏi ngân sách tính toán cao hơn khi chạy đồng thời.
3. **Kiến trúc Flow-Matching / Diffusion (`F5-TTS-Vietnamese-ViVoice`):** Chất lượng giọng nhân bản cao nhưng cần nhiều bước khử nhiễu nên phù hợp tổng hợp ngoại tuyến (offline intro) hơn là phản hồi bình luận trực tiếp.

Do các mô hình VITS/ONNX nhạy cảm với ký hiệu viết tắt và chữ số chưa chuẩn hóa, tầng tiền xử lý văn bản sang chữ đọc tiếng Việt chuẩn (`Text Normalization`) giữ vai trò quyết định đến tỷ lệ lỗi từ (`WER`).

## 2.4. Đồng bộ khẩu hình 2D điều khiển bằng âm thanh (Audio-Driven Lip-Sync)
Kiến trúc **`Wav2Lip`** nhận hai luồng tensor đầu vào:
- Đặc trưng âm thanh **Log-Mel Spectrogram** kích thước `(B, 1, 80, 16)` trích xuất từ sóng âm `16 kHz` (cửa sổ STFT `800`, bước nhảy `200`, `80` băng tần Mel từ `55 Hz` đến `7600 Hz`) trượt đồng bộ theo tốc độ khung hình video (`25 FPS`).
- Tensor ảnh khuôn mặt **6 kênh** kích thước `(B, 6, 96, 96)` ghép từ 3 kênh ảnh mục tiêu đã che nửa dưới khuôn mặt (vùng miệng bằng `0`) và 3 kênh ảnh tham chiếu gốc.

Để loại bỏ chi phí phát hiện khuôn mặt lặp lại trên từng khung hình khi phát sóng, tọa độ vùng mặt trên video nhân vật chờ góc chính diện được tiền xử lý một lần ra tệp nén `.npz`, đồng thời vùng miệng sinh ra được hòa trộn về khung hình gốc qua **mặt nạ mờ hình elip (Gaussian/Elliptical Feather Mask)** nhằm xóa viền ghép vuông trước khi đóng gói luồng H.264 + AAC bằng `FFmpeg`.
