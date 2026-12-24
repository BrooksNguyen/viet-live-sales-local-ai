# Chương 4: Thực nghiệm và đánh giá kết quả

## 4.1. Môi trường cài đặt và tập dữ liệu kiểm thử
Toàn bộ các phép đo dưới đây được thực thi thực tế và lưu nhật ký tái lập tại `evaluation/results/` (`ablation_summary.json`, `ablation_slm.csv`, `ablation_tts.csv`, `ablation_lipsync.csv`):
- **Phần cứng & Hệ điều hành đo thực tế:** Máy tính cá nhân Apple Silicon M1 (`arm64`), `16 GB` Unified Memory (mức RAM hệ thống đang sử dụng khi chạy benchmark: `~6.14 GB`), Python `3.11.9`.
- **Ngăn xếp mô hình chạy thật cục bộ:**
  - SLM: `Ollama v0.40.25` chạy mô hình `qwen2.5:3b` (`Q4_K_M`, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`).
  - TTS: `piper-tts` chạy mô hình tiếng Việt `vi_VN-vais1000-medium.onnx` (`22.050 Hz`) trên `CPUExecutionProvider`.
  - Lip-Sync: `onnxruntime v1.32.0` chạy `wav2lip_96.onnx` trên `CoreMLExecutionProvider` + `CPUExecutionProvider`, ghép luồng âm thanh – hình ảnh bằng `FFmpeg` (`imageio-ffmpeg v9.0`).
- **Tập kiểm thử cố định:** `data/processed/test_benchmark.jsonl` gồm **180 mẫu độc lập** (`90` mẫu Thời trang + `90` mẫu Nông sản/OCOP Đồng Nai, trong đó có `36` mẫu bẫy từ chối an toàn, ngày tham chiếu hiệu lực giá `2026-12-22`).

---

## 4.2. Thực nghiệm Single-Factor Ablation 1: SLM & `SchemaDrivenFactSlotVerifier`
Để loại bỏ nhiễu ngẫu nhiên giữa hai lần sinh, câu trả lời thô của `qwen2.5:3b` trên từng mẫu trong 180 câu kiểm thử được đánh giá đối chứng trực tiếp khi **Tắt** và **Bật** `SchemaDrivenFactSlotVerifier`:

| Cấu hình (`180` mẫu) | Mô hình SLM | Độ chính xác thông số (%) | Tỷ lệ vi phạm (%) | Từ chối an toàn đúng (`36` ca bẫy) | TTFT trung vị (ms) | Độ trễ trung vị (ms) | Độ trễ p95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SLM_QWEN2.5_3B_VERIFIER_OFF` | `qwen2.5:3b` | 95.00% | 5.00% | 86.11% | 241.36 | 1,161.38 | 1,876.97 |
| **`SLM_QWEN2.5_3B_VERIFIER_ON`** | **`qwen2.5:3b`** | **100.00%** | **0.00%** | **100.00%** | **241.36** | **1,161.41** | **1,877.01** |

**Nhận xét:** Dù đã được cung cấp `LOCKED_FACTS` trong prompt, mô hình `qwen2.5:3b` gốc vẫn mắc `5.0%` lỗi thông số (9/180 mẫu, chủ yếu là vẫn báo giá cũ cho sản phẩm hết hạn `valid_until` hoặc tư vấn sai ở ca vượt bảng size — khiến tỷ lệ vượt qua ca bẫy chỉ đạt `86.11%`). Khi bật `SchemaDrivenFactSlotVerifier`, toàn bộ `100%` sai lệch được chặn và sửa chuẩn xác với chi phí thời gian tăng thêm chỉ **`~0.03 ms`** ở trung vị.

---

## 4.3. Thực nghiệm Single-Factor Ablation 2: TTS Tiếng Việt & `VietEcomTextNormalizer`
Đánh giá trực tiếp trên `180` câu trả lời chuẩn qua mô hình `Piper-VN ONNX` (`PIPER_ONNX_CPU`) ở hai chế độ **Tắt** và **Bật** `VietEcomTextNormalizer`:

| Cấu hình (`180` mẫu) | Backend TTS | Rò rỉ số / ký hiệu thô (%) | `RTF` trung bình | `RTF` p95 | Độ trễ trung vị (ms) | Độ trễ p95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `TTS_PIPER_NORM_OFF` | `PIPER_ONNX_CPU` | 90.00% | 0.0338 | 0.0430 | 232.47 | 365.37 |
| **`TTS_PIPER_NORM_ON`** | **`PIPER_ONNX_CPU`** | **0.00%** | **0.0356** | **0.0420** | **255.04** | **390.30** |

**Nhận xét:**
- Khi tắt bộ chuẩn hóa, **`90.0%` câu trả lời** đưa vào TTS còn chứa chữ số (`149k`, `275k`, `48-78kg`, `2XL`), ký hiệu `%`, dấu gạch chéo (`/thùng`, `anh/chị`) hoặc từ viết tắt (`OCOP`, `VietGAP`, `freeship`). Khi bật `VietEcomTextNormalizer`, tỷ lệ rò rỉ ký hiệu giảm triệt để xuống **`0.00%`**.
- `Piper-VN` chạy hoàn toàn trên CPU đạt hệ số thời gian thực **`mean RTF = 0.0356`** (nhanh gấp ~28 lần thời lượng âm thanh phát ra), tốn `0 MB` bộ nhớ GPU. Cộng gộp trung vị chặng SLM + Verifier (`1,161.41 ms`), Normalizer (`~0.4 ms`) và Piper TTS (`255.04 ms`), **thời gian sẵn sàng âm thanh trung vị đạt `~1.42 giây`** — đáp ứng tốt ngưỡng mục tiêu `< 2.0 giây` của hệ thống.
- Tệp `evaluation/results/tts_manifest.csv` (360 tệp `.wav` kèm câu tham chiếu chuẩn) cũng đã được trích xuất sẵn để chạy đối chiếu `WER/CER` độc lập bằng `vinai/PhoWhisper-medium` qua `evaluation/run_wer_eval.py` hoặc `notebooks/eval_tts_wer_phowhisper.ipynb`.

---

## 4.4. Thực nghiệm Single-Factor Ablation 3: Đồng bộ khẩu hình 2D & Bộ đệm ROI
Đánh giá trên cùng một đoạn âm thanh tiếng Việt (`172` khung hình ở tốc độ mục tiêu `25 FPS`, bao gồm cả thời gian `FFmpeg` đóng gói H.264/AAC):

| Cấu hình | Backend thực thi | Cache `.npz` | Số frame | Tốc độ thực tế (`FPS`) | Tổng thời gian render + mux (ms) | Đóng gói Audio |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `LS_OPENCV_VISEME_UNCACHED` | `OPENCV_2D_VISEME_CPU` | Không | 172 | 264.92 FPS | 649.26 ms | Có (`True`) |
| `LS_OPENCV_VISEME_CACHED` | `OPENCV_2D_VISEME_CPU` | Có | 172 | 774.74 FPS | 222.01 ms | Có (`True`) |
| `LS_WAV2LIP_96_UNCACHED` | `WAV2LIP_96_ONNX_UNCACHED` | Không | 172 | 24.59 FPS | 6,994.03 ms | Có (`True`) |
| **`LS_WAV2LIP_96_CACHED`** | **`WAV2LIP_96_ONNX_CACHED`** | **Có** | **172** | **32.91 FPS** | **5,227.11 ms** | **Có (`True`)** |

**Nhận xét:** Việc tách bước phát hiện khuôn mặt ra pha tiền xử lý (`mouth_roi_256.npz`) giúp tăng tốc độ của `Wav2Lip-96 ONNX` (kèm làm mờ biên Gaussian/elliptical và đóng gói H.264/AAC) từ `24.59 FPS` (dưới ngưỡng thời gian thực 25 FPS) lên **`32.91 FPS` (nhanh hơn `+33.8%`, vượt ngưỡng thời gian thực 25–30 FPS)**. Đồng thời, tầng dự phòng `OPENCV_2D_VISEME_CPU` đạt `774.74 FPS` đảm bảo hệ thống vẫn phản hồi hình ảnh mượt mà trên các máy tính không có bộ tăng tốc đồ họa.
