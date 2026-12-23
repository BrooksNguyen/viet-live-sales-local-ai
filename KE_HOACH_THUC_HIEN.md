# KẾ HOẠCH TRIỂN KHAI KỸ THUẬT DỰ ÁN: `viet-live-sales-local-ai` (PHIÊN BẢN v2.0)

**Tên hệ thống:** Hệ thống Trợ lý ảo tương tác tiếng Việt thời gian thực hỗ trợ phát sóng bán hàng trực tuyến (Local Multimodal AI)  
**Sinh viên thực hiện:** Nguyễn Phúc Bách  
**Mã nguồn khởi đầu đồng bộ:** [`local_ai_v2/`](./local_ai_v2/) (chạy độc lập, không phụ thuộc gói `kolab.*`)  
**Đề cương đồng bộ:** [`DE_TAI_DO_AN_TOT_NGHIEP_NGUYEN_PHUC_BACH_EDIT_v2.html`](./DE_TAI_DO_AN_TOT_NGHIEP_NGUYEN_PHUC_BACH_EDIT_v2.html)

---

## 1. Định hướng, Hồ sơ Phần cứng & KPI Thực tế

- **Nguyên tắc kiến trúc (Demo-First Golden Stack):** Tách biệt phần lõi xử lý AI với lớp cấu hình miền (`fashion_sample.yaml`, `dongnai_ocop_sample.yaml`) và hồ sơ phần cứng (`hardware_profiles.yaml`). Chốt 01 đường ống nhẹ, ổn định trên Windows (Python **3.10–3.11**) để chạy thông suốt từ Tuần 2 thay vì tích hợp dàn trải 10 mô hình cùng lúc.
- **Đa hồ sơ phần cứng thực tế (đã tính cả Windows/DWM + CUDA overhead ~1.1–2.1 GB):**
  - **`lite_4gb` (Laptop GPU 4 GB VRAM):** `Sailor2-1B-Chat (Q4_K_M)` (GPU) + `Piper-VN ONNX` (CPU, 0 VRAM) + `Wav2Lip-96 ONNX` (GPU, `batch_size=4`). Tổng ước tính **~3.3 GB VRAM**.
  - **`standard_6gb` (Laptop/PC GPU 6–8 GB VRAM — Đề xuất):** `Qwen2.5-3B-Instruct (Q4_K_M)` (GPU) + `Piper-VN ONNX` (CPU, 0 VRAM) + `Wav2Lip-96 ONNX` (GPU, `batch_size=8`). Tổng ước tính **~4.6–5.0 GB VRAM**.
  - **`cpu_fallback` (Máy chỉ có iGPU / không card rời):** `Sailor2-1B` (CPU) + `Piper-VN` (CPU) + OpenCV 2D Viseme (CPU) để phát triển & kiểm thử logic khi chưa có GPU.
  - **`cloud_gpu_hourly` (Dự phòng thuê theo giờ):** Tận dụng **Kaggle Free** (30h/tuần) + **Colab Free**, kết hợp thuê `RTX 3060/3090` theo giờ (Vast.ai / RunPod / nhà cung cấp VN — ước tính ~150.000–400.000 VNĐ cả kỳ) cho train, xuất GGUF, Ablation nặng và demo dự phòng.
- **KPI thực tế & trung thực:**
  - **Độ trễ phản hồi:** Mục tiêu **`< 2.0s` (median)** audio-first cho câu ngắn 1–2 câu (≤ 30 từ); báo cáo tách bạch `median` & `p95` từng chặng (`SLM`, `Verifier`, `Normalizer`, `TTS`, `Lip-Sync`, `Muxing`).
  - **TTS `RTF`:** `Piper-VN`/`mms-tts-vie` chạy CPU đạt **`RTF < 0.15`**; nếu đối chứng `VieNeu-TTS` thì báo cáo đúng số đo thực tế trên phần cứng (CPU hay GPU).
  - **Lip-Sync:** **`Wav2Lip-96 ONNX` @ `25–30 FPS`** ổn định kèm **Gaussian/elliptical feather mask** (không lộ viền vuông quanh miệng); đối chứng `256x256` nếu máy đủ VRAM.
  - **Kiểm soát thông số:** Áp dụng **Pre-generation Slot Locking** + **Schema-Driven `FactSlotVerifier`** kiểm tra giá, size/quy cách, nguồn gốc, chứng nhận (`OCOP`/`VietGAP`), và hạn hiệu lực `valid_until`.
  - **Đo `WER` thật:** Tự động hóa bằng **`vinai/PhoWhisper-medium` + `jiwer`** trên tập test độc lập `150–200` câu.

---

## 2. Cấu trúc Thư mục Chuẩn (Đồng khớp với `local_ai_v2/`)

```text
local_ai_v2/
├── README.md                          # Hướng dẫn cài đặt Windows, xử lý CUDA/ONNX, chạy demo & test
├── .gitignore                         # Bỏ qua trọng số .gguf/.onnx, audio/video tạm, venv
├── requirements.txt                   # Môi trường Golden Stack sạch (Python 3.10–3.11)
├── requirements-colab-eval.txt        # Môi trường tách riêng cho Colab/Kaggle (Unsloth, PhoWhisper, jiwer)
│
├── configs/
│   ├── hardware_profiles.yaml         # lite_4gb, standard_6gb, cpu_fallback, cloud_gpu_hourly
│   ├── models.yaml                    # Phân nhóm golden_stack / benchmark_optional / colab_only
│   ├── ablation_configs.yaml          # Khai báo 3 bảng Single-Factor Ablation
│   └── domains/
│       ├── fashion_sample.yaml        # Kịch bản Thời trang
│       └── dongnai_ocop_sample.yaml   # Kịch bản thí điểm OCOP Đồng Nai (dữ liệu mẫu)
│
├── data/
│   ├── knowledge_base/
│   │   ├── products_fashion.json      # Hồ sơ Áo Polo mẫu, bảng size M/L/XL, valid_until
│   │   └── products_dongnai_ocop.json # Bưởi Tân Triều, Hạt điều, Bột ca cao (1 mẫu cố ý hết hạn để test)
│   └── processed/
│       └── test_benchmark_sample.jsonl # 12 mẫu kiểm thử khởi đầu (mở rộng lên 150–200 mẫu thật ở Tuần 3–4)
│
├── notebooks/
│   ├── train_qlora_export_gguf.ipynb  # Train QLoRA bằng Unsloth + lưu Drive + xuất GGUF Q4_K_M
│   └── eval_tts_wer_phowhisper.ipynb  # Chấm WER/CER thật bằng vinai/PhoWhisper-medium + jiwer
│
├── src/
│   ├── domain/schemas.py              # Dataclasses & loader JSON/YAML an toàn
│   ├── preprocessing/text_normalizer.py # VietEcomTextNormalizer mở rộng (tiền, số thập phân, OCOP, ngày tháng)
│   ├── nlp/
│   │   ├── rag_and_verifier.py        # VietnameseCommentAnalyzer + SchemaDrivenFactSlotVerifier
│   │   └── ollama_slm.py              # Kết nối Ollama thật (/api/chat, warmup, khóa trần VRAM)
│   ├── audio_visual/
│   │   ├── preprocess_face_roi.py     # Tiền xử lý tọa độ vùng miệng bằng MediaPipe -> .npz
│   │   ├── tts_engine.py              # Piper-VN CPU / MMS-TTS / VieNeu (+ fallback wav test)
│   │   └── lipsync_engine.py          # Wav2Lip-96 ONNX + Feather Mask + FFmpeg (+ OpenCV Viseme fallback)
│   ├── pipeline/realtime_assistant.py # Điều phối đầu–cuối & đo thời gian/VRAM thực từng chặng
│   └── app/local_demo_ui.py           # Giao diện FastAPI + WebSocket + HTML5 (Idle Loop + 2 miền)
│
├── evaluation/
│   ├── metrics.py                     # median, p95, accuracy, refusal rate, VRAM/RAM qua pynvml/psutil
│   ├── run_ablation.py                # CLI chạy 3 bảng Single-Factor Ablation, xuất .csv/.json
│   └── results/                       # Lưu kết quả đo thực tế
│
└── tests/
    └── test_core_pipeline.py          # Unit & integration tests chạy ngay bằng Python chuẩn
```

---

## 3. Ngăn xếp Open-Source & Quy tắc Cài đặt trên Windows

- **Tách môi trường bắt buộc:**
  - Repo chính (`requirements.txt`, Python **3.10–3.11**): `Ollama`, `piper-tts`, `mediapipe`, `onnxruntime-gpu`, `opencv-python`, `numpy`, `scipy`, `fastapi`, `uvicorn`, `websockets`, `PyYAML`, `psutil`, `nvidia-ml-py`, `FFmpeg`/`imageio-ffmpeg`.
  - Colab/Kaggle (`requirements-colab-eval.txt`): `unsloth`, `peft`, `trl`, `transformers`, `jiwer`, `faster-whisper` (`PhoWhisper-medium`).
  - **Không cài `capleaf/viXTTS` (Coqui TTS) vào môi trường demo chính**; tách sang notebook Colab Python 3.10 riêng nếu muốn chạy phụ lục đối chứng. `F5-TTS` chỉ dùng offline trên Colab để tạo sẵn 1–2 file `.wav` intro nếu cần.
- **Tránh xung đột `onnxruntime` CPU/GPU:** Sau khi `pip install piper-tts`, nếu gói CPU `onnxruntime` ghi đè `onnxruntime-gpu`, chạy `pip uninstall -y onnxruntime` rồi `pip install --force-reinstall onnxruntime-gpu`. Trong code luôn truyền tường minh `CPUExecutionProvider` cho Piper và `CUDAExecutionProvider` cho Wav2Lip, đồng thời in `session.get_providers()` lúc khởi động.

---

## 4. Lộ trình 14 Tuần theo Chiến lược Demo-First (3 Phiên bản Demo Tích lũy)

| Tuần | Mốc / Trọng tâm | Công việc thực hiện & Sản phẩm bàn giao | Minh chứng & Phương án Fallback |
| :---: | :--- | :--- | :--- |
| **Tuần 1** | **Kiểm chứng hạ tầng** | Xác minh laptop thật (CPU/RAM/GPU/VRAM); cài môi trường sạch Python 3.10/3.11; test độc lập `Ollama`, `CUDAExecutionProvider`, `Piper-VN`, `MediaPipe`, `FFmpeg`. | Log `get_providers()` & `ollama list`. *Fallback:* GPU ≤ 4 GB chốt `lite_4gb`; không GPU rời chuẩn bị thuê theo giờ. |
| **Tuần 2** | **Demo `v0.1` (Walking Skeleton)** | Nối thông thật 1 luồng trên 1 video mẫu & 1 sản phẩm: comment → `Ollama` gốc → `Piper-VN` (CPU) → `Wav2Lip-96 ONNX` (GPU) → `FFmpeg` → Web đơn giản. | 01 clip `.mp4` thật phát tiếng Việt + khẩu hình + log VRAM không OOM. *Fallback:* tạm bật OpenCV 2D Viseme. |
| **Tuần 3–4** | **Dữ liệu 2 miền & Normalizer** | Hoàn thiện `VietEcomTextNormalizer` đa miền; thu thập/biên soạn `1.000–1.500` mẫu train & mở rộng `test_benchmark.jsonl` lên `150–200` mẫu tách biệt hoàn toàn (15–20% ca thiếu/hết hạn/vượt ngưỡng); viết bản thảo **Chương 1 & 2**. | Unit test pass 100%; kiểm tra không rò rỉ train/test. |
| **Tuần 5–6** | **Demo `v0.5` (Core AI 2 miền)** | Vận hành **Pre-generation Slot Locking** + **Schema-Driven `FactSlotVerifier`** cho Thời trang & OCOP Đồng Nai (giá, size/quy cách, chứng nhận, `valid_until`). Chạy đánh giá baseline SLM gốc. | Demo chuyển qua lại 2 miền, chặn bịa chứng nhận & từ chối đúng sản phẩm hết hạn giá. |
| **Tuần 7** | **Fine-tune QLoRA & Xuất GGUF** | Chạy `notebooks/train_qlora_export_gguf.ipynb` bằng `Unsloth` trên Colab/Kaggle; lưu checkpoint Google Drive; xuất `.gguf (Q4_K_M)` nạp vào `Ollama`. | File `.gguf` thật + bảng so sánh trước/sau fine-tune. *Fallback:* thuê 2–3h `RTX 3090` để chốt trong 1 buổi. |
| **Tuần 8–9** | **Demo `v1.0` & Code Freeze** | Hoàn thiện `preprocess_face_roi.py` (`MediaPipe`), tối ưu `Wav2Lip-96 ONNX` + **feather mask** + Idle Loop; hoàn thiện UI `FastAPI + WebSocket`; viết **Chương 3**. | **Cuối Tuần 9 đóng băng tính năng.** Demo 100% offline ổn định 10–15 lượt liên tục. |
| **Tuần 10–12** | **Thực nghiệm Chương 4** | Chạy trọn bộ **3 bảng Single-Factor Ablation thật** (`run_ablation.py` + `eval_tts_wer_phowhisper.ipynb`), xuất `.csv`/biểu đồ thật (`median`, `p95`, `WER`, `CER`, `RTF`, `FPS`, `VRAM/RAM`); quay video demo dự phòng. | 100% số liệu thật có log tái lập. Chỉ chạy đối chứng nặng (`viXTTS`/`Wav2Lip-256`) sau khi xong 3 bảng chính. |
| **Tuần 13–14** | **Hoàn thiện & Bảo vệ** | Hoàn thiện báo cáo 5 chương, đối chiếu 4 nguồn văn bản Đồng Nai, dọn repo + `README.md`, làm slide và chạy Mock Defense. | Quyển khóa luận hoàn chỉnh + laptop vượt checklist demo. |

---

## 5. Playbook Chạy Demo trên 01 Laptop Có GPU & Dự phòng Thuê GPU

- **Phân tải CPU/GPU:** GPU chỉ chạy `Ollama` và `Wav2Lip-96 ONNX`; CPU lo `Normalizer`, `FactSlotVerifier`, `Piper-VN`, `OpenCV` feather mask, `FFmpeg` và `FastAPI`.
- **Khóa trần VRAM:**
  - `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`, `num_ctx=2048`, `num_predict=64`, `keep_alive=-1`.
  - ONNX Runtime: `arena_extend_strategy="kSameAsRequested"`, `gpu_mem_limit` giới hạn `1.0–1.5 GB`.
- **Luồng Demo:** Idle Loop video chính diện ít xoay đầu → hiện ngay text + bảng `FactSlot` sau `~0.4–0.8s` → xuất `.wav` bằng `Piper-VN` (CPU) → render khẩu hình `Wav2Lip-96` + feather mask + mux audio → phát mượt rồi tự quay về Idle Loop.
- **Checklist trước buổi bảo vệ:** Cắm sạc AC + High Performance; warm-up trước 5 phút; đóng app ngốn VRAM; **tắt Wi-Fi** chứng minh 100% offline; chuẩn bị sẵn 01 video demo dự phòng và không nạp nhiều mô hình đối chứng cùng lúc trên sân khấu.
- **Quy tắc khi dùng GPU thuê theo giờ (Vast.ai / RunPod / Colab Pay-As-You-Go / đơn vị VN):** Debug sạch trên laptop trước; đẩy checkpoint lên Drive/HF Hub cuối phiên; **Destroy hẳn máy** (không chỉ Stop); tắt Auto-billing.

---

## 6. Thiết kế 3 Bảng Single-Factor Ablation (Chương 4)

1. **Ablation 1 — SLM & `FactSlotVerifier`:** Giữ cố định tập test `150–200` câu → so sánh `Sailor2-1B` gốc, `Qwen2.5-3B` gốc, `Qwen2.5-3B QLoRA` với **Tắt / Bật `FactSlotVerifier`**. Đo: độ chính xác thông số (%), tỷ lệ sai lệch/ảo giác (%), tỷ lệ từ chối đúng khi thiếu/hết hạn (%), độ trễ `median/p95`, VRAM.
2. **Ablation 2 — TTS & `VietEcomTextNormalizer`:** Giữ cố định tập `150–200` câu → xuất `.wav` từ `Piper-VN` (Tắt/Bật Normalizer), `mms-tts-vie`, `VieNeu-TTS` (tùy chọn) → chấm `WER/CER` thật trên Colab bằng `vinai/PhoWhisper-medium` + `jiwer`, đo `RTF (median/p95)` và RAM/VRAM.
3. **Ablation 3 — Lip-Sync 2D:** Trên cùng 01 video mẫu → so sánh `OpenCV 2D Viseme` (fallback), `Wav2Lip-96` không cache vs `Cached-ROI .npz` (và `Wav2Lip-256` nếu đủ VRAM). Đo: `FPS`, độ trễ render/giây audio, VRAM đỉnh và nhận xét chất lượng biên miệng.
