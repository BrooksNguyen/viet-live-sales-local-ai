# Local AI v2 — Starter Kit Độc lập cho Khóa luận Tốt nghiệp

**Đề tài:** Hệ thống Trợ lý ảo tương tác tiếng Việt thời gian thực hỗ trợ phát sóng bán hàng trực tuyến (`viet-live-sales-local-ai`)  
**Sinh viên thực hiện:** Nguyễn Phúc Bách  
**Đặc điểm:** Bộ khung **độc lập hoàn toàn** (không phụ thuộc `kolab.*`), chạy pass `unittest` ngay với Python chuẩn, hỗ trợ **đa hồ sơ phần cứng** (`lite_4gb`, `standard_6gb`, `cpu_fallback`, `cloud_gpu_hourly`) và **2 miền kịch bản** (`fashion`, `dongnai_ocop`).

---

## 1. Cài đặt nhanh trên Windows (khuyến nghị Python 3.10 hoặc 3.11)

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Lưu ý tránh xung đột `onnxruntime` CPU vs GPU
Gói `piper-tts` có thể tự cài bản CPU `onnxruntime` ghi đè `onnxruntime-gpu`. Nếu máy có GPU NVIDIA:

```powershell
pip uninstall -y onnxruntime
pip install --force-reinstall onnxruntime-gpu
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

Kết quả phải có `'CUDAExecutionProvider'`. Trong code, `Piper-VN` luôn chạy tường minh bằng `CPUExecutionProvider` để giữ trọn VRAM cho `Ollama` và `Wav2Lip-96 ONNX`.

> Các gói nặng/huấn luyện (`unsloth`, `peft`, `trl`, `faster-whisper`/`PhoWhisper`, `jiwer`) được **tách riêng** sang `requirements-colab-eval.txt` để chạy trên Google Colab hoặc Kaggle.

---

## 2. Chạy kiểm thử & Ablation ngay (không cần GPU)

```powershell
$env:PYTHONPATH = "."
python -m unittest discover -s tests -v
python -m evaluation.run_ablation --mode all
```

Kết quả `.csv` và `.json` sẽ xuất ra thư mục `evaluation/results/`.

### Khi đã bật dịch vụ `Ollama` cục bộ

```powershell
# Tải model phù hợp hồ sơ phần cứng
ollama pull sailor2:1b      # Profile lite_4gb (4 GB VRAM)
ollama pull qwen2.5:3b      # Profile standard_6gb (6-8 GB VRAM)

# Khóa trần VRAM trên PowerShell trước khi demo
$env:OLLAMA_NUM_PARALLEL = "1"
$env:OLLAMA_MAX_LOADED_MODELS = "1"

# Chạy đánh giá gọi Ollama thật
python -m evaluation.run_ablation --mode slm --use-ollama --ollama-model qwen2.5:3b
```

---

## 3. Tiền xử lý video nhân vật & Chạy giao diện Demo `FastAPI`

1. Đặt video nhân vật mẫu góc chính diện (ít xoay đầu) tại `data/avatar_assets/sample_avatar.mp4`.
2. Tiền xử lý tọa độ vùng miệng sang `.npz` bằng `MediaPipe`:
   ```powershell
   python -m src.audio_visual.preprocess_face_roi --video data/avatar_assets/sample_avatar.mp4 --out data/avatar_assets/mouth_roi_256.npz
   ```
3. Khởi động giao diện Demo cục bộ (`FastAPI` + `WebSocket` + HTML5):
   ```powershell
   uvicorn src.app.local_demo_ui:app --host 127.0.0.1 --port 8000
   ```
   Mở trình duyệt tại `http://127.0.0.1:8000`.

---

## 4. Tải trọng số khuyến nghị (Git-ignored trong `weights/`)

- `weights/tts_onnx/`: Tải `vi_VN-vais1000-medium.onnx` và `.onnx.json` từ Hugging Face `rhasspy/piper-voices`.
- `weights/lipsync_onnx/`: Đặt file `wav2lip_96.onnx` (hoặc `wav2lip_256.onnx` để đối chứng).
- `weights/slm_gguf/`: Lưu file `.gguf (Q4_K_M)` sau khi huấn luyện ở `notebooks/train_qlora_export_gguf.ipynb`.

---

## 5. Checklist trước buổi Demo bảo vệ trên Laptop GPU

- [ ] Cắm sạc nguồn AC, bật chế độ High Performance / Dedicated GPU.
- [ ] Gửi sẵn 1 câu hỏi warm-up trước 5 phút để nạp sẵn `Ollama` & ONNX lên VRAM.
- [ ] Đóng các ứng dụng nền ngốn VRAM (nhiều tab Chrome, Discord, Docker...).
- [ ] **Tắt Wi-Fi** để minh chứng hệ thống chạy cục bộ 100% không gọi API ngoài.
- [ ] Chuẩn bị sẵn 01 video demo dự phòng và bảng số liệu thật tại `evaluation/results/`.
