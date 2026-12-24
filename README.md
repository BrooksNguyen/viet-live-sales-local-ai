# Viet Live Sales Local AI (`v2.0` — Demo-First Golden Stack)

**Đề tài:** Nghiên cứu và xây dựng hệ thống Trợ lý ảo tương tác tiếng Việt thời gian thực hỗ trợ phát sóng bán hàng trực tuyến (`viet-live-sales-local-ai`)  
**Sinh viên thực hiện:** Nguyễn Phúc Bách — Khoa Công nghệ Thông tin, Trường Đại học Khoa học Tự nhiên  
**Kiến trúc:** Lõi đa phương thức cục bộ dùng chung cho **2 miền kịch bản** (`fashion` & `dongnai_ocop`) và **đa hồ sơ phần cứng** (`lite_4gb`, `standard_6gb`, `cpu_fallback`, `cloud_gpu_hourly`).

---

## 1. Cài đặt Môi trường (Python 3.10 hoặc 3.11)

### Trên Windows (PowerShell + NVIDIA GPU)
```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# Bật Git Pre-Push Quality Gates (bắt buộc trước mọi lần git push)
git config core.hooksPath .githooks
```

Nếu `piper-tts` kéo bản CPU `onnxruntime` ghi đè `onnxruntime-gpu` trên máy NVIDIA:
```powershell
pip uninstall -y onnxruntime
pip install --force-reinstall onnxruntime-gpu
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```
Kết quả cần có `'CUDAExecutionProvider'`. Trong code, `Piper-VN` luôn chạy tường minh trên CPU (**0 MB VRAM**) để nhường trọn VRAM cho `Ollama` và `Wav2Lip ONNX`.

### Trên macOS (Apple Silicon) / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

git config core.hooksPath .githooks
chmod +x .githooks/pre-push
```

> Các thư viện huấn luyện QLoRA và chấm WER bằng ASR (`unsloth`, `peft`, `trl`, `PhoWhisper-medium`, `jiwer`) được tách riêng tại `requirements-colab-eval.txt` để chạy trên Google Colab / Kaggle.

---

## 2. Tạo / Tái lập Tập Dữ liệu & Kiểm thử Tự động

```bash
# 1. Sinh tập benchmark độc lập (180 mẫu) & tập train QLoRA (1.200 mẫu, 0% rò rỉ dữ liệu)
PYTHONPATH=. python -m src.domain.dataset_builder

# 2. Chạy toàn bộ bộ Unit & Integration Tests
PYTHONPATH=. python -m unittest discover -s tests -v

# 3. Chạy trọn bộ 3 bảng Single-Factor Ablation (xuất .csv & .json vào evaluation/results/)
PYTHONPATH=. python -m evaluation.run_ablation --mode all
```

### Khi bật dịch vụ `Ollama` cục bộ
```bash
ollama pull sailor2:1b      # Hồ sơ lite_4gb (4 GB VRAM)
ollama pull qwen2.5:3b      # Hồ sơ standard_6gb (6-8 GB VRAM)

export OLLAMA_NUM_PARALLEL=1
export OLLAMA_MAX_LOADED_MODELS=1

PYTHONPATH=. python -m evaluation.run_ablation --mode slm --use-ollama --ollama-model qwen2.5:3b
```

---

## 3. Tiền xử lý Video Nhân vật & Chạy Giao diện Demo (`FastAPI + WebSocket`)

1. Đặt video nhân vật mẫu góc chính diện tại `data/avatar_assets/sample_avatar.mp4` (hoặc thêm cờ `--generate-if-missing` để tự khởi tạo video nhân vật mẫu chuẩn H.264 `25 FPS`), sau đó trích xuất bộ đệm tọa độ vùng miệng `.npz`:
   ```bash
   PYTHONPATH=. python -m src.audio_visual.preprocess_face_roi \
     --video data/avatar_assets/sample_avatar.mp4 \
     --out data/avatar_assets/mouth_roi_256.npz \
     --generate-if-missing
   ```
2. Khởi động giao diện Demo cục bộ (**Idle Loop + Two-Stage WebSocket A/V**):
   ```bash
   # Cách 1: Chạy trọn gói 1 lệnh (tự kiểm tra venv, tải ONNX weights, bật Ollama qwen2.5:3b & FastAPI)
   ./run_local_demo.sh

   # Cách 2: Chạy kèm Cloudflare Quick Tunnel (tạo link HTTPS công khai tạm thời để gửi Techlead xem từ xa)
   ./run_local_demo.sh --tunnel

   # Cách 3: Khởi động trực tiếp Uvicorn (chế độ 100% offline)
   PYTHONPATH=. uvicorn src.app.local_demo_ui:app --host 127.0.0.1 --port 8000
   ```
   Mở trình duyệt tại `http://127.0.0.1:8000`.

---

## 4. Trọng số Mô hình Cục bộ (Git-ignored trong `weights/`)

- `weights/tts_onnx/`: Đặt `vi_VN-vais1000-medium.onnx` và `.onnx.json` từ `rhasspy/piper-voices` (`LocalVietTTSEngine` tự động nhận diện).
- `weights/lipsync_onnx/`: Đặt `wav2lip_96.onnx` (hoặc `wav2lip_256.onnx` để đối chứng).
- `weights/slm_gguf/`: Lưu tệp `.gguf (Q4_K_M)` xuất từ `notebooks/train_qlora_export_gguf.ipynb`.

---

## 5. Quy tắc Push GitHub & Nhật ký Thực thi

- Mọi lần `git push` đều được kiểm duyệt tự động qua **6 cổng chất lượng** trong [GITHUB_PUSH_RULES.md](./GITHUB_PUSH_RULES.md) và `.githooks/pre-push` (kiểm tra Conventional Commits, chặn rò rỉ tệp nhị phân > 5 MB, biên dịch Python/JSON/YAML, kiểm tra 0% rò rỉ train/test, chạy full unit tests và bắt buộc cập nhật nhật ký).
- Lịch sử triển khai từng bước được ghi chép đầy đủ tại [DIARY.md](./DIARY.md).
