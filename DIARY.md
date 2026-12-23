# Engineering Execution Diary (`viet-live-sales-local-ai`)

This diary records **every engineering step** executed on `viet-live-sales-local-ai` (v2.0 Demo-First Golden Stack).
Per [GITHUB_PUSH_RULES.md](./GITHUB_PUSH_RULES.md) (**Rule 6**), `.githooks/pre-push` blocks any `git push` that does not update this diary.

---

## Step 01 — Foundation, GitHub Push Rules & Starter Kit v2.0 Initialization
- **Timestamp:** `2026-12-23T14:08:00+07:00`
- **Commit Scope:** `chore(foundation)`
- **Objective:** Establish the `v2.0` project structure from `KE_HOACH_THUC_HIEN_v2.md` and `local_ai_v2/`, enforce automated GitHub push quality gates, set up the isolated Python 3.11 virtual environment, and verify all baseline tests pass with zero errors.
- **Files Created / Updated:**
  - Governance & CI Gates: `.gitignore`, `GITHUB_PUSH_RULES.md`, `.githooks/pre-push`, `.github/workflows/ci.yml`, `DIARY.md`
  - Plan & Docs: `KE_HOACH_THUC_HIEN.md` (synced to v2.0), `README.md`, `thesis/references/dongnai_sources.md` (4 verified Đồng Nai official sources), `thesis/chapters/chuong_1..5.md`
  - Dependencies: `requirements.txt` (added platform markers so `onnxruntime-gpu`/`nvidia-ml-py` target Windows/Linux while `onnxruntime` targets macOS arm64 cleanly), `requirements-colab-eval.txt`
  - Configurations & Data: `configs/hardware_profiles.yaml`, `configs/models.yaml`, `configs/ablation_configs.yaml`, `configs/domains/*.yaml`, `data/knowledge_base/products_*.json`, `data/processed/test_benchmark_sample.jsonl`
  - Core Source & Tests: `src/domain/schemas.py`, `src/preprocessing/text_normalizer.py`, `src/nlp/rag_and_verifier.py`, `src/nlp/ollama_slm.py`, `src/audio_visual/{preprocess_face_roi.py,tts_engine.py,lipsync_engine.py}`, `src/pipeline/realtime_assistant.py`, `src/app/local_demo_ui.py`, `evaluation/{metrics.py,run_ablation.py}`, `notebooks/*.ipynb`, `tests/test_core_pipeline.py`
- **Verification Executed:**
  - Activated git hook path: `git config core.hooksPath .githooks`
  - Created `.venv` (`Python 3.11.9`) and installed `requirements.txt` (`PyYAML`, `numpy 1.26.4`, `scipy`, `opencv-python`, `mediapipe`, `onnxruntime`, `piper-tts`, `imageio-ffmpeg`, `fastapi`, `uvicorn`, `websockets`, `httpx`, `psutil`) with `0` dependency conflicts.
  - Executed `PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -v` → **Ran 8 tests, OK (0 errors, 0 failures)**.
- **Status:** Ready to commit and push to `origin/main`.

---

## Step 02 — Harden Multi-Domain `VietEcomTextNormalizer` & Expand Unit Tests
- **Timestamp:** `2026-12-23T14:11:00+07:00`
- **Commit Scope:** `feat(normalizer)`
- **Objective:** Upgrade `VietEcomTextNormalizer` so zero raw digits, slashes, ranges, or unexpanded abbreviations leak into Vietnamese TTS across both Fashion and Đồng Nai OCOP domains.
- **Files Modified:**
  - `src/preprocessing/text_normalizer.py`:
    - Added numeric/weight/price range expansion (`48-78kg` → `bốn mươi tám đến bảy mươi tám ký`, `10-14 ngày` → `mười đến mười bốn ngày`, `149k-199k` → `một trăm bốn mươi chín đến một trăm chín mươi chín nghìn đồng`).
    - Added per-unit slash expansion (`275k/thùng` → `... một thùng`, `/hộp`, `/kg`, `/túi`, `/lốc`, `/chai`).
    - Added single-digit & zero-padded height forms (`1m7` → `một mét bảy mươi`, `1m05` → `một mét lẻ năm`), volume units (`ml`, `lít`), star ratings (`OCOP 4*` → `ô cốp bốn sao`), temperature ranges (`20-25 độ C` → `hai mươi đến hai mươi lăm độ xê`), ISO dates (`YYYY-MM-DD`), slash size lists (`size M/L/XL`), zero-thousand millions (`1.005.000đ`, `1.000.500đ`), Vietnamese `đc`/`ship`/`COD`, and standalone integer/decimal fallback.
  - `tests/test_core_pipeline.py`: Added multi-domain range, slash-unit, ISO date, zero-thousand million, volume, and zero-remaining-digit assertions.
- **Verification Executed:**
  - `PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -v` → **Ran 10 tests in 0.497s, OK (0 errors, 0 failures)**.
- **Status:** Committed and pushed to `origin/main` via `.githooks/pre-push`.
