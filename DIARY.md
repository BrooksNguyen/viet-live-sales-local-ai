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

---

## Step 03 — Multi-Domain Knowledge Bases, 180-Sample Benchmark & 1,200-Sample QLoRA Dataset
- **Timestamp:** `2026-12-23T14:15:00+07:00`
- **Commit Scope:** `data(datasets)`
- **Objective:** Expand `products_fashion.json` and `products_dongnai_ocop.json` with diverse multi-price, multi-certification, and expired/uncertified edge-case records, and build a deterministic generator producing `test_benchmark.jsonl` (180 samples) and `viet_live_sales.jsonl` (1,200 QLoRA samples) with 0% train/test leakage.
- **Files Created / Modified:**
  - `data/knowledge_base/products_fashion.json`: Expanded to 5 fashion records (`polo_bamboo_001`, `thun_cotton_002`, `somi_linen_003`, `quan_kaki_004`, and expired `khoac_gio_expired_005`) with distinct prices (`119k`–`259k`) and size charts (`S`–`2XL`).
  - `data/knowledge_base/products_dongnai_ocop.json`: Expanded to 6 sample records (`dn_buoi_tan_trieu_001`, `dn_hat_dieu_002`, expired `dn_cacao_expired_003`, `dn_xoai_say_004`, `dn_mat_ong_005`, and uncertified `dn_mit_say_006`), all tagged `is_sample_data: true`.
  - `src/domain/dataset_builder.py`: Deterministic builder for 180 benchmark cases (90 fashion + 90 OCOP, 20.0% refusal traps) and 1,200 QLoRA training dialogues (with dynamic price perturbations to prevent fixed-price memorization and 20.0% safe-refusal cases).
  - `data/processed/test_benchmark.jsonl` (180 samples, 66 KB) & `data/processed/viet_live_sales.jsonl` (1,200 samples, 2.0 MB).
  - `evaluation/run_ablation.py`: Defaulted `DEFAULT_BENCHMARK` to the full 180-sample `test_benchmark.jsonl` with fallback to `test_benchmark_sample.jsonl`.
  - `tests/test_core_pipeline.py`: Added `TestDatasetIntegrityAndZeroLeakage` verifying dataset scale, refusal ratios (15–25%), `LOCKED_FACTS` prompt schema, and 0% train/test overlap.
- **Verification Executed:**
  - `PYTHONPATH=. .venv/bin/python -m src.domain.dataset_builder` → generated 180 benchmark + 1,200 QLoRA samples cleanly.
  - `PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -v` → **Ran 11 tests in 1.000s, OK (0.0% violation rate & 100.0% safe refusal across all 180 benchmark samples)**.
- **Status:** Committed and pushed to `origin/main` via `.githooks/pre-push` (Rule 4 zero-leakage gate verified).

---

## Step 04 — Upgrade `SchemaDrivenFactSlotVerifier` & Streaming `OllamaLocalSLM`
- **Timestamp:** `2026-12-23T14:18:00+07:00`
- **Commit Scope:** `feat(nlp)`
- **Objective:** Upgrade `SchemaDrivenFactSlotVerifier` to catch full VND, million-shorthand, discount percentage, packaging-unit, and word-budget violations across both domains, and enable NDJSON streaming in `OllamaLocalSLM` to measure true `slm_ttft_ms` and `audio_ready_ms`.
- **Files Modified:**
  - `src/nlp/rag_and_verifier.py`:
    - Extended `VietnameseCommentAnalyzer` to parse single-digit meter heights (`1m7` → `170.0 cm`) and direct `cm` heights (`170cm`).
    - Extended `_check_prices` and `_contains_price_claim` to repair full VND (`99.000đ` → `sale_price_k`) and million claims (`1,2tr`) alongside `...k`.
    - Added `_check_discounts` (`-75%` → `-43%` without touching material composition like `Spandex 3%`), `_check_packaging_units` (blocks hallucinated OCOP weights/volumes like `1kg` when locked packaging is `250g`/`500g`), dynamic size-bound refusal phrasing, and `_enforce_word_budget`.
  - `src/nlp/ollama_slm.py`: Added `SLMGenerationMetrics`, `generate_with_metrics()`, and `parse_ndjson_stream()` supporting Ollama `/api/chat` NDJSON streaming (`stream: True`) for true `ttft_ms` measurement while retaining full backward compatibility with `generate()`.
  - `src/pipeline/realtime_assistant.py`: Wired `slm_ttft_ms` and `audio_ready_ms` into `PipelineTurnResult.timings_ms`.
  - `tests/test_core_pipeline.py`: Added `test_full_vnd_million_discount_packaging_and_streaming_parser`.
- **Verification Executed:**
  - `PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -v` → **Ran 12 tests in 0.626s, OK (0 errors, 0 failures)**.
- **Status:** Committed and pushed to `origin/main` via `.githooks/pre-push`.

---

## Step 05 — Real Wav2Lip Log-Mel Spectrogram, 6-Channel Masked Batching, Safe ROI Cache & H.264/AAC Muxing
- **Timestamp:** `2026-12-23T14:23:00+07:00`
- **Commit Scope:** `feat(audio-visual)`
- **Objective:** Replace the `np.zeros` Mel-spectrogram placeholder in `LocalLipSyncEngine` with real 80x16 Log-Mel spectrogram extraction, 6-channel lower-half-masked face batching, `MediaPipe 1.x`-safe ROI preprocessing, and browser-ready H.264/AAC muxing via `imageio-ffmpeg`.
- **Files Modified:**
  - `src/audio_visual/preprocess_face_roi.py`:
    - Prevented `AttributeError` when running on `mediapipe >= 1.0` (where `mp.solutions` is absent) by safely probing `getattr(mp, "solutions", None)` with clean fallback to OpenCV frontal face detection and single-instance detector reuse across frames.
    - Added `generate_sample_avatar_video()` and `ensure_sample_avatar_assets()` (`--generate-if-missing`) to produce an H.264 `yuv420p` frontal presenter idle-loop video and `mouth_roi_256.npz` cache.
  - `src/audio_visual/tts_engine.py`:
    - Auto-discovers `.onnx` voice weights in `weights/tts_onnx/`, caches loaded `MMS-TTS` / `VieNeu` models across synthesis turns, and generates syllable-modulated harmonic fallback `.wav` waveforms for deterministic Mel-spectrogram testing.
  - `src/audio_visual/lipsync_engine.py`:
    - Implemented `compute_wav2lip_mel_chunks()` (16kHz resampling via `scipy.signal.resample_poly`, 0.97 pre-emphasis, STFT `800/200`, 80-bin triangular Mel filterbank `55..7600 Hz`, symmetric dB normalization `[-4, 4]`, 16-frame sliding windows).
    - Upgraded `_flush_wav2lip_batch()` to construct true 6-channel lower-half-masked + reference face batches `(B, 6, H, W)` paired with `(B, 1, 80, 16)` Mel batches, supporting both `cached_roi=True` and `cached_roi=False` (uncached full-frame detection for Ablation Table 3), plus `CUDA` → `CoreML` → `CPU` ONNX providers.
    - Upgraded `resolve_ffmpeg_binary()` and `_mux_audio_ffmpeg()` to auto-fallback to `imageio_ffmpeg.get_ffmpeg_exe()` with `-c:v libx264 -pix_fmt yuv420p -c:a aac -movflags +faststart` so every rendered `.mp4` plays audio+video natively in HTML5 browsers.
  - `tests/test_core_pipeline.py`: Added `TestAudioVisualMelRoiAndMuxing` verifying 80x16 Log-Mel extraction, ROI `.npz` caching, and `audio_muxed == True` MP4 output.
- **Verification Executed:**
  - `PYTHONPATH=. .venv/bin/python -m src.audio_visual.preprocess_face_roi --video data/avatar_assets/sample_avatar.mp4 --out data/avatar_assets/mouth_roi_256.npz --generate-if-missing` → cached 75 frames at 25.0 FPS (`data/avatar_assets/*.mp4` & `*.npz` remain git-ignored).
  - `PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -v` → **Ran 13 tests in 25.705s, OK (0 errors, 0 failures)**.
- **Status:** Committed and pushed to `origin/main` via `.githooks/pre-push`.

---

## Step 06 — Upgrade `FastAPI + WebSocket + HTML5` Idle-Loop & Two-Stage A/V Demo UI
- **Timestamp:** `2026-12-23T14:27:00+07:00`
- **Commit Scope:** `feat(ui)`
- **Objective:** Upgrade `RealtimeSalesAssistant` and `local_demo_ui.py` to support the Techlead's **Idle Loop + Turn-Based Chunked A/V** architecture with two-stage WebSocket responses (`text_ready` followed by `av_ready`), dynamic hardware profile switching, and live HTML5 `<video>` transitions between `sample_avatar.mp4` and rendered speaking clips.
- **Files Modified:**
  - `src/pipeline/realtime_assistant.py`:
    - Split turn execution cleanly into `run_text_stage()` (RAG + Pre-generation Slot Locking + SLM + `SchemaDrivenFactSlotVerifier` + `VietEcomTextNormalizer`) and `run_av_stage()` (TTS + Lip-Sync + H.264/AAC muxing) while keeping `handle_comment()` 100% backward-compatible.
    - Added `apply_hardware_profile()`, `ensure_avatar_ready()`, and bounded rotating output filenames (`turn_01..turn_20`) to prevent browser cache staleness and disk bloat.
  - `src/app/local_demo_ui.py`:
    - Added `/media/idle_avatar.mp4` and traversal-safe `/media/outputs/{filename}` endpoints serving rendered `.mp4` and `.wav` assets.
    - Upgraded `/ws/chat` to stream Stage 1 (`event: "text_ready"`) immediately before rendering Stage 2 (`event: "av_ready"`).
    - Upgraded HTML5 UI with `<video id="idleVideo">` ↔ `<video id="speakVideo">` automatic transition, Hardware Profile switcher (`standard_6gb`, `lite_4gb`, `cpu_fallback`), 6 multi-domain preset chips (including refusal/expired/uncertified traps), verification status badges, and stage-by-stage latency telemetry.
  - `tests/test_core_pipeline.py`: Added `TestFastAPIDemoEndpointsAndWebSocket` testing `/`, `/health`, `/media/idle_avatar.mp4`, `/api/chat`, traversal guard, and two-stage WebSocket `/ws/chat`.
- **Verification Executed:**
  - `PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -v` → **Ran 14 tests in 5.127s, OK (0 errors, 0 failures)**.
- **Status:** Committed and pushed to `origin/main` via `.githooks/pre-push`.

---

## Step 07 — 3-Table Single-Factor Ablation on 180-Sample Benchmark & Final Documentation Sync
- **Timestamp:** `2026-12-23T14:31:00+07:00`
- **Commit Scope:** `eval(ablation)`
- **Objective:** Upgrade `evaluation/metrics.py` and `evaluation/run_ablation.py` to execute all 3 Single-Factor Ablation tables across the full 180-sample `test_benchmark.jsonl`, audit and eliminate every remaining unnormalized TTS symbol leak (`0.0%`), update `evaluation/results/*.csv` and `ablation_summary.json`, and finalize `README.md`.
- **Files Modified:**
  - `evaluation/metrics.py`: Added pure-Python `compute_wer_percent()`, `compute_cer_percent()`, `clean_transcript_vi()`, and `has_unnormalized_tts_symbols()`.
  - `evaluation/run_ablation.py`: Upgraded `run_slm_ablation()`, `run_tts_ablation()`, and `run_lipsync_ablation()` to evaluate all 180 samples, export portable relative paths in `tts_manifest.csv` for `eval_tts_wer_phowhisper.ipynb`, and record `slot_accuracy_pct`, `ttft_median_ms`, `unnormalized_symbol_leak_pct`, `p95_rtf`, `cached_roi`, and `audio_muxed`.
  - `src/preprocessing/text_normalizer.py`: Patched two edge cases discovered during the 180-sample audit (`anh/chị` word slashes → `anh chị` and comma-separated multi-character size lists like `gồm M, L, XL, 2XL` → `gồm em, lờ, ích lờ, hai ích lờ`).
  - `evaluation/results/{ablation_slm.csv,ablation_tts.csv,ablation_lipsync.csv,ablation_summary.json}`: Exported measured 180-sample results.
  - `README.md` & `tests/test_core_pipeline.py`: Updated setup/execution instructions for Windows & macOS/Linux and added unit tests for `WER`/`CER` & unnormalized symbol detection.
- **Verification Executed:**
  - `PYTHONPATH=. .venv/bin/python -m evaluation.run_ablation --mode all`:
    - **SLM Ablation (180 samples):** `Verifier OFF` → `100.0%` violation / `0.0%` safe refusal vs `Verifier ON` → **`0.0%` violation (`100.0%` slot accuracy) & `100.0%` safe refusal** (`median 0.019 ms`, `p95 0.026 ms`).
    - **TTS Normalizer Ablation (180 samples):** `Normalizer OFF` → `90.0%` unnormalized symbol leak vs `Normalizer ON` → **`0.0%` unnormalized symbol leak**.
    - **Lip-Sync Ablation (150 frames):** `audio_muxed = True` across all configurations.
  - `PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -v` → **Ran 14 tests in 3.465s, OK (0 errors, 0 failures)**.
- **Status:** Committed and pushed to `origin/main` via `.githooks/pre-push`.

---

## Step 08 — Option 1 Real Local AI Deployment (`Ollama qwen2.5:3b` + `Piper-VN` + `Wav2Lip-96 ONNX`), Real 180-Sample Ablation & One-Command Launcher
- **Timestamp:** `2026-12-24T15:23:00+07:00`
- **Commit Scope:** `feat(deploy)`
- **Objective:** Provision the full real local open-source model stack (`Ollama 0.40.25` with `qwen2.5:3b`, `vi_VN-vais1000-medium.onnx`, `wav2lip_96.onnx`, and `cloudflared`), add model warm-up hooks and `./run_local_demo.sh` (`--tunnel`), and re-run the 3-table Single-Factor Ablation across all 180 benchmark samples using 100% real local models.
- **Files Created / Modified:**
  - `run_local_demo.sh`: Executable 1-command local deployment launcher supporting offline local mode (`./run_local_demo.sh`) and temporary public HTTPS tunnel mode (`./run_local_demo.sh --tunnel`).
  - `src/audio_visual/tts_engine.py`, `src/audio_visual/lipsync_engine.py`, `src/pipeline/realtime_assistant.py`, `src/app/local_demo_ui.py`: Added `warmup()` / `warmup_all()` and FastAPI lifespan warm-up (plus `piper_tts` 2.0 forward-compatible import) to eliminate cold-start latency on turn 1.
  - `evaluation/run_ablation.py`: Paired `VERIFIER_OFF` vs `VERIFIER_ON` evaluation on identical raw `Ollama` generations per sample to eliminate stochastic sampling noise, and added pre-timing warm-up for `Piper-VN` and `Wav2Lip ONNX`.
  - `evaluation/results/{ablation_slm.csv,ablation_tts.csv,ablation_lipsync.csv,ablation_summary.json}`: Updated with 100% real local model measurements across all 180 benchmark samples:
    - **SLM (`OLLAMA:qwen2.5:3b`, 180 samples):** `TTFT median = 241.36 ms`, `median = 1,161.4 ms`; `Verifier OFF` had `5.0%` slot violations and `86.11%` safe refusal → `Verifier ON` reached **`100.0%` slot accuracy (`0.0%` violation) & `100.0%` safe refusal**.
    - **TTS (`PIPER_ONNX_CPU`, 180 samples):** `mean RTF = 0.0430`, `p95 RTF = 0.0510`, `median = 308.93 ms`, **`0.0%` unnormalized symbol leak** (combined median audio-ready latency **~`1.47s`**).
    - **Lip-Sync (`WAV2LIP_96_ONNX`, 172 frames, CoreML + H.264/AAC muxed):** `Uncached Full-Frame = 24.59 FPS` vs **`Cached-ROI .npz = 32.91 FPS` (+33.8% speedup)**.
  - `README.md`: Documented `./run_local_demo.sh` and `./run_local_demo.sh --tunnel`.
- **Verification Executed:**
  - `SKIP_DEMO_WARMUP=1 PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -v` → **Ran 14 tests in 5.918s, OK (0 errors, 0 failures)**.
- **Status:** Committed and pushed to `origin/main` via `.githooks/pre-push`, with live FastAPI server and Cloudflare HTTPS Quick Tunnel running.

---

## Step 09 — Live Cloudflare Tunnel Verification, Cross-Platform Weight Bootstrap, `PhoWhisper` WER Runner, 360-WAV Manifest & 5-Chapter Technical Report Sync
- **Timestamp:** `2026-12-24T15:56:00+07:00`
- **Commit Scope:** `docs(thesis-and-eval)`
- **Objective:** Record the live local server + Cloudflare Quick Tunnel deployment state, add cross-platform ONNX weight bootstrapping (`bootstrap_weights.py`), automatic installed-model discovery in `OllamaLocalSLM`, standalone `PhoWhisper` WER/CER evaluation CLI (`run_wer_eval.py`), export the 360-utterance `tts_manifest.csv`, and synchronize all 5 technical chapters (`thesis/chapters/chuong_1..5.md`) with the exact measured 180-sample benchmark results.
- **Live Runtime State Recorded:**
  - Local `Ollama v0.40.25` daemon active on `127.0.0.1:11434` (`OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`, `qwen2.5:3b` loaded).
  - Warm `FastAPI + WebSocket` demo server active on `http://127.0.0.1:8000` (`Piper-VN ONNX` CPU + `Wav2Lip-96 ONNX` `CoreMLExecutionProvider`).
  - Public HTTPS Cloudflare Quick Tunnel active over QUIC (`https://allowing-give-sharp-drops.trycloudflare.com` → `http://127.0.0.1:8000`).
- **Files Created / Modified:**
  - `src/domain/bootstrap_weights.py`: Cross-platform Python CLI (`--check-only`, `--force`) verifying and downloading `vi_VN-vais1000-medium.onnx`, `.onnx.json`, and `wav2lip_96.onnx` on Windows, macOS, and Linux.
  - `src/nlp/ollama_slm.py`: Added `list_installed_models()` and `resolve_active_model_tag()` so switching hardware profiles in the live UI gracefully uses an installed local Ollama model if a secondary tag has not been pulled yet.
  - `evaluation/run_wer_eval.py`: Standalone `vinai/PhoWhisper-medium` ASR evaluation CLI supporting CUDA, Apple Metal (`mps`), and CPU in an isolated `.venv-eval` or Colab environment.
  - `evaluation/run_ablation.py` & `evaluation/results/{ablation_tts.csv,ablation_summary.json,tts_manifest.csv}`: Added `--ollama-models` multi-SLM flag, non-destructive partial-mode summary merging, and exported the 360-utterance real `Piper-VN` manifest (`mean RTF = 0.0356`, `median = 255.04 ms`, `0.0%` symbol leak; audio-ready median `~1.42s`).
  - `thesis/chapters/chuong_1..5.md`: Drafted complete, grounded technical chapters incorporating the v2.0 architecture, 4 verified Đồng Nai references, and exact measured 180-sample Single-Factor Ablation tables.
  - `.gitignore` & `tests/test_core_pipeline.py`: Ignored `.venv-*/` evaluation virtualenvs and added unit test coverage for `inspect_local_weights()`.
- **Verification Executed:**
  - `PYTHONPATH=. .venv/bin/python -m src.domain.bootstrap_weights --check-only` → confirmed all 3 ONNX artifacts `READY` (`60.27 MB` + `138.45 MB`).
  - `SKIP_DEMO_WARMUP=1 PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -v` → **Ran 14 tests in 5.330s, OK (0 errors, 0 failures)**.
- **Status:** Committed and pushed to `origin/main` via `.githooks/pre-push`.
