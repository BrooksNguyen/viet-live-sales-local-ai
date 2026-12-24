#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LocalLipSyncEngine — Wav2Lip ONNX (80x16 Log-Mel + 6-ch Masked Face + Feather Mask) & FFmpeg/imageio-ffmpeg."""

from __future__ import annotations

import math
import shutil
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from src.audio_visual.preprocess_face_roi import detect_face_bbox_bgr
from src.domain.schemas import PROJECT_ROOT, LipSyncResult


WAV2LIP_SAMPLE_RATE = 16000
WAV2LIP_N_FFT = 800
WAV2LIP_HOP_LENGTH = 200
WAV2LIP_WIN_LENGTH = 800
WAV2LIP_N_MELS = 80
WAV2LIP_MEL_STEP_SIZE = 16


def resolve_ffmpeg_binary() -> Optional[str]:
    """Tim FFmpeg trong he thong hoac binary dong goi san trong imageio-ffmpeg."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg  # type: ignore

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).exists():
            return str(bundled)
    except Exception:
        return None
    return None


def compute_wav2lip_mel_chunks(wav_path: Path, fps: float = 25.0):
    """Trich xuat danh sach Mel-spectrogram cua so (80, 16) chuan Wav2Lip tu tep .wav (chi dung numpy/scipy)."""
    import numpy as np  # type: ignore
    from scipy import signal  # type: ignore

    with wave.open(str(wav_path), "rb") as handle:
        src_rate = int(handle.getframerate() or WAV2LIP_SAMPLE_RATE)
        n_channels = int(handle.getnchannels() or 1)
        sampwidth = int(handle.getsampwidth() or 2)
        raw_bytes = handle.readframes(handle.getnframes())

    if not raw_bytes or sampwidth != 2:
        waveform = np.zeros(WAV2LIP_SAMPLE_RATE, dtype=np.float32)
        src_rate = WAV2LIP_SAMPLE_RATE
    else:
        pcm = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if n_channels > 1:
            pcm = pcm.reshape(-1, n_channels).mean(axis=1)
        waveform = pcm

    if src_rate != WAV2LIP_SAMPLE_RATE and waveform.size > 0:
        gcd = math.gcd(src_rate, WAV2LIP_SAMPLE_RATE)
        waveform = signal.resample_poly(
            waveform,
            WAV2LIP_SAMPLE_RATE // gcd,
            src_rate // gcd,
        ).astype(np.float32)

    if waveform.size < WAV2LIP_WIN_LENGTH:
        waveform = np.pad(waveform, (0, WAV2LIP_WIN_LENGTH - waveform.size))

    # Pre-emphasis filter (k = 0.97)
    emphasized = np.append(waveform[0], waveform[1:] - 0.97 * waveform[:-1]).astype(np.float32)

    # STFT magnitude
    _, _, zxx = signal.stft(
        emphasized,
        fs=WAV2LIP_SAMPLE_RATE,
        window="hann",
        nperseg=WAV2LIP_WIN_LENGTH,
        noverlap=WAV2LIP_WIN_LENGTH - WAV2LIP_HOP_LENGTH,
        nfft=WAV2LIP_N_FFT,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(zxx).astype(np.float32)

    # 80-bin triangular Mel filterbank (55 Hz .. 7600 Hz)
    mel_basis = _build_mel_filterbank(
        sample_rate=WAV2LIP_SAMPLE_RATE,
        n_fft=WAV2LIP_N_FFT,
        n_mels=WAV2LIP_N_MELS,
        fmin=55.0,
        fmax=7600.0,
    )
    mel_power = np.maximum(1e-5, np.dot(mel_basis, mag))
    log_mel = 20.0 * np.log10(mel_power) - 20.0
    # Normalize dB [-100..0] -> symmetric [-4.0..4.0]
    norm_mel = np.clip((2.0 * 4.0) * ((log_mel - (-100.0)) / 100.0) - 4.0, -4.0, 4.0).astype(np.float32)

    mel_idx_multiplier = 80.0 / max(fps, 1.0)
    duration_sec = waveform.size / float(WAV2LIP_SAMPLE_RATE)
    total_video_frames = max(1, int(round(duration_sec * fps)))

    chunks = []
    for frame_idx in range(total_video_frames):
        start_idx = int(round(frame_idx * mel_idx_multiplier))
        if start_idx + WAV2LIP_MEL_STEP_SIZE > norm_mel.shape[1]:
            window = norm_mel[:, max(0, norm_mel.shape[1] - WAV2LIP_MEL_STEP_SIZE) :]
            if window.shape[1] < WAV2LIP_MEL_STEP_SIZE:
                window = np.pad(window, ((0, 0), (0, WAV2LIP_MEL_STEP_SIZE - window.shape[1])), mode="edge")
        else:
            window = norm_mel[:, start_idx : start_idx + WAV2LIP_MEL_STEP_SIZE]
        chunks.append(window)
    return chunks


def _build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float,
    fmax: float,
):
    import numpy as np  # type: ignore

    def _hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def _mel_to_hz(mel_val: float) -> float:
        return 700.0 * (10.0 ** (mel_val / 2595.0) - 1.0)

    mel_points = np.linspace(_hz_to_mel(fmin), _hz_to_mel(min(fmax, sample_rate / 2.0)), n_mels + 2)
    hz_points = np.array([_mel_to_hz(float(m)) for m in mel_points], dtype=np.float32)
    bins = np.floor((n_fft + 1) * hz_points / float(sample_rate)).astype(int)

    n_freqs = n_fft // 2 + 1
    weights = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for k in range(left, min(center, n_freqs)):
            weights[m - 1, k] = (k - left) / float(center - left)
        for k in range(center, min(right, n_freqs)):
            weights[m - 1, k] = (right - k) / float(right - center)
    return weights


@dataclass(frozen=True)
class LipSyncConfig:
    """Cau hinh dong bo khau hinh 2D."""

    mode: str = "wav2lip_onnx"
    roi_size: int = 96
    batch_size: int = 8
    target_fps: float = 25.0
    gpu_mem_limit_mb: int = 1536
    cached_roi: bool = True
    onnx_model_path: Optional[Path] = None
    avatar_video_path: Optional[Path] = None
    roi_cache_path: Optional[Path] = None
    output_dir: Path = Path("tmp_outputs")


class LocalLipSyncEngine:
    """Ho tro Wav2Lip ONNX (GPU/CoreML/CPU) kem feather mask va fallback OpenCV 2D Viseme (CPU)."""

    def __init__(self, config: Optional[LipSyncConfig] = None):
        self.config = config or LipSyncConfig()
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self._ort_session = None

    def _resolve_onnx_path(self) -> Optional[Path]:
        if self.config.onnx_model_path and self.config.onnx_model_path.exists():
            return self.config.onnx_model_path
        candidate = PROJECT_ROOT / "weights" / "lipsync_onnx" / f"wav2lip_{self.config.roi_size}.onnx"
        if candidate.exists():
            return candidate
        generic = PROJECT_ROOT / "weights" / "lipsync_onnx" / "wav2lip.onnx"
        if generic.exists():
            return generic
        return None

    def _resolve_avatar_video_path(self) -> Optional[Path]:
        if self.config.avatar_video_path and self.config.avatar_video_path.exists():
            return self.config.avatar_video_path
        default_vid = PROJECT_ROOT / "data" / "avatar_assets" / "sample_avatar.mp4"
        return default_vid if default_vid.exists() else None

    def _resolve_roi_cache_path(self) -> Optional[Path]:
        if self.config.roi_cache_path and self.config.roi_cache_path.exists():
            return self.config.roi_cache_path
        default_npz = PROJECT_ROOT / "data" / "avatar_assets" / "mouth_roi_256.npz"
        return default_npz if default_npz.exists() else None

    def render(self, wav_path: str, output_stem: str = "reply") -> LipSyncResult:
        """Render video khau hinh khop audio va mux am thanh H.264/AAC qua FFmpeg."""
        t0 = time.perf_counter()
        audio_duration = self._wav_duration(Path(wav_path))
        frames_count = max(1, int(round(audio_duration * self.config.target_fps)))
        out_mp4 = self.config.output_dir / f"{output_stem}.mp4"

        if self.config.mode == "wav2lip_onnx" and self._can_run_wav2lip():
            backend, output_path, feather_used, muxed, rendered = self._render_wav2lip_onnx(wav_path, out_mp4)
            frames_count = rendered
        else:
            backend, output_path, feather_used, muxed = self._render_viseme_fallback(
                wav_path,
                out_mp4,
                frames_count,
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        actual_fps = round(frames_count / max(elapsed_ms / 1000.0, 0.001), 2)
        return LipSyncResult(
            mode=self.config.mode,
            backend=backend,
            output_video_path=output_path,
            roi_size=self.config.roi_size,
            fps=actual_fps,
            frames_rendered=frames_count,
            compute_ms=elapsed_ms,
            feather_mask_used=feather_used,
            audio_muxed=muxed,
        )

    def _can_run_wav2lip(self) -> bool:
        onnx_ok = self._resolve_onnx_path() is not None
        video_ok = self._resolve_avatar_video_path() is not None
        cache_ok = (not self.config.cached_roi) or (self._resolve_roi_cache_path() is not None)
        return bool(onnx_ok and video_ok and cache_ok)

    def warmup(self) -> bool:
        """Khoi tao va bien dich san ONNX session (CUDA/CoreML/CPU) de tranh do tre cold-start."""
        if self.config.mode != "wav2lip_onnx" or not self._can_run_wav2lip():
            return False
        import numpy as np  # type: ignore

        session = self._load_onnx_session()
        mel_name, face_name = self._identify_onnx_inputs(session.get_inputs())
        sz = self.config.roi_size
        dummy_mel = np.zeros((1, 1, 80, 16), dtype=np.float32)
        dummy_face = np.zeros((1, 6, sz, sz), dtype=np.float32)
        session.run(None, {mel_name: dummy_mel, face_name: dummy_face})
        return True

    def _load_onnx_session(self):
        import onnxruntime as ort  # type: ignore

        if self._ort_session is not None:
            return self._ort_session

        onnx_path = self._resolve_onnx_path()
        if onnx_path is None:
            raise FileNotFoundError("Khong tim thay tep trong so Wav2Lip ONNX.")

        available = ort.get_available_providers()
        providers = []
        if "CUDAExecutionProvider" in available and self.config.gpu_mem_limit_mb > 0:
            cuda_opts = {
                "gpu_mem_limit": self.config.gpu_mem_limit_mb * 1024 * 1024,
                "arena_extend_strategy": "kSameAsRequested",
            }
            providers.append(("CUDAExecutionProvider", cuda_opts))
        elif "CoreMLExecutionProvider" in available and self.config.gpu_mem_limit_mb > 0:
            providers.append("CoreMLExecutionProvider")
        providers.append("CPUExecutionProvider")

        self._ort_session = ort.InferenceSession(str(onnx_path), providers=providers)
        print(f"[LipSync] ONNX active providers: {self._ort_session.get_providers()}")
        return self._ort_session

    def _render_wav2lip_onnx(self, wav_path: str, out_mp4: Path):
        """Suy luan Wav2Lip ONNX theo batch voi 80x16 Log-Mel + 6-ch Masked Face + Feather Mask."""
        try:
            import cv2  # type: ignore
            import numpy as np  # type: ignore
        except ImportError:
            return ("OPENCV_MISSING_SKIP", None, False, False, 0)

        session = self._load_onnx_session()
        video_path = self._resolve_avatar_video_path()
        assert video_path is not None

        mel_chunks = compute_wav2lip_mel_chunks(Path(wav_path), fps=self.config.target_fps)
        total_frames = len(mel_chunks)

        bboxes: Optional[np.ndarray] = None
        cascade = None
        if self.config.cached_roi:
            cache_path = self._resolve_roi_cache_path()
            assert cache_path is not None
            bboxes = np.load(str(cache_path))["bboxes"]
        else:
            cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

        cap = cv2.VideoCapture(str(video_path))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 480)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        raw_mp4 = out_mp4.with_suffix(".raw.mp4")
        writer = cv2.VideoWriter(
            str(raw_mp4),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.config.target_fps,
            (width, height),
        )

        roi_sz = self.config.roi_size
        mask = self._build_elliptical_feather_mask(roi_sz)
        inputs_meta = session.get_inputs()
        mel_input_name, face_input_name = self._identify_onnx_inputs(inputs_meta)

        frames_buffer: List[Tuple[np.ndarray, Tuple[int, int, int, int], np.ndarray]] = []
        last_box = (int(width * 0.25), int(height * 0.16), int(width * 0.75), int(height * 0.72))

        for idx, mel_win in enumerate(mel_chunks):
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
                if not ok:
                    break
            if bboxes is not None and len(bboxes) > 0:
                x1, y1, x2, y2 = [int(v) for v in bboxes[idx % len(bboxes)]]
            else:
                detected = detect_face_bbox_bgr(frame, cascade=cascade)
                if detected is not None:
                    last_box = detected
                x1, y1, x2, y2 = last_box
            frames_buffer.append((frame, (x1, y1, x2, y2), mel_win))

            if len(frames_buffer) >= max(1, self.config.batch_size):
                self._flush_wav2lip_batch(
                    session,
                    mel_input_name,
                    face_input_name,
                    frames_buffer,
                    roi_sz,
                    mask,
                    writer,
                )
                frames_buffer.clear()

        if frames_buffer:
            self._flush_wav2lip_batch(
                session,
                mel_input_name,
                face_input_name,
                frames_buffer,
                roi_sz,
                mask,
                writer,
            )
            frames_buffer.clear()

        cap.release()
        writer.release()
        muxed = self._mux_audio_ffmpeg(raw_mp4, Path(wav_path), out_mp4)
        cache_tag = "CACHED" if self.config.cached_roi else "UNCACHED"
        return (f"WAV2LIP_{roi_sz}_ONNX_{cache_tag}", str(out_mp4 if muxed else raw_mp4), True, muxed, total_frames)

    @staticmethod
    def _identify_onnx_inputs(inputs_meta) -> Tuple[str, str]:
        """Nhan dien ten tensor dau vao cho Mel (B,1,80,16) va Face (B,6,H,W)."""
        if len(inputs_meta) < 2:
            raise ValueError("Mo hinh Wav2Lip ONNX phai co 2 dau vao (mel & face).")
        first_name, second_name = inputs_meta[0].name, inputs_meta[1].name
        first_shape = inputs_meta[0].shape
        if "audio" in first_name.lower() or "mel" in first_name.lower() or (len(first_shape) == 4 and first_shape[1] == 1):
            return first_name, second_name
        return second_name, first_name

    @classmethod
    def _flush_wav2lip_batch(
        cls,
        session,
        mel_name: str,
        face_name: str,
        batch_items,
        roi_sz: int,
        mask,
        writer,
    ) -> None:
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        face_tensors = []
        mel_tensors = []
        valid_indices = []

        for b_idx, (frame, (x1, y1, x2, y2), mel_win) in enumerate(batch_items):
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            # Reference RGB/BGR normalized [0..1] + lower-half masked target -> 6 channels
            resized = cv2.resize(crop, (roi_sz, roi_sz)).astype(np.float32) / 255.0
            masked = resized.copy()
            masked[roi_sz // 2 :, :, :] = 0.0
            six_ch = np.transpose(np.concatenate([masked, resized], axis=2), (2, 0, 1))
            face_tensors.append(six_ch)
            mel_tensors.append(mel_win[None, :, :])  # (1, 80, 16)
            valid_indices.append(b_idx)

        preds = None
        if face_tensors:
            face_batch = np.stack(face_tensors, axis=0).astype(np.float32)
            mel_batch = np.stack(mel_tensors, axis=0).astype(np.float32)
            preds = session.run(None, {mel_name: mel_batch, face_name: face_batch})[0]

        pred_cursor = 0
        valid_set = set(valid_indices)
        for b_idx, (frame, (x1, y1, x2, y2), _) in enumerate(batch_items):
            if b_idx in valid_set and preds is not None:
                pred = preds[pred_cursor]
                pred_cursor += 1
                pred_img = (np.clip(np.transpose(pred, (1, 2, 0)), 0.0, 1.0) * 255.0).astype(np.uint8)
                crop = frame[y1:y2, x1:x2]
                pred_resized = cv2.resize(pred_img, (crop.shape[1], crop.shape[0]))
                frame[y1:y2, x1:x2] = cls._blend_with_feather(crop, pred_resized, mask)
            writer.write(frame)

    def _render_viseme_fallback(self, wav_path: str, out_mp4: Path, frames_count: int):
        """Fallback 0 VRAM tren CPU: dieu khien khau hinh Viseme tren avatar mau & mux audio H.264/AAC."""
        try:
            import cv2  # type: ignore
            import numpy as np  # type: ignore
        except ImportError:
            return ("OPENCV_VISEME_METADATA_ONLY", None, False, False)

        avatar_vid = self._resolve_avatar_video_path()
        cache_npz = self._resolve_roi_cache_path() if self.config.cached_roi else None
        amplitudes = self._extract_rms_envelope(Path(wav_path), frames_count)

        raw_mp4 = out_mp4.with_suffix(".raw.mp4")
        if avatar_vid is not None:
            cap = cv2.VideoCapture(str(avatar_vid))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 480)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
            bboxes = np.load(str(cache_npz))["bboxes"] if cache_npz is not None else None
            writer = cv2.VideoWriter(
                str(raw_mp4),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.config.target_fps,
                (width, height),
            )
            for idx, amp in enumerate(amplitudes):
                ok, frame = cap.read()
                if not ok:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                    if not ok:
                        break
                if bboxes is not None and len(bboxes) > 0:
                    x1, y1, x2, y2 = [int(v) for v in bboxes[idx % len(bboxes)]]
                    mx = (x1 + x2) // 2
                    my = int(y1 + (y2 - y1) * 0.74)
                    mw = max(14, int((x2 - x1) * 0.14))
                else:
                    mx, my, mw = width // 2, int(height * 0.53), 24
                mh = max(3, int(3 + amp * 18))
                cv2.ellipse(frame, (mx, my), (mw, mh), 0, 0, 360, (70, 65, 165), -1, cv2.LINE_AA)
                if mh > 7:
                    cv2.ellipse(frame, (mx, my - mh // 2 + 2), (mw - 4, 2), 0, 0, 180, (245, 245, 250), -1, cv2.LINE_AA)
                writer.write(frame)
            cap.release()
            writer.release()
        else:
            canvas_w, canvas_h = 480, 480
            writer = cv2.VideoWriter(
                str(raw_mp4),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.config.target_fps,
                (canvas_w, canvas_h),
            )
            for idx, amp in enumerate(amplitudes):
                frame = np.full((canvas_h, canvas_w, 3), (248, 245, 240), dtype=np.uint8)
                cv2.rectangle(frame, (0, 0), (canvas_w, 54), (138, 58, 30), -1)
                cv2.ellipse(frame, (240, 495), (155, 130), 0, 180, 360, (140, 70, 35), -1)
                cv2.ellipse(frame, (240, 194), (104, 118), 0, 0, 360, (45, 40, 38), -1)
                cv2.ellipse(frame, (240, 210), (88, 104), 0, 0, 360, (206, 218, 238), -1)
                is_blink = (idx % 58) in (26, 27)
                if is_blink:
                    cv2.line(frame, (194, 188), (218, 188), (45, 45, 45), 3, cv2.LINE_AA)
                    cv2.line(frame, (262, 188), (286, 188), (45, 45, 45), 3, cv2.LINE_AA)
                else:
                    cv2.circle(frame, (206, 188), 9, (40, 38, 36), -1, cv2.LINE_AA)
                    cv2.circle(frame, (274, 188), 9, (40, 38, 36), -1, cv2.LINE_AA)
                mouth_open = int(3 + amp * 20)
                cv2.ellipse(frame, (240, 254), (24, mouth_open), 0, 0, 360, (70, 65, 165), -1, cv2.LINE_AA)
                writer.write(frame)
            writer.release()

        muxed = self._mux_audio_ffmpeg(raw_mp4, Path(wav_path), out_mp4)
        return ("OPENCV_2D_VISEME_CPU", str(out_mp4 if muxed else raw_mp4), False, muxed)

    @staticmethod
    def _build_elliptical_feather_mask(roi_size: int):
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        mask = np.zeros((roi_size, roi_size), dtype=np.float32)
        center = (roi_size // 2, int(roi_size * 0.65))
        axes = (int(roi_size * 0.36), int(roi_size * 0.24))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
        ksize = max(5, (roi_size // 8) | 1)
        return cv2.GaussianBlur(mask, (ksize, ksize), 0)

    @staticmethod
    def _blend_with_feather(orig_crop, pred_crop, mask_base):
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        alpha = cv2.resize(mask_base, (orig_crop.shape[1], orig_crop.shape[0]))[..., None]
        blended = orig_crop.astype(np.float32) * (1.0 - alpha) + pred_crop.astype(np.float32) * alpha
        return np.clip(blended, 0, 255).astype(np.uint8)

    @staticmethod
    def _mux_audio_ffmpeg(video_path: Path, wav_path: Path, out_path: Path) -> bool:
        ffmpeg_bin = resolve_ffmpeg_binary()
        if not ffmpeg_bin:
            return False
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            "-shortest",
            str(out_path),
        ]
        result = subprocess.run(cmd, capture_output=True, check=False)
        if result.returncode == 0 and out_path.exists():
            video_path.unlink(missing_ok=True)
            return True
        return False

    @staticmethod
    def _extract_rms_envelope(wav_path: Path, target_len: int) -> list[float]:
        import struct

        with wave.open(str(wav_path), "rb") as handle:
            raw = handle.readframes(handle.getnframes())
        if not raw:
            return [0.1] * target_len
        samples = struct.unpack(f"<{len(raw) // 2}h", raw)
        chunk = max(1, len(samples) // target_len)
        values: list[float] = []
        for idx in range(target_len):
            part = samples[idx * chunk : (idx + 1) * chunk]
            if not part:
                values.append(0.1)
                continue
            avg_abs = sum(abs(s) for s in part) / len(part)
            values.append(min(1.0, avg_abs / 8500.0))
        return values

    @staticmethod
    def _wav_duration(wav_path: Path) -> float:
        with wave.open(str(wav_path), "rb") as handle:
            rate = handle.getframerate() or 16000
            return handle.getnframes() / float(rate)
