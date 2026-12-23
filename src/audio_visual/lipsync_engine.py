#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LocalLipSyncEngine — Wav2Lip-96 ONNX + Feather Mask + FFmpeg (+ OpenCV Viseme fallback)."""

from __future__ import annotations

import shutil
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.domain.schemas import LipSyncResult


@dataclass(frozen=True)
class LipSyncConfig:
    """Cau hinh dong bo khau hinh 2D."""

    mode: str = "wav2lip_onnx"
    roi_size: int = 96
    batch_size: int = 8
    target_fps: float = 25.0
    gpu_mem_limit_mb: int = 1536
    onnx_model_path: Optional[Path] = None
    avatar_video_path: Optional[Path] = None
    roi_cache_path: Optional[Path] = None
    output_dir: Path = Path("tmp_outputs")


class LocalLipSyncEngine:
    """Ho tro Wav2Lip ONNX (GPU) kem feather mask va fallback OpenCV 2D Viseme (CPU)."""

    def __init__(self, config: Optional[LipSyncConfig] = None):
        self.config = config or LipSyncConfig()
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self._ort_session = None

    def render(self, wav_path: str, output_stem: str = "reply") -> LipSyncResult:
        """Render video khau hinh khop audio va mux am thanh neu co FFmpeg."""
        t0 = time.perf_counter()
        audio_duration = self._wav_duration(Path(wav_path))
        frames_count = max(1, int(round(audio_duration * self.config.target_fps)))
        out_mp4 = self.config.output_dir / f"{output_stem}.mp4"

        if self.config.mode == "wav2lip_onnx" and self._can_run_wav2lip():
            backend, output_path, feather_used, muxed = self._render_wav2lip_onnx(wav_path, out_mp4)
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
        return bool(
            self.config.onnx_model_path
            and self.config.onnx_model_path.exists()
            and self.config.avatar_video_path
            and self.config.avatar_video_path.exists()
            and self.config.roi_cache_path
            and self.config.roi_cache_path.exists()
        )

    def _load_onnx_session(self):
        import onnxruntime as ort  # type: ignore

        if self._ort_session is not None:
            return self._ort_session

        available = ort.get_available_providers()
        providers = []
        if "CUDAExecutionProvider" in available and self.config.gpu_mem_limit_mb > 0:
            cuda_opts = {
                "gpu_mem_limit": self.config.gpu_mem_limit_mb * 1024 * 1024,
                "arena_extend_strategy": "kSameAsRequested",
            }
            providers.append(("CUDAExecutionProvider", cuda_opts))
        providers.append("CPUExecutionProvider")
        self._ort_session = ort.InferenceSession(str(self.config.onnx_model_path), providers=providers)
        print(f"[LipSync] ONNX active providers: {self._ort_session.get_providers()}")
        return self._ort_session

    def _render_wav2lip_onnx(self, wav_path: str, out_mp4: Path):
        """Khung tich hop Wav2Lip ONNX + Feather Mask (can file .onnx, .mp4, .npz thuc te)."""
        try:
            import cv2  # type: ignore
            import numpy as np  # type: ignore
        except ImportError:
            return ("OPENCV_MISSING_SKIP", None, False, False)

        session = self._load_onnx_session()
        cache = np.load(str(self.config.roi_cache_path))
        bboxes = cache["bboxes"]
        cap = cv2.VideoCapture(str(self.config.avatar_video_path))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        raw_mp4 = out_mp4.with_suffix(".raw.mp4")
        writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), self.config.target_fps, (width, height))

        audio_dur = self._wav_duration(Path(wav_path))
        total_frames = max(1, int(round(audio_dur * self.config.target_fps)))
        roi_sz = self.config.roi_size
        mask = self._build_elliptical_feather_mask(roi_sz)
        input_names = [inp.name for inp in session.get_inputs()]

        for idx in range(total_frames):
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
                if not ok:
                    break
            x1, y1, x2, y2 = bboxes[idx % len(bboxes)]
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                writer.write(frame)
                continue
            resized = cv2.resize(crop, (roi_sz, roi_sz)).astype(np.float32) / 255.0
            face_input = np.transpose(np.concatenate([resized, resized], axis=2), (2, 0, 1))[None, ...]
            mel_input = np.zeros((1, 1, 80, 16), dtype=np.float32)
            pred = session.run(None, {input_names[0]: face_input, input_names[1]: mel_input})[0][0]
            pred_img = (np.clip(np.transpose(pred, (1, 2, 0)), 0.0, 1.0) * 255).astype(np.uint8)
            blended_roi = self._blend_with_feather(crop, cv2.resize(pred_img, (crop.shape[1], crop.shape[0])), mask)
            frame[y1:y2, x1:x2] = blended_roi
            writer.write(frame)

        cap.release()
        writer.release()
        muxed = self._mux_audio_ffmpeg(raw_mp4, Path(wav_path), out_mp4)
        return (f"WAV2LIP_{roi_sz}_ONNX", str(out_mp4 if muxed else raw_mp4), True, muxed)

    def _render_viseme_fallback(self, wav_path: str, out_mp4: Path, frames_count: int):
        """Fallback 0 VRAM tren CPU (dung bien do RMS cua .wav dieu khien do mo khau hinh)."""
        try:
            import cv2  # type: ignore
            import numpy as np  # type: ignore
        except ImportError:
            return ("OPENCV_VISEME_METADATA_ONLY", None, False, False)

        canvas_w, canvas_h = 360, 360
        raw_mp4 = out_mp4.with_suffix(".raw.mp4")
        writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), self.config.target_fps, (canvas_w, canvas_h))
        amplitudes = self._extract_rms_envelope(Path(wav_path), frames_count)

        for amp in amplitudes:
            frame = np.full((canvas_h, canvas_w, 3), 240, dtype=np.uint8)
            cv2.circle(frame, (180, 165), 95, (215, 200, 185), -1)
            cv2.circle(frame, (148, 145), 9, (40, 40, 40), -1)
            cv2.circle(frame, (212, 145), 9, (40, 40, 40), -1)
            mouth_open = int(4 + amp * 26)
            cv2.ellipse(frame, (180, 205), (28, mouth_open), 0, 0, 360, (60, 60, 150), -1)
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
        ffmpeg_bin = shutil.which("ffmpeg")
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
            "-c:a",
            "aac",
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
            values.append(min(1.0, avg_abs / 12000.0))
        return values

    @staticmethod
    def _wav_duration(wav_path: Path) -> float:
        with wave.open(str(wav_path), "rb") as handle:
            rate = handle.getframerate() or 16000
            return handle.getnframes() / float(rate)
