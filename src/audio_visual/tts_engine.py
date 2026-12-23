#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LocalVietTTSEngine — Chay Piper-VN (CPU), MMS-TTS, VieNeu-TTS va fallback WAV chuan."""

from __future__ import annotations

import math
import struct
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.domain.schemas import TTSResult


@dataclass(frozen=True)
class TTSConfig:
    """Cau hinh duong dan model TTS cuc bo."""

    engine: str = "piper"
    piper_model_path: Optional[Path] = None
    output_dir: Path = Path("tmp_outputs")
    allow_synthetic_fallback: bool = True


class LocalVietTTSEngine:
    """Bo tong hop tieng noi tieng Viet uu tien CPU (0 MB VRAM)."""

    def __init__(self, config: Optional[TTSConfig] = None):
        self.config = config or TTSConfig()
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self._piper_voice = None

    def synthesize(self, text: str, output_stem: str = "reply") -> TTSResult:
        """Tong hop van ban thanh tep .wav va do RTF thuc te."""
        t0 = time.perf_counter()
        wav_path = self.config.output_dir / f"{output_stem}.wav"
        engine = self.config.engine.lower()

        if engine == "piper":
            backend = self._try_piper(text, wav_path)
        elif engine == "mms":
            backend = self._try_mms(text, wav_path)
        elif engine == "vieneu":
            backend = self._try_vieneu(text, wav_path)
        else:
            backend = None

        if backend is None:
            if not self.config.allow_synthetic_fallback:
                raise RuntimeError(f"Khong nap duoc TTS engine '{engine}' va da tat fallback.")
            self._write_synthetic_wav(text, wav_path)
            backend = "SYNTHETIC_TEST_WAV"

        duration_sec = self._measure_wav_duration(wav_path)
        sample_rate_hz = self._read_wav_samplerate(wav_path)
        compute_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        rtf = round((compute_ms / 1000.0) / max(duration_sec, 0.1), 4)

        return TTSResult(
            engine=engine,
            backend=backend,
            wav_path=str(wav_path),
            sample_rate_hz=sample_rate_hz,
            audio_duration_sec=round(duration_sec, 3),
            compute_ms=compute_ms,
            rtf=rtf,
            normalized_text=text,
        )

    def _try_piper(self, text: str, wav_path: Path) -> Optional[str]:
        if not self.config.piper_model_path or not self.config.piper_model_path.exists():
            return None
        try:
            from piper import PiperVoice  # type: ignore
        except ImportError:
            return None
        if self._piper_voice is None:
            # Ep dung CPUExecutionProvider de nhuong VRAM cho Ollama va Wav2Lip
            self._piper_voice = PiperVoice.load(str(self.config.piper_model_path), use_cuda=False)
        with wave.open(str(wav_path), "wb") as handle:
            self._piper_voice.synthesize_wav(text, handle)
        return "PIPER_ONNX_CPU"

    def _try_mms(self, text: str, wav_path: Path) -> Optional[str]:
        try:
            import numpy as np  # type: ignore
            import torch  # type: ignore
            from transformers import AutoTokenizer, VitsModel  # type: ignore
        except ImportError:
            return None
        model_id = "facebook/mms-tts-vie"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = VitsModel.from_pretrained(model_id)
        inputs = tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            waveform = model(**inputs).waveform[0].cpu().numpy()
        pcm = (np.clip(waveform, -1.0, 1.0) * 32767).astype("<i2")
        with wave.open(str(wav_path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(int(model.config.sampling_rate))
            handle.writeframes(pcm.tobytes())
        return "MMS_TTS_VIE_CPU"

    def _try_vieneu(self, text: str, wav_path: Path) -> Optional[str]:
        try:
            from vieneu import Vieneu  # type: ignore
        except ImportError:
            return None
        tts = Vieneu()
        audio = tts.infer(text=text)
        tts.save(audio, str(wav_path))
        return "VIENEU_TTS_LOCAL"

    @staticmethod
    def _write_synthetic_wav(text: str, wav_path: Path, sample_rate: int = 16000) -> None:
        """Tao tep .wav PCM 16-bit hop le de kiem thu end-to-end khi chua tai model TTS."""
        words = max(3, len((text or "").split()))
        duration_sec = min(6.0, max(1.0, words / 3.4))
        total_frames = int(sample_rate * duration_sec)
        with wave.open(str(wav_path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sample_rate)
            frames = bytearray()
            for idx in range(total_frames):
                envelope = 0.25 + 0.25 * math.sin(2.0 * math.pi * 3.5 * idx / sample_rate)
                sample = int(8000 * envelope * math.sin(2.0 * math.pi * 220.0 * idx / sample_rate))
                frames.extend(struct.pack("<h", sample))
            handle.writeframes(bytes(frames))

    @staticmethod
    def _measure_wav_duration(wav_path: Path) -> float:
        with wave.open(str(wav_path), "rb") as handle:
            rate = handle.getframerate() or 16000
            return handle.getnframes() / float(rate)

    @staticmethod
    def _read_wav_samplerate(wav_path: Path) -> int:
        with wave.open(str(wav_path), "rb") as handle:
            return int(handle.getframerate())
