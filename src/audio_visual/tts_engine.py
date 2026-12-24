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

from src.domain.schemas import PROJECT_ROOT, TTSResult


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
        self._mms_bundle = None
        self._vieneu_tts = None

    def _resolve_piper_model_path(self) -> Optional[Path]:
        if self.config.piper_model_path and self.config.piper_model_path.exists():
            return self.config.piper_model_path
        default_dir = PROJECT_ROOT / "weights" / "tts_onnx"
        if default_dir.exists():
            candidates = sorted(default_dir.glob("*.onnx"))
            if candidates:
                return candidates[0]
        return None

    def warmup(self) -> bool:
        """Nap san trong so TTS len RAM truoc khi do do tre hoac chay Demo."""
        if self.config.engine.lower() != "piper":
            return False
        model_path = self._resolve_piper_model_path()
        if not model_path:
            return False
        try:
            from piper_tts import PiperVoice  # type: ignore
        except ImportError:
            try:
                from piper import PiperVoice  # type: ignore
            except ImportError:
                return False
        if self._piper_voice is None:
            self._piper_voice = PiperVoice.load(str(model_path), use_cuda=False)
        return True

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
        model_path = self._resolve_piper_model_path()
        if not model_path:
            return None
        try:
            from piper_tts import PiperVoice  # type: ignore
        except ImportError:
            try:
                from piper import PiperVoice  # type: ignore
            except ImportError:
                return None
        if self._piper_voice is None:
            # Ep dung CPUExecutionProvider de nhuong VRAM cho Ollama va Wav2Lip
            self._piper_voice = PiperVoice.load(str(model_path), use_cuda=False)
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
        if self._mms_bundle is None:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = VitsModel.from_pretrained(model_id)
            model.eval()
            self._mms_bundle = (tokenizer, model)
        tokenizer, model = self._mms_bundle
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
        if self._vieneu_tts is None:
            self._vieneu_tts = Vieneu()
        audio = self._vieneu_tts.infer(text=text)
        self._vieneu_tts.save(audio, str(wav_path))
        return "VIENEU_TTS_LOCAL"

    @staticmethod
    def _write_synthetic_wav(text: str, wav_path: Path, sample_rate: int = 16000) -> None:
        """Tao tep .wav PCM 16-bit co nhip am tiet giong noi de kiem thu Mel-spectrogram & Lip-Sync."""
        words = [w for w in (text or "").split() if w.strip()]
        word_count = max(3, len(words))
        duration_sec = min(6.0, max(1.0, word_count / 3.6))
        total_frames = int(sample_rate * duration_sec)
        syllable_rate_hz = 4.0

        with wave.open(str(wav_path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sample_rate)
            frames = bytearray()
            for idx in range(total_frames):
                t = idx / float(sample_rate)
                syllable_env = max(0.05, math.sin(math.pi * ((t * syllable_rate_hz) % 1.0))) ** 1.4
                f0 = 195.0 + 25.0 * math.sin(2.0 * math.pi * 1.3 * t)
                harmonic = (
                    0.60 * math.sin(2.0 * math.pi * f0 * t)
                    + 0.28 * math.sin(2.0 * math.pi * (2.0 * f0) * t)
                    + 0.12 * math.sin(2.0 * math.pi * (3.0 * f0) * t)
                )
                sample = int(max(-32000, min(32000, 11000.0 * syllable_env * harmonic)))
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
