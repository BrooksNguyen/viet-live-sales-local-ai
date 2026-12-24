#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Duong ong da phuong thuc dau-cuoi (Comment -> RAG/Lock -> SLM -> Verifier -> Normalizer -> TTS -> LipSync)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Dict, Optional

from src.audio_visual.lipsync_engine import LipSyncConfig, LocalLipSyncEngine
from src.audio_visual.preprocess_face_roi import ensure_sample_avatar_assets
from src.audio_visual.tts_engine import LocalVietTTSEngine, TTSConfig
from src.domain.schemas import (
    PROJECT_ROOT,
    CommentEvent,
    DomainConfig,
    LockedFactSlots,
    PipelineTurnResult,
    VerificationResult,
    load_domain_config,
    load_hardware_profile,
    load_products,
)
from src.nlp.ollama_slm import OllamaLocalSLM, SLMGenerationMetrics
from src.nlp.rag_and_verifier import SchemaDrivenFactSlotVerifier, VietnameseCommentAnalyzer
from src.preprocessing.text_normalizer import NormalizationResult, VietEcomTextNormalizer


def sample_system_resources() -> Dict[str, Any]:
    """Do tai nguyen RAM & VRAM thuc te neu da cai psutil / nvidia-ml-py."""
    stats: Dict[str, Any] = {"ram_used_mb": None, "vram_used_mb": None, "vram_total_mb": None}
    try:
        import psutil  # type: ignore

        stats["ram_used_mb"] = round(psutil.virtual_memory().used / (1024 * 1024), 1)
    except ImportError:
        pass
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        stats["vram_used_mb"] = round(info.used / (1024 * 1024), 1)
        stats["vram_total_mb"] = round(info.total / (1024 * 1024), 1)
    except Exception:
        pass
    return stats


@dataclass
class TextStageBundle:
    """Ket qua Chang 1 (RAG + SLM + Verifier + Normalizer) de phan hoi tuc thi tren UI."""

    t_total_start: float
    domain_id: str
    domain_cfg: DomainConfig
    comment_text: str
    event: CommentEvent
    slots: LockedFactSlots
    slm_metrics: SLMGenerationMetrics
    verification: VerificationResult
    norm: NormalizationResult
    rag_ms: float


class RealtimeSalesAssistant:
    """Bo dieu phoi chinh dung chung cho 2 mien (fashion & dongnai_ocop)."""

    def __init__(
        self,
        profile_id: str = "standard_6gb",
        tts_config: Optional[TTSConfig] = None,
        lipsync_config: Optional[LipSyncConfig] = None,
        use_ollama: bool = False,
        output_dir: Optional[Path] = None,
    ):
        self.output_dir = output_dir or (PROJECT_ROOT / "tmp_outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.avatar_video_path = PROJECT_ROOT / "data" / "avatar_assets" / "sample_avatar.mp4"
        self.roi_cache_path = PROJECT_ROOT / "data" / "avatar_assets" / "mouth_roi_256.npz"

        self.use_ollama = use_ollama
        self.normalizer = VietEcomTextNormalizer()
        self.slm = OllamaLocalSLM()
        self._custom_tts_config = tts_config
        self._custom_lipsync_config = lipsync_config
        self._turn_counter = 0
        self.apply_hardware_profile(profile_id)

    def apply_hardware_profile(self, profile_id: str) -> None:
        """Chuyen doi ho so phan cung (lite_4gb / standard_6gb / cpu_fallback / cloud_gpu_hourly)."""
        self.profile = load_hardware_profile(profile_id)
        self.tts = LocalVietTTSEngine(
            self._custom_tts_config
            or TTSConfig(engine=self.profile.tts_engine, output_dir=self.output_dir)
        )
        self.lipsync = LocalLipSyncEngine(
            self._custom_lipsync_config
            or LipSyncConfig(
                mode=self.profile.lipsync_mode,
                roi_size=self.profile.lipsync_roi_size,
                batch_size=self.profile.lipsync_batch_size,
                gpu_mem_limit_mb=self.profile.onnx_gpu_mem_limit_mb,
                avatar_video_path=self.avatar_video_path,
                roi_cache_path=self.roi_cache_path,
                output_dir=self.output_dir,
            )
        )

    def ensure_avatar_ready(self) -> Path:
        """Dam bao video Idle Loop va cache .npz da san sang tren may cuc bo."""
        ensure_sample_avatar_assets(self.avatar_video_path, self.roi_cache_path, roi_size=256)
        return self.avatar_video_path

    def warmup_all(self) -> Dict[str, bool]:
        """Nap san Ollama, Piper-VN ONNX va Wav2Lip ONNX truoc phien Demo."""
        self.ensure_avatar_ready()
        slm_warm = False
        if self.use_ollama and self.slm.is_available():
            slm_warm = self.slm.warmup(self.profile.ollama_tag, self.profile)
        tts_warm = self.tts.warmup()
        ls_warm = self.lipsync.warmup()
        return {"slm_warm": slm_warm, "tts_warm": tts_warm, "lipsync_warm": ls_warm}

    def next_turn_stem(self, ring_size: int = 20) -> str:
        """Tao ten tep xoay vong (turn_01..turn_20) tranh day o dia va tranh cache cu cua trinh duyet."""
        self._turn_counter = (self._turn_counter % max(2, ring_size)) + 1
        return f"turn_{self._turn_counter:02d}"

    def run_text_stage(
        self,
        comment_text: str,
        domain_id: str = "fashion",
        reference_date: Optional[date] = None,
    ) -> TextStageBundle:
        """Chang 1: Phan tich binh luan -> Khoa FactSlots -> Goi SLM -> Hau kiem Verifier -> Normalizer."""
        t_total = time.perf_counter()
        domain_cfg = load_domain_config(domain_id)
        products = load_products(domain_cfg)

        t0 = time.perf_counter()
        event = VietnameseCommentAnalyzer.analyze(comment_text, domain_cfg)
        product = VietnameseCommentAnalyzer.select_product(comment_text, products, domain_cfg.default_product_id)
        slots = SchemaDrivenFactSlotVerifier.lock_facts(event, product, reference_date=reference_date)
        fallback_reply = SchemaDrivenFactSlotVerifier.build_grounded_reply(event, product, slots)
        rag_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        slm_metrics = self.slm.generate_with_metrics(
            event=event,
            slots=slots,
            profile=self.profile,
            fallback_text=fallback_reply,
            use_ollama=self.use_ollama,
        )
        verification = SchemaDrivenFactSlotVerifier.verify_and_repair(
            slm_metrics.text,
            slots,
            fallback_reply,
            max_words=domain_cfg.max_reply_words + 12,
        )
        norm = self.normalizer.normalize_for_tts(verification.verified_text)

        return TextStageBundle(
            t_total_start=t_total,
            domain_id=domain_id,
            domain_cfg=domain_cfg,
            comment_text=comment_text,
            event=event,
            slots=slots,
            slm_metrics=slm_metrics,
            verification=verification,
            norm=norm,
            rag_ms=rag_ms,
        )

    def run_av_stage(
        self,
        bundle: TextStageBundle,
        output_stem: str = "turn_demo",
    ) -> PipelineTurnResult:
        """Chang 2 & 3: Tong hop am thanh TTS -> Render khau hinh Lip-Sync + Mux H.264/AAC."""
        tts_res = self.tts.synthesize(bundle.norm.normalized_text, output_stem=output_stem)
        audio_ready_ms = round((time.perf_counter() - bundle.t_total_start) * 1000.0, 3)
        ls_res = self.lipsync.render(tts_res.wav_path or "", output_stem=output_stem) if tts_res.wav_path else None
        total_ms = round((time.perf_counter() - bundle.t_total_start) * 1000.0, 3)

        return PipelineTurnResult(
            domain_id=bundle.domain_id,
            comment_text=bundle.comment_text,
            intent=bundle.event.intent,
            slm_backend=bundle.slm_metrics.backend,
            reply_text=bundle.verification.verified_text,
            normalized_text=bundle.norm.normalized_text,
            locked_slots=bundle.slots.to_dict(),
            verification_violations=bundle.verification.violations,
            safe_refusal_triggered=bundle.verification.safe_refusal_triggered,
            was_repaired=bundle.verification.was_repaired,
            tts=asdict(tts_res),
            lipsync=asdict(ls_res) if ls_res else {},
            timings_ms={
                "rag_lock_ms": bundle.rag_ms,
                "slm_ttft_ms": bundle.slm_metrics.ttft_ms,
                "slm_ms": bundle.slm_metrics.total_ms,
                "verifier_ms": bundle.verification.latency_ms,
                "normalizer_ms": bundle.norm.latency_ms,
                "tts_ms": tts_res.compute_ms,
                "audio_ready_ms": audio_ready_ms,
                "lipsync_ms": ls_res.compute_ms if ls_res else 0.0,
                "total_ms": total_ms,
            },
            system_resources=sample_system_resources(),
        )

    def handle_comment(
        self,
        comment_text: str,
        domain_id: str = "fashion",
        reference_date: Optional[date] = None,
        output_stem: str = "turn_demo",
    ) -> PipelineTurnResult:
        """Xu ly tron ven 1 binh luan va tra ve ket qua + so do thoi gian thuc."""
        bundle = self.run_text_stage(
            comment_text=comment_text,
            domain_id=domain_id,
            reference_date=reference_date,
        )
        return self.run_av_stage(bundle, output_stem=output_stem)
