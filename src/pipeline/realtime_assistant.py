#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Duong ong da phuong thuc dau-cuoi (Comment -> RAG/Lock -> SLM -> Verifier -> Normalizer -> TTS -> LipSync)."""

from __future__ import annotations

import time
from dataclasses import asdict
from datetime import date
from typing import Any, Dict, Optional

from src.audio_visual.lipsync_engine import LipSyncConfig, LocalLipSyncEngine
from src.audio_visual.tts_engine import LocalVietTTSEngine, TTSConfig
from src.domain.schemas import (
    PipelineTurnResult,
    load_domain_config,
    load_hardware_profile,
    load_products,
)
from src.nlp.ollama_slm import OllamaLocalSLM
from src.nlp.rag_and_verifier import SchemaDrivenFactSlotVerifier, VietnameseCommentAnalyzer
from src.preprocessing.text_normalizer import VietEcomTextNormalizer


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


class RealtimeSalesAssistant:
    """Bo dieu phoi chinh dung chung cho 2 mien (fashion & dongnai_ocop)."""

    def __init__(
        self,
        profile_id: str = "standard_6gb",
        tts_config: Optional[TTSConfig] = None,
        lipsync_config: Optional[LipSyncConfig] = None,
        use_ollama: bool = False,
    ):
        self.profile = load_hardware_profile(profile_id)
        self.use_ollama = use_ollama
        self.normalizer = VietEcomTextNormalizer()
        self.slm = OllamaLocalSLM()
        self.tts = LocalVietTTSEngine(tts_config or TTSConfig(engine=self.profile.tts_engine))
        self.lipsync = LocalLipSyncEngine(
            lipsync_config
            or LipSyncConfig(
                mode=self.profile.lipsync_mode,
                roi_size=self.profile.lipsync_roi_size,
                batch_size=self.profile.lipsync_batch_size,
                gpu_mem_limit_mb=self.profile.onnx_gpu_mem_limit_mb,
            )
        )

    def handle_comment(
        self,
        comment_text: str,
        domain_id: str = "fashion",
        reference_date: Optional[date] = None,
        output_stem: str = "turn_demo",
    ) -> PipelineTurnResult:
        """Xu ly tron ven 1 binh luan va tra ve ket qua + so do thoi gian thuc."""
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
        candidate_reply = slm_metrics.text
        slm_backend = slm_metrics.backend
        slm_ms = slm_metrics.total_ms
        slm_ttft_ms = slm_metrics.ttft_ms

        verification = SchemaDrivenFactSlotVerifier.verify_and_repair(
            candidate_reply,
            slots,
            fallback_reply,
            max_words=domain_cfg.max_reply_words + 12,
        )
        norm = self.normalizer.normalize_for_tts(verification.verified_text)
        tts_res = self.tts.synthesize(norm.normalized_text, output_stem=output_stem)
        audio_ready_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
        ls_res = self.lipsync.render(tts_res.wav_path or "", output_stem=output_stem) if tts_res.wav_path else None

        total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
        return PipelineTurnResult(
            domain_id=domain_id,
            comment_text=comment_text,
            intent=event.intent,
            slm_backend=slm_backend,
            reply_text=verification.verified_text,
            normalized_text=norm.normalized_text,
            locked_slots=slots.to_dict(),
            verification_violations=verification.violations,
            safe_refusal_triggered=verification.safe_refusal_triggered,
            was_repaired=verification.was_repaired,
            tts=asdict(tts_res),
            lipsync=asdict(ls_res) if ls_res else {},
            timings_ms={
                "rag_lock_ms": rag_ms,
                "slm_ttft_ms": slm_ttft_ms,
                "slm_ms": slm_ms,
                "verifier_ms": verification.latency_ms,
                "normalizer_ms": norm.latency_ms,
                "tts_ms": tts_res.compute_ms,
                "audio_ready_ms": audio_ready_ms,
                "lipsync_ms": ls_res.compute_ms if ls_res else 0.0,
                "total_ms": total_ms,
            },
            system_resources=sample_system_resources(),
        )
