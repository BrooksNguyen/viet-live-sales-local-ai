#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chay 3 bang Single-Factor Ablation that va xuat .csv/.json vao evaluation/results/."""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, List

from evaluation.metrics import compute_rate_percent, mean_value, summarize_latencies
from src.audio_visual.lipsync_engine import LipSyncConfig, LocalLipSyncEngine
from src.audio_visual.tts_engine import LocalVietTTSEngine, TTSConfig
from src.domain.schemas import (
    PROJECT_ROOT,
    load_domain_config,
    load_hardware_profile,
    load_products,
)
from src.nlp.ollama_slm import OllamaLocalSLM
from src.nlp.rag_and_verifier import SchemaDrivenFactSlotVerifier, VietnameseCommentAnalyzer
from src.pipeline.realtime_assistant import sample_system_resources
from src.preprocessing.text_normalizer import VietEcomTextNormalizer


RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
_FULL_BENCHMARK = PROJECT_ROOT / "data" / "processed" / "test_benchmark.jsonl"
_SAMPLE_BENCHMARK = PROJECT_ROOT / "data" / "processed" / "test_benchmark_sample.jsonl"
DEFAULT_BENCHMARK = _FULL_BENCHMARK if _FULL_BENCHMARK.exists() else _SAMPLE_BENCHMARK
REFERENCE_DATE = date(2026, 12, 22)


def load_benchmark(path: Path) -> List[Dict[str, Any]]:
    """Doc tep JSONL kiem thu."""
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def run_slm_ablation(
    samples: List[Dict[str, Any]],
    use_ollama: bool = False,
    ollama_model: str = "qwen2.5:3b",
) -> List[Dict[str, Any]]:
    """Ablation 1: So sanh Tắt vs Bật SchemaDrivenFactSlotVerifier tren cung tap test."""
    slm = OllamaLocalSLM()
    profile = load_hardware_profile("standard_6gb")
    if ollama_model and ollama_model != profile.ollama_tag:
        from dataclasses import replace

        profile = replace(profile, ollama_tag=ollama_model)

    rows: List[Dict[str, Any]] = []
    for verifier_enabled in (False, True):
        hallucinations = 0
        correct_refusals = 0
        refusal_total = 0
        latencies: List[float] = []

        for item in samples:
            domain_cfg = load_domain_config(str(item["domain"]))
            products = load_products(domain_cfg)
            event = VietnameseCommentAnalyzer.analyze(str(item["comment"]), domain_cfg)
            product = VietnameseCommentAnalyzer.select_product(
                str(item["comment"]), products, domain_cfg.default_product_id
            )
            slots = SchemaDrivenFactSlotVerifier.lock_facts(event, product, reference_date=REFERENCE_DATE)
            grounded_fallback = SchemaDrivenFactSlotVerifier.build_grounded_reply(event, product, slots)

            t0 = time.perf_counter()
            if use_ollama:
                candidate, _ = slm.generate(event, slots, profile, grounded_fallback, use_ollama=True)
            else:
                # Dung simulated_bad_reply de kiem chung kha nang chan sai lech cua Verifier
                candidate = str(item.get("simulated_bad_reply", grounded_fallback))

            if verifier_enabled:
                ver_res = SchemaDrivenFactSlotVerifier.verify_and_repair(candidate, slots, grounded_fallback)
                final_text = ver_res.verified_text
            else:
                final_text = candidate
            latencies.append((time.perf_counter() - t0) * 1000.0)

            audit = SchemaDrivenFactSlotVerifier.verify_and_repair(final_text, slots, grounded_fallback)
            if audit.violations:
                hallucinations += 1
            if item.get("expect_refusal"):
                refusal_total += 1
                if not audit.violations:
                    correct_refusals += 1

        lat_summary = summarize_latencies(latencies)
        rows.append(
            {
                "config_id": f"SLM_{'OLLAMA' if use_ollama else 'BAD_REPLY_STRESS'}_VERIFIER_{'ON' if verifier_enabled else 'OFF'}",
                "model_tag": profile.ollama_tag if use_ollama else "stress_test_fixture",
                "verifier_enabled": verifier_enabled,
                "samples": len(samples),
                "violation_rate_pct": compute_rate_percent(hallucinations, len(samples)),
                "safe_refusal_pass_pct": compute_rate_percent(correct_refusals, refusal_total),
                "median_ms": lat_summary["median_ms"],
                "p95_ms": lat_summary["p95_ms"],
            }
        )
    return rows


def run_tts_ablation(samples: List[Dict[str, Any]], export_wavs: bool = False) -> List[Dict[str, Any]]:
    """Ablation 2: So sanh Tắt vs Bật VietEcomTextNormalizer va do RTF thuc te."""
    normalizer = VietEcomTextNormalizer()
    wav_dir = RESULTS_DIR / "tts_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: List[Dict[str, str]] = []
    rows: List[Dict[str, Any]] = []

    for norm_enabled in (False, True):
        engine = LocalVietTTSEngine(TTSConfig(engine="piper", output_dir=wav_dir))
        rtfs: List[float] = []
        latencies: List[float] = []
        backends: set[str] = set()

        for item in samples:
            domain_cfg = load_domain_config(str(item["domain"]))
            products = load_products(domain_cfg)
            event = VietnameseCommentAnalyzer.analyze(str(item["comment"]), domain_cfg)
            product = VietnameseCommentAnalyzer.select_product(
                str(item["comment"]), products, domain_cfg.default_product_id
            )
            slots = SchemaDrivenFactSlotVerifier.lock_facts(event, product, reference_date=REFERENCE_DATE)
            base_text = SchemaDrivenFactSlotVerifier.build_grounded_reply(event, product, slots)
            spoken = normalizer.normalize_for_tts(base_text).normalized_text if norm_enabled else base_text

            stem = f"{item['sample_id']}_norm_{int(norm_enabled)}"
            res = engine.synthesize(spoken, output_stem=stem)
            rtfs.append(res.rtf)
            latencies.append(res.compute_ms)
            backends.add(res.backend)
            if export_wavs and res.wav_path:
                manifest_rows.append({"wav_path": res.wav_path, "reference_text": spoken})

        lat_summary = summarize_latencies(latencies)
        rows.append(
            {
                "config_id": f"TTS_PIPER_NORM_{'ON' if norm_enabled else 'OFF'}",
                "backend": ",".join(sorted(backends)),
                "normalizer_enabled": norm_enabled,
                "samples": len(samples),
                "mean_rtf": mean_value(rtfs),
                "median_ms": lat_summary["median_ms"],
                "p95_ms": lat_summary["p95_ms"],
            }
        )

    if export_wavs and manifest_rows:
        _write_csv(RESULTS_DIR / "tts_manifest.csv", manifest_rows)
    return rows


def run_lipsync_ablation(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Ablation 3: Do luong toc do Lip-Sync fallback tren file .wav dau tien."""
    wav_dir = RESULTS_DIR / "tts_wavs"
    tts = LocalVietTTSEngine(TTSConfig(engine="piper", output_dir=wav_dir))
    tts_res = tts.synthesize("Xin chào anh chị đến với buổi phát sóng mẫu.", output_stem="ls_probe")
    if not tts_res.wav_path:
        return []

    rows: List[Dict[str, Any]] = []
    for mode, roi_size in (("opencv_viseme_fallback", 256), ("wav2lip_onnx", 96)):
        engine = LocalLipSyncEngine(LipSyncConfig(mode=mode, roi_size=roi_size, output_dir=RESULTS_DIR / "ls_tmp"))
        res = engine.render(tts_res.wav_path, output_stem=f"probe_{mode}_{roi_size}")
        rows.append(
            {
                "config_id": f"LS_{mode.upper()}_{roi_size}",
                "backend": res.backend,
                "roi_size": res.roi_size,
                "frames": res.frames_rendered,
                "actual_fps": res.fps,
                "compute_ms": res.compute_ms,
                "audio_muxed": res.audio_muxed,
            }
        )
    return rows


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chay 3 bang Single-Factor Ablation cho Chuong 4")
    parser.add_argument("--mode", choices=("slm", "tts", "lipsync", "all"), default="all")
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--use-ollama", action="store_true")
    parser.add_argument("--ollama-model", type=str, default="qwen2.5:3b")
    parser.add_argument("--export-wavs", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    samples = load_benchmark(args.benchmark)
    summary: Dict[str, Any] = {
        "benchmark_file": str(args.benchmark),
        "samples_count": len(samples),
        "reference_date": REFERENCE_DATE.isoformat(),
        "system_resources": sample_system_resources(),
    }

    if args.mode in ("slm", "all"):
        slm_rows = run_slm_ablation(samples, use_ollama=args.use_ollama, ollama_model=args.ollama_model)
        summary["slm_ablation"] = slm_rows
        _write_csv(RESULTS_DIR / "ablation_slm.csv", slm_rows)
    if args.mode in ("tts", "all"):
        tts_rows = run_tts_ablation(samples, export_wavs=args.export_wavs)
        summary["tts_ablation"] = tts_rows
        _write_csv(RESULTS_DIR / "ablation_tts.csv", tts_rows)
    if args.mode in ("lipsync", "all"):
        ls_rows = run_lipsync_ablation(samples)
        summary["lipsync_ablation"] = ls_rows
        _write_csv(RESULTS_DIR / "ablation_lipsync.csv", ls_rows)

    out_json = RESULTS_DIR / "ablation_summary.json"
    with out_json.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
