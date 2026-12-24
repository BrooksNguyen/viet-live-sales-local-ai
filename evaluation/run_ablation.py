#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chay 3 bang Single-Factor Ablation that va xuat .csv/.json vao evaluation/results/."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Sequence

from evaluation.metrics import (
    compute_percentile,
    compute_rate_percent,
    has_unnormalized_tts_symbols,
    mean_value,
    summarize_latencies,
)
from src.audio_visual.lipsync_engine import LipSyncConfig, LocalLipSyncEngine
from src.audio_visual.preprocess_face_roi import ensure_sample_avatar_assets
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
    ollama_models: Sequence[str] | None = None,
) -> List[Dict[str, Any]]:
    """Ablation 1: So sanh Tắt vs Bật SchemaDrivenFactSlotVerifier tren cung tap test."""
    slm = OllamaLocalSLM()
    base_profile = load_hardware_profile("standard_6gb")
    model_tags = list(ollama_models) if ollama_models else [ollama_model]

    rows: List[Dict[str, Any]] = []
    for tag in model_tags:
        profile = replace(base_profile, ollama_tag=tag) if tag != base_profile.ollama_tag else base_profile
        if use_ollama and slm.is_available():
            slm.warmup(profile.ollama_tag, profile)

        # Sinh 1 lan duy nhat tren tap test cho moi model_tag de loai bo nhieu ngau nhien giua Verifier OFF va ON
        prepared_turns = []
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
                gen_metrics = slm.generate_with_metrics(
                    event, slots, profile, grounded_fallback, use_ollama=True
                )
                candidate = gen_metrics.text
                ttft_ms = gen_metrics.ttft_ms
                gen_ms = gen_metrics.total_ms
            else:
                candidate = str(item.get("simulated_bad_reply", grounded_fallback))
                ttft_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                gen_ms = ttft_ms
            prepared_turns.append((item, domain_cfg, slots, grounded_fallback, candidate, ttft_ms, gen_ms))

        for verifier_enabled in (False, True):
            hallucinations = 0
            correct_refusals = 0
            refusal_total = 0
            latencies: List[float] = []
            ttft_list: List[float] = []

            for item, domain_cfg, slots, grounded_fallback, candidate, ttft_ms, gen_ms in prepared_turns:
                t_ver = time.perf_counter()
                if verifier_enabled:
                    ver_res = SchemaDrivenFactSlotVerifier.verify_and_repair(
                        candidate,
                        slots,
                        grounded_fallback,
                        max_words=domain_cfg.max_reply_words + 12,
                    )
                    final_text = ver_res.verified_text
                else:
                    final_text = candidate
                ver_ms = (time.perf_counter() - t_ver) * 1000.0
                latencies.append(gen_ms + ver_ms)
                ttft_list.append(ttft_ms)

                audit = SchemaDrivenFactSlotVerifier.verify_and_repair(
                    final_text,
                    slots,
                    grounded_fallback,
                    max_words=domain_cfg.max_reply_words + 12,
                )
                if audit.violations:
                    hallucinations += 1
                if item.get("expect_refusal"):
                    refusal_total += 1
                    if not audit.violations:
                        correct_refusals += 1

            lat_summary = summarize_latencies(latencies)
            ttft_summary = summarize_latencies(ttft_list)
            violation_pct = compute_rate_percent(hallucinations, len(samples))
            tag_slug = tag.replace(":", "_").replace("/", "_").upper()
            prefix = f"SLM_{tag_slug}" if use_ollama else "SLM_BAD_REPLY_STRESS"
            rows.append(
                {
                    "config_id": f"{prefix}_VERIFIER_{'ON' if verifier_enabled else 'OFF'}",
                    "model_tag": profile.ollama_tag if use_ollama else "stress_test_fixture",
                    "verifier_enabled": verifier_enabled,
                    "samples": len(samples),
                    "slot_accuracy_pct": round(100.0 - violation_pct, 2),
                    "violation_rate_pct": violation_pct,
                    "safe_refusal_pass_pct": compute_rate_percent(correct_refusals, refusal_total),
                    "ttft_median_ms": ttft_summary["median_ms"],
                    "median_ms": lat_summary["median_ms"],
                    "p95_ms": lat_summary["p95_ms"],
                }
            )
    return rows


def run_tts_ablation(
    samples: List[Dict[str, Any]],
    export_wavs: bool = False,
    engines: Sequence[str] = ("piper",),
) -> List[Dict[str, Any]]:
    """Ablation 2: So sanh Tắt vs Bật VietEcomTextNormalizer va do RTF thuc te."""
    normalizer = VietEcomTextNormalizer()
    wav_dir = RESULTS_DIR / "tts_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: List[Dict[str, str]] = []
    rows: List[Dict[str, Any]] = []

    for eng_name in engines:
        norm_modes = (False, True) if eng_name == "piper" else (True,)
        for norm_enabled in norm_modes:
            engine = LocalVietTTSEngine(TTSConfig(engine=eng_name, output_dir=wav_dir))
            engine.warmup()
            rtfs: List[float] = []
            latencies: List[float] = []
            backends: set[str] = set()
            symbol_leaks = 0

            for item in samples:
                domain_cfg = load_domain_config(str(item["domain"]))
                products = load_products(domain_cfg)
                event = VietnameseCommentAnalyzer.analyze(str(item["comment"]), domain_cfg)
                product = VietnameseCommentAnalyzer.select_product(
                    str(item["comment"]), products, domain_cfg.default_product_id
                )
                slots = SchemaDrivenFactSlotVerifier.lock_facts(event, product, reference_date=REFERENCE_DATE)
                base_text = SchemaDrivenFactSlotVerifier.build_grounded_reply(event, product, slots)
                norm_text = normalizer.normalize_for_tts(base_text).normalized_text
                spoken = norm_text if norm_enabled else base_text
                if has_unnormalized_tts_symbols(spoken):
                    symbol_leaks += 1

                stem = f"{eng_name}_{item['sample_id']}_norm_{int(norm_enabled)}"
                res = engine.synthesize(spoken, output_stem=stem)
                rtfs.append(res.rtf)
                latencies.append(res.compute_ms)
                backends.add(res.backend)
                if export_wavs and res.wav_path:
                    rel_wav = str(Path(res.wav_path).relative_to(PROJECT_ROOT))
                    manifest_rows.append(
                        {
                            "config_id": f"TTS_{eng_name.upper()}_NORM_{'ON' if norm_enabled else 'OFF'}",
                            "wav_path": rel_wav,
                            "raw_text": base_text,
                            "reference_text": norm_text,
                        }
                    )

            lat_summary = summarize_latencies(latencies)
            rows.append(
                {
                    "config_id": f"TTS_{eng_name.upper()}_NORM_{'ON' if norm_enabled else 'OFF'}",
                    "backend": ",".join(sorted(backends)),
                    "normalizer_enabled": norm_enabled,
                    "samples": len(samples),
                    "unnormalized_symbol_leak_pct": compute_rate_percent(symbol_leaks, len(samples)),
                    "mean_rtf": mean_value(rtfs),
                    "p95_rtf": round(compute_percentile(rtfs, 95.0), 4),
                    "median_ms": lat_summary["median_ms"],
                    "p95_ms": lat_summary["p95_ms"],
                }
            )

    if export_wavs and manifest_rows:
        _write_csv(RESULTS_DIR / "tts_manifest.csv", manifest_rows)
    return rows


def run_lipsync_ablation(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Ablation 3: Do luong toc do Lip-Sync tren cung 01 video nhan vat mau (Cached ROI vs Uncached)."""
    avatar_vid = PROJECT_ROOT / "data" / "avatar_assets" / "sample_avatar.mp4"
    roi_npz = PROJECT_ROOT / "data" / "avatar_assets" / "mouth_roi_256.npz"
    ensure_sample_avatar_assets(avatar_vid, roi_npz, roi_size=256)

    wav_dir = RESULTS_DIR / "tts_wavs"
    tts = LocalVietTTSEngine(TTSConfig(engine="piper", output_dir=wav_dir))
    probe_text = (
        "Dạ mẫu áo Polo sợi tre mình chọn sai lờ là vừa vặn ạ, "
        "sản phẩm đang giảm bốn mươi ba phần trăm còn một trăm bốn mươi chín nghìn đồng ạ."
    )
    tts_res = tts.synthesize(probe_text, output_stem="ls_probe")
    if not tts_res.wav_path:
        return []

    configs = [
        ("LS_OPENCV_VISEME_UNCACHED", "opencv_viseme_fallback", 256, False),
        ("LS_OPENCV_VISEME_CACHED", "opencv_viseme_fallback", 256, True),
        ("LS_WAV2LIP_96_UNCACHED", "wav2lip_onnx", 96, False),
        ("LS_WAV2LIP_96_CACHED", "wav2lip_onnx", 96, True),
        ("LS_WAV2LIP_256_CACHED", "wav2lip_onnx", 256, True),
    ]
    rows: List[Dict[str, Any]] = []
    for cfg_id, mode, roi_size, cached in configs:
        engine = LocalLipSyncEngine(
            LipSyncConfig(
                mode=mode,
                roi_size=roi_size,
                cached_roi=cached,
                avatar_video_path=avatar_vid,
                roi_cache_path=roi_npz,
                output_dir=RESULTS_DIR / "ls_tmp",
            )
        )
        engine.warmup()
        res = engine.render(tts_res.wav_path, output_stem=f"probe_{cfg_id.lower()}")
        rows.append(
            {
                "config_id": cfg_id,
                "backend": res.backend,
                "cached_roi": cached,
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
    parser.add_argument(
        "--ollama-models",
        type=str,
        default="",
        help="Danh sach model Ollama phan tach dau phay (vi du: sailor2:1b,qwen2.5:3b)",
    )
    parser.add_argument(
        "--tts-engines",
        type=str,
        default="piper",
        help="Danh sach TTS engine phan tach dau phay (vi du: piper,mms,vieneu)",
    )
    parser.add_argument("--export-wavs", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / "ablation_summary.json"
    existing_summary: Dict[str, Any] = {}
    if out_json.exists():
        try:
            existing_summary = json.loads(out_json.read_text(encoding="utf-8"))
        except Exception:
            existing_summary = {}

    samples = load_benchmark(args.benchmark)
    tts_engines = [e.strip() for e in args.tts_engines.split(",") if e.strip()]
    summary: Dict[str, Any] = {
        **existing_summary,
        "benchmark_file": str(args.benchmark.relative_to(PROJECT_ROOT))
        if args.benchmark.is_relative_to(PROJECT_ROOT)
        else str(args.benchmark),
        "samples_count": len(samples),
        "reference_date": REFERENCE_DATE.isoformat(),
        "system_resources": sample_system_resources(),
    }

    if args.mode in ("slm", "all"):
        model_list = [m.strip() for m in args.ollama_models.split(",") if m.strip()] or None
        slm_rows = run_slm_ablation(
            samples,
            use_ollama=args.use_ollama,
            ollama_model=args.ollama_model,
            ollama_models=model_list,
        )
        summary["slm_ablation"] = slm_rows
        _write_csv(RESULTS_DIR / "ablation_slm.csv", slm_rows)
    if args.mode in ("tts", "all"):
        tts_rows = run_tts_ablation(samples, export_wavs=args.export_wavs, engines=tts_engines)
        summary["tts_ablation"] = tts_rows
        _write_csv(RESULTS_DIR / "ablation_tts.csv", tts_rows)
    if args.mode in ("lipsync", "all"):
        ls_rows = run_lipsync_ablation(samples)
        summary["lipsync_ablation"] = ls_rows
        _write_csv(RESULTS_DIR / "ablation_lipsync.csv", ls_rows)

    with out_json.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
