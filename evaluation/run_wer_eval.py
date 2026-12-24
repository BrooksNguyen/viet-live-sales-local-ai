#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Do WER & CER that tren tep .wav TTS bang vinai/PhoWhisper-medium (chay trong .venv-eval hoac Colab)."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from evaluation.metrics import (
    clean_transcript_vi,
    compute_cer_percent,
    compute_wer_percent,
    mean_value,
)
from evaluation.run_ablation import DEFAULT_BENCHMARK, REFERENCE_DATE, RESULTS_DIR, load_benchmark
from src.audio_visual.tts_engine import LocalVietTTSEngine, TTSConfig
from src.domain.schemas import PROJECT_ROOT, load_domain_config, load_products
from src.nlp.rag_and_verifier import SchemaDrivenFactSlotVerifier, VietnameseCommentAnalyzer
from src.preprocessing.text_normalizer import VietEcomTextNormalizer


def _select_torch_device() -> str:
    import torch  # type: ignore

    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_real_wer_evaluation(
    samples: List[Dict[str, Any]],
    asr_model_id: str = "vinai/PhoWhisper-medium",
    include_mms: bool = True,
) -> Dict[str, Any]:
    """Tong hop .wav that (Piper OFF/ON + MMS-TTS-Vie ON) va cham WER/CER bang PhoWhisper."""
    from transformers import pipeline  # type: ignore

    device = _select_torch_device()
    print(f"[WER Eval] Loading ASR model '{asr_model_id}' on device='{device}' ...")
    asr = pipeline(
        "automatic-speech-recognition",
        model=asr_model_id,
        device=device,
    )

    normalizer = VietEcomTextNormalizer()
    wav_dir = RESULTS_DIR / "tts_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    configs: List[tuple[str, str, bool]] = [
        ("TTS_PIPER_NORM_OFF", "piper", False),
        ("TTS_PIPER_NORM_ON", "piper", True),
    ]
    if include_mms:
        configs.append(("TTS_MMS_NORM_ON", "mms", True))

    summary_rows: List[Dict[str, Any]] = []
    detail_rows: List[Dict[str, Any]] = []

    for cfg_id, eng_name, norm_enabled in configs:
        tts_engine = LocalVietTTSEngine(
            TTSConfig(engine=eng_name, output_dir=wav_dir, allow_synthetic_fallback=False)
        )
        tts_engine.warmup()

        wers: List[float] = []
        cers: List[float] = []
        rtfs: List[float] = []
        backends: set[str] = set()
        t_cfg = time.perf_counter()

        for item in samples:
            domain_cfg = load_domain_config(str(item["domain"]))
            products = load_products(domain_cfg)
            event = VietnameseCommentAnalyzer.analyze(str(item["comment"]), domain_cfg)
            product = VietnameseCommentAnalyzer.select_product(
                str(item["comment"]), products, domain_cfg.default_product_id
            )
            slots = SchemaDrivenFactSlotVerifier.lock_facts(event, product, reference_date=REFERENCE_DATE)
            raw_reply = SchemaDrivenFactSlotVerifier.build_grounded_reply(event, product, slots)
            gold_spoken = normalizer.normalize_for_tts(raw_reply).normalized_text
            tts_input = gold_spoken if norm_enabled else raw_reply

            stem = f"wer_{cfg_id.lower()}_{item['sample_id']}"
            tts_res = tts_engine.synthesize(tts_input, output_stem=stem)
            assert tts_res.wav_path is not None
            rtfs.append(tts_res.rtf)
            backends.add(tts_res.backend)

            asr_out = asr(tts_res.wav_path)
            hyp_text = str(asr_out.get("text", "")).strip()
            sample_wer = compute_wer_percent(gold_spoken, hyp_text)
            sample_cer = compute_cer_percent(gold_spoken, hyp_text)
            wers.append(sample_wer)
            cers.append(sample_cer)

            detail_rows.append(
                {
                    "config_id": cfg_id,
                    "sample_id": item["sample_id"],
                    "tts_input": tts_input,
                    "gold_spoken_ref": clean_transcript_vi(gold_spoken),
                    "asr_hypothesis": clean_transcript_vi(hyp_text),
                    "wer_pct": sample_wer,
                    "cer_pct": sample_cer,
                    "rtf": tts_res.rtf,
                }
            )

        elapsed_sec = round(time.perf_counter() - t_cfg, 2)
        row = {
            "config_id": cfg_id,
            "backend": ",".join(sorted(backends)),
            "normalizer_enabled": norm_enabled,
            "asr_judge": asr_model_id,
            "asr_device": device,
            "samples": len(samples),
            "mean_wer_pct": round(mean_value(wers), 2),
            "mean_cer_pct": round(mean_value(cers), 2),
            "mean_rtf": mean_value(rtfs),
            "eval_elapsed_sec": elapsed_sec,
        }
        print(f"[WER Eval] {cfg_id}: WER={row['mean_wer_pct']}% | CER={row['mean_cer_pct']}% | RTF={row['mean_rtf']}")
        summary_rows.append(row)

    _write_csv(RESULTS_DIR / "tts_wer_summary.csv", summary_rows)
    _write_csv(RESULTS_DIR / "tts_wer_details.csv", detail_rows)
    payload = {
        "benchmark_samples": len(samples),
        "asr_model": asr_model_id,
        "device": device,
        "results": summary_rows,
    }
    with (RESULTS_DIR / "tts_wer_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return payload


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cham WER/CER that cho TTS tieng Viet bang PhoWhisper")
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--limit", type=int, default=0, help="Gioi han so mau chay (0 = chay toan bo)")
    parser.add_argument("--asr-model", type=str, default="vinai/PhoWhisper-medium")
    parser.add_argument("--no-mms", action="store_true", help="Bo qua facebook/mms-tts-vie")
    args = parser.parse_args()

    samples = load_benchmark(args.benchmark)
    if args.limit > 0:
        # Lay mau phan tang can bang giua 2 mien (fashion & dongnai_ocop)
        fashion = [s for s in samples if s["domain"] == "fashion"][: args.limit // 2]
        ocop = [s for s in samples if s["domain"] == "dongnai_ocop"][: args.limit - len(fashion)]
        samples = fashion + ocop

    summary = run_real_wer_evaluation(
        samples=samples,
        asr_model_id=args.asr_model,
        include_mms=not args.no_mms,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
