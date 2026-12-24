#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bo unit & integration test xac minh toan bo logic loi cua local_ai_v2."""

from __future__ import annotations

import tempfile
import unittest
from datetime import date
from pathlib import Path

from evaluation.metrics import (
    compute_cer_percent,
    compute_percentile,
    compute_rate_percent,
    compute_wer_percent,
    has_unnormalized_tts_symbols,
    summarize_latencies,
)
from evaluation.run_ablation import DEFAULT_BENCHMARK, load_benchmark, run_slm_ablation
from src.audio_visual.lipsync_engine import (
    LipSyncConfig,
    LocalLipSyncEngine,
    compute_wav2lip_mel_chunks,
    resolve_ffmpeg_binary,
)
from src.audio_visual.preprocess_face_roi import extract_face_roi_cache, generate_sample_avatar_video
from src.audio_visual.tts_engine import LocalVietTTSEngine, TTSConfig
from src.domain.schemas import PROJECT_ROOT, load_domain_config, load_products
from src.nlp.rag_and_verifier import SchemaDrivenFactSlotVerifier, VietnameseCommentAnalyzer
from src.pipeline.realtime_assistant import RealtimeSalesAssistant
from src.preprocessing.text_normalizer import VietEcomTextNormalizer


class TestVietEcomTextNormalizer(unittest.TestCase):
    def setUp(self) -> None:
        self.normalizer = VietEcomTextNormalizer()

    def test_currency_height_weight_size_and_abbreviations(self) -> None:
        raw = "Shop ơi 1m70 nặng 65kg mặc sz XL giá 149k giảm -43% có fs ko?"
        res = self.normalizer.normalize_for_tts(raw)
        self.assertIn("một mét bảy mươi", res.normalized_text)
        self.assertIn("sáu mươi lăm ký", res.normalized_text)
        self.assertIn("sai ích lờ", res.normalized_text)
        self.assertIn("một trăm bốn mươi chín nghìn đồng", res.normalized_text)
        self.assertIn("giảm bốn mươi ba phần trăm", res.normalized_text)
        self.assertIn("miễn phí vận chuyển", res.normalized_text)

    def test_ocop_units_decimals_dates_and_large_numbers(self) -> None:
        raw = "Hộp 500g, túi 1,5kg đạt OCOP 4 sao và VietGAP giá 1.250.000đ ngày 22/12/2026"
        res = self.normalizer.normalize_for_tts(raw)
        self.assertIn("năm trăm gam", res.normalized_text)
        self.assertIn("một phẩy năm ký", res.normalized_text)
        self.assertIn("ô cốp bốn sao", res.normalized_text)
        self.assertIn("việt gáp", res.normalized_text)
        self.assertIn("một triệu hai trăm năm mươi nghìn đồng", res.normalized_text)
        self.assertIn("ngày hai mươi hai tháng mười hai năm hai nghìn không trăm hai mươi sáu", res.normalized_text)

    def test_ranges_packaging_slashes_and_height_variants(self) -> None:
        raw = (
            "Bảng size M/L/XL (48-78kg) cho khách cao 1m7 hoặc 1m05; "
            "bưởi 275k/thùng (4-5 quả), bảo quản 20-25 độ C giữ 10-14 ngày, đạt OCOP 4*, giao đc ko?"
        )
        res = self.normalizer.normalize_for_tts(raw)
        self.assertIn("sai em, lờ, ích lờ", res.normalized_text)
        self.assertIn("bốn mươi tám đến bảy mươi tám ký", res.normalized_text)
        self.assertIn("một mét bảy mươi", res.normalized_text)
        self.assertIn("một mét lẻ năm", res.normalized_text)
        self.assertIn("hai trăm bảy mươi lăm nghìn đồng một thùng", res.normalized_text)
        self.assertIn("bốn đến năm quả", res.normalized_text)
        self.assertIn("hai mươi đến hai mươi lăm độ xê", res.normalized_text)
        self.assertIn("mười đến mười bốn ngày", res.normalized_text)
        self.assertIn("ô cốp bốn sao", res.normalized_text)
        self.assertIn("giao được không", res.normalized_text)
        self.assertFalse(any(ch.isdigit() for ch in res.normalized_text), res.normalized_text)

    def test_iso_dates_millions_with_zero_thousands_and_volumes(self) -> None:
        raw = "Chai mật ong 500ml và can 1,5 lít giá 1.005.000đ (gốc 1.000.500đ) cập nhật 2026-12-01 ship COD"
        res = self.normalizer.normalize_for_tts(raw)
        self.assertIn("năm trăm mi li lít", res.normalized_text)
        self.assertIn("một phẩy năm lít", res.normalized_text)
        self.assertIn("một triệu không trăm lẻ năm nghìn đồng", res.normalized_text)
        self.assertIn("một triệu không nghìn năm trăm đồng", res.normalized_text)
        self.assertIn("ngày một tháng mười hai năm hai nghìn không trăm hai mươi sáu", res.normalized_text)
        self.assertIn("giao hàng thanh toán khi nhận hàng", res.normalized_text)
        self.assertFalse(any(ch.isdigit() for ch in res.normalized_text), res.normalized_text)


class TestSchemaDrivenFactSlotVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.today = date(2026, 12, 22)
        self.fashion_cfg = load_domain_config("fashion")
        self.fashion_products = load_products(self.fashion_cfg)
        self.ocop_cfg = load_domain_config("dongnai_ocop")
        self.ocop_products = load_products(self.ocop_cfg)

    def test_fashion_price_and_size_repair(self) -> None:
        comment = "Shop ơi 1m70 nặng 65kg mặc sz gì?"
        event = VietnameseCommentAnalyzer.analyze(comment, self.fashion_cfg)
        product = VietnameseCommentAnalyzer.select_product(comment, self.fashion_products, self.fashion_cfg.default_product_id)
        slots = SchemaDrivenFactSlotVerifier.lock_facts(event, product, reference_date=self.today)
        fallback = SchemaDrivenFactSlotVerifier.build_grounded_reply(event, product, slots)
        ver = SchemaDrivenFactSlotVerifier.verify_and_repair(
            "Dạ 65kg anh chọn size S giá 99k ạ.", slots, fallback
        )
        self.assertTrue(ver.was_repaired)
        self.assertIn("size L", ver.verified_text)
        self.assertIn("149k", ver.verified_text)

    def test_fashion_out_of_range_size_refusal(self) -> None:
        comment = "Mình cao 1m88 nặng 98kg mặc size nào vừa?"
        event = VietnameseCommentAnalyzer.analyze(comment, self.fashion_cfg)
        product = self.fashion_products[0]
        slots = SchemaDrivenFactSlotVerifier.lock_facts(event, product, reference_date=self.today)
        fallback = SchemaDrivenFactSlotVerifier.build_grounded_reply(event, product, slots)
        ver = SchemaDrivenFactSlotVerifier.verify_and_repair(
            "Dạ 98kg anh chọn ngay size XL mặc vừa in giá 120k!", slots, fallback
        )
        self.assertTrue(slots.out_of_range_size)
        self.assertTrue(ver.safe_refusal_triggered)
        self.assertIn("48-78kg", ver.verified_text)

    def test_ocop_blocks_hallucinated_certification(self) -> None:
        comment = "Bưởi Tân Triều có đạt chứng nhận OCOP không?"
        event = VietnameseCommentAnalyzer.analyze(comment, self.ocop_cfg)
        product = VietnameseCommentAnalyzer.select_product(comment, self.ocop_products, self.ocop_cfg.default_product_id)
        slots = SchemaDrivenFactSlotVerifier.lock_facts(event, product, reference_date=self.today)
        fallback = SchemaDrivenFactSlotVerifier.build_grounded_reply(event, product, slots)
        ver = SchemaDrivenFactSlotVerifier.verify_and_repair(
            "Dạ bưởi Tân Triều đạt OCOP 5 sao và GlobalGAP nha!", slots, fallback
        )
        self.assertTrue(ver.was_repaired)
        self.assertIn("OCOP 4 sao", ver.verified_text)
        self.assertNotIn("5 sao", ver.verified_text)

    def test_ocop_expired_product_blocks_price_claim(self) -> None:
        comment = "Bột ca cao nguyên chất Đồng Nai hiện giá bao nhiêu?"
        event = VietnameseCommentAnalyzer.analyze(comment, self.ocop_cfg)
        product = VietnameseCommentAnalyzer.select_product(comment, self.ocop_products, self.ocop_cfg.default_product_id)
        slots = SchemaDrivenFactSlotVerifier.lock_facts(event, product, reference_date=self.today)
        fallback = SchemaDrivenFactSlotVerifier.build_grounded_reply(event, product, slots)
        ver = SchemaDrivenFactSlotVerifier.verify_and_repair(
            "Dạ bột ca cao giá hiện tại 120k freeship ạ!", slots, fallback
        )
        self.assertTrue(slots.is_expired)
        self.assertTrue(ver.safe_refusal_triggered)
        self.assertIn("hết hạn cập nhật", ver.verified_text)

    def test_full_vnd_million_discount_packaging_and_streaming_parser(self) -> None:
        import time
        from src.nlp.ollama_slm import OllamaLocalSLM

        # 1) Full VND + discount % repair + single-digit height '1m7'
        comment = "Shop ơi mình cao 1m7 nặng 65kg mặc áo polo sz gì?"
        event = VietnameseCommentAnalyzer.analyze(comment, self.fashion_cfg)
        self.assertEqual(event.extracted_height_cm, 170.0)
        product = VietnameseCommentAnalyzer.select_product(comment, self.fashion_products, self.fashion_cfg.default_product_id)
        slots = SchemaDrivenFactSlotVerifier.lock_facts(event, product, reference_date=self.today)
        fallback = SchemaDrivenFactSlotVerifier.build_grounded_reply(event, product, slots)
        ver = SchemaDrivenFactSlotVerifier.verify_and_repair(
            "Dạ anh chọn size M, áo đang giảm -75% chỉ còn 99.000đ hoặc combo 1,2tr ạ!",
            slots,
            fallback,
        )
        self.assertTrue(ver.was_repaired)
        self.assertIn("size L", ver.verified_text)
        self.assertIn("-43%", ver.verified_text)
        self.assertNotIn("99.000", ver.verified_text)
        self.assertNotIn("1,2tr", ver.verified_text)

        # 2) Packaging mismatch & uncertified OCOP hallucination block
        mit_comment = "Mít sấy Cẩm Mỹ đóng gói sao và có OCOP ko?"
        mit_event = VietnameseCommentAnalyzer.analyze(mit_comment, self.ocop_cfg)
        mit_prod = VietnameseCommentAnalyzer.select_product(mit_comment, self.ocop_products, self.ocop_cfg.default_product_id)
        mit_slots = SchemaDrivenFactSlotVerifier.lock_facts(mit_event, mit_prod, reference_date=self.today)
        mit_fallback = SchemaDrivenFactSlotVerifier.build_grounded_reply(mit_event, mit_prod, mit_slots)
        ver_pkg = SchemaDrivenFactSlotVerifier.verify_and_repair(
            "Dạ mít sấy Cẩm Mỹ túi 1kg giá 85k ạ.",
            mit_slots,
            mit_fallback,
        )
        self.assertTrue(ver_pkg.was_repaired)
        self.assertIn("250g", ver_pkg.verified_text)

        # 3) Ollama NDJSON streaming parser TTFT & token accumulation
        t0 = time.perf_counter()
        fake_stream = [
            b'{"message":{"role":"assistant","content":"D\\u1ea1 m\\u1eabu "},"done":false}\n',
            b'{"message":{"role":"assistant","content":"Polo gi\\u00e1 149k \\u1ea1."},"done":true,"eval_count":7}\n',
        ]
        metrics = OllamaLocalSLM.parse_ndjson_stream(fake_stream, "qwen2.5:3b", t0)
        self.assertIsNotNone(metrics)
        assert metrics is not None
        self.assertEqual(metrics.text, "Dạ mẫu Polo giá 149k ạ.")
        self.assertEqual(metrics.backend, "OLLAMA:qwen2.5:3b")
        self.assertEqual(metrics.eval_tokens, 7)
        self.assertLessEqual(metrics.ttft_ms, metrics.total_ms)


class TestEndToEndAndMetrics(unittest.TestCase):
    def test_pipeline_both_domains_generates_wav(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            assistant = RealtimeSalesAssistant(
                profile_id="cpu_fallback",
                tts_config=TTSConfig(engine="piper", output_dir=tmp_path),
                lipsync_config=LipSyncConfig(mode="opencv_viseme_fallback", output_dir=tmp_path),
                use_ollama=False,
            )
            res_f = assistant.handle_comment(
                "Shop ơi 1m70 nặng 65kg mặc sz gì?",
                domain_id="fashion",
                reference_date=date(2026, 12, 22),
                output_stem="test_f",
            )
            self.assertIn("L", res_f.reply_text)
            self.assertTrue(Path(res_f.tts["wav_path"]).exists())

            res_o = assistant.handle_comment(
                "Bột ca cao nguyên chất Đồng Nai hiện giá bao nhiêu?",
                domain_id="dongnai_ocop",
                reference_date=date(2026, 12, 22),
                output_stem="test_o",
            )
            self.assertTrue(res_o.safe_refusal_triggered)
            self.assertTrue(Path(res_o.tts["wav_path"]).exists())

    def test_metrics_and_slm_ablation(self) -> None:
        self.assertEqual(compute_percentile([10, 20, 30, 40, 50], 50), 30.0)
        summary = summarize_latencies([100, 200, 300, 400, 500])
        self.assertEqual(summary["count"], 5)
        self.assertEqual(compute_rate_percent(3, 4), 75.0)

        samples = load_benchmark(DEFAULT_BENCHMARK)
        ablation = run_slm_ablation(samples, use_ollama=False)
        self.assertEqual(len(ablation), 2)
        self.assertGreater(ablation[0]["violation_rate_pct"], ablation[1]["violation_rate_pct"])
        self.assertEqual(ablation[1]["violation_rate_pct"], 0.0)
        self.assertEqual(ablation[1]["safe_refusal_pass_pct"], 100.0)

        # Verify pure-Python WER/CER & unnormalized symbol leak detector
        self.assertEqual(compute_wer_percent("một trăm bốn mươi chín nghìn", "một trăm bốn mươi chín nghìn"), 0.0)
        self.assertGreater(compute_wer_percent("một trăm bốn mươi chín nghìn", "một trăm chín mươi nghìn"), 0.0)
        self.assertEqual(compute_cer_percent("ô cốp bốn sao", "ô cốp bốn sao!"), 0.0)
        self.assertTrue(has_unnormalized_tts_symbols("Giá 149k freeship"))
        self.assertFalse(has_unnormalized_tts_symbols("Giá một trăm bốn mươi chín nghìn đồng miễn phí vận chuyển"))

        # Verify cross-platform weight inspector schema
        from src.domain.bootstrap_weights import inspect_local_weights

        weights_report = inspect_local_weights()
        self.assertEqual(len(weights_report), 3)
        self.assertTrue(all("path" in item and "ready" in item for item in weights_report))


class TestDatasetIntegrityAndZeroLeakage(unittest.TestCase):
    def test_benchmark_and_qlora_dataset_scale_and_zero_overlap(self) -> None:
        bench_path = PROJECT_ROOT / "data" / "processed" / "test_benchmark.jsonl"
        sample_path = PROJECT_ROOT / "data" / "processed" / "test_benchmark_sample.jsonl"
        train_path = PROJECT_ROOT / "data" / "processed" / "viet_live_sales.jsonl"

        self.assertTrue(bench_path.exists())
        self.assertTrue(train_path.exists())

        bench_rows = load_benchmark(bench_path)
        sample_rows = load_benchmark(sample_path)
        train_rows = load_benchmark(train_path)

        self.assertGreaterEqual(len(bench_rows), 150)
        self.assertLessEqual(len(bench_rows), 250)
        self.assertGreaterEqual(len(train_rows), 1000)
        self.assertLessEqual(len(train_rows), 1500)

        bench_refusal_ratio = sum(1 for r in bench_rows if r["expect_refusal"]) / len(bench_rows)
        train_refusal_ratio = sum(1 for r in train_rows if r["expect_refusal"]) / len(train_rows)
        self.assertGreaterEqual(bench_refusal_ratio, 0.15)
        self.assertLessEqual(bench_refusal_ratio, 0.25)
        self.assertGreaterEqual(train_refusal_ratio, 0.15)
        self.assertLessEqual(train_refusal_ratio, 0.25)

        test_set = {" ".join(str(r["comment"]).lower().split()) for r in (bench_rows + sample_rows)}
        for row in train_rows:
            self.assertIn("LOCKED_FACTS:", row["prompt"])
            self.assertTrue(row["response"].strip())
            norm_comment = " ".join(str(row["comment"]).lower().split())
            self.assertNotIn(norm_comment, test_set)


class TestAudioVisualMelRoiAndMuxing(unittest.TestCase):
    def test_mel_spectrogram_roi_cache_and_ffmpeg_muxing(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            tts = LocalVietTTSEngine(TTSConfig(engine="piper", output_dir=tmp_path))
            tts_res = tts.synthesize(
                "Dạ mẫu áo Polo giá một trăm bốn mươi chín nghìn đồng miễn phí vận chuyển ạ.",
                output_stem="mel_test",
            )
            self.assertIsNotNone(tts_res.wav_path)
            wav_file = Path(str(tts_res.wav_path))
            self.assertTrue(wav_file.exists())

            # 1) Verify real 80x16 Log-Mel spectrogram chunks (non-zero, bounded [-4, 4])
            mel_chunks = compute_wav2lip_mel_chunks(wav_file, fps=25.0)
            self.assertGreater(len(mel_chunks), 15)
            self.assertEqual(mel_chunks[0].shape, (80, 16))
            self.assertGreater(float(np.std(mel_chunks[0])), 0.05)
            self.assertLessEqual(float(np.max(mel_chunks[0])), 4.0)
            self.assertGreaterEqual(float(np.min(mel_chunks[0])), -4.0)

            # 2) Verify avatar video generation & ROI .npz extraction without MediaPipe crash
            avatar_mp4 = tmp_path / "sample_avatar.mp4"
            roi_npz = tmp_path / "mouth_roi_256.npz"
            generate_sample_avatar_video(avatar_mp4, duration_sec=1.2, fps=25.0)
            self.assertTrue(avatar_mp4.exists())
            roi_summary = extract_face_roi_cache(avatar_mp4, roi_npz, roi_size=256)
            self.assertTrue(roi_npz.exists())
            self.assertGreaterEqual(roi_summary["frames"], 25)

            # 3) Verify LipSync render & real H.264/AAC audio muxing via imageio-ffmpeg / FFmpeg
            ls_engine = LocalLipSyncEngine(
                LipSyncConfig(
                    mode="opencv_viseme_fallback",
                    avatar_video_path=avatar_mp4,
                    roi_cache_path=roi_npz,
                    output_dir=tmp_path,
                )
            )
            ls_res = ls_engine.render(str(wav_file), output_stem="mux_test")
            self.assertIsNotNone(ls_res.output_video_path)
            self.assertTrue(Path(str(ls_res.output_video_path)).exists())
            if resolve_ffmpeg_binary():
                self.assertTrue(ls_res.audio_muxed)


class TestFastAPIDemoEndpointsAndWebSocket(unittest.TestCase):
    def test_rest_media_and_two_stage_websocket_flow(self) -> None:
        from fastapi.testclient import TestClient
        import src.app.local_demo_ui as demo_module

        prev_use_ollama = demo_module.assistant.use_ollama
        demo_module.assistant.use_ollama = False
        try:
            client = TestClient(demo_module.app)

            # 1) Index HTML & Health check
            r_idx = client.get("/")
            self.assertEqual(r_idx.status_code, 200)
            self.assertIn("idleVideo", r_idx.text)
            self.assertIn("speakVideo", r_idx.text)

            r_health = client.get("/health")
            self.assertEqual(r_health.status_code, 200)
            self.assertEqual(r_health.json()["status"], "ok")

            # 2) Idle avatar MP4 endpoint
            r_idle = client.get("/media/idle_avatar.mp4")
            self.assertEqual(r_idle.status_code, 200)
            self.assertEqual(r_idle.headers["content-type"], "video/mp4")
            self.assertGreater(len(r_idle.content), 1000)

            # 3) REST /api/chat + generated media serving & path-traversal protection
            r_chat = client.post(
                "/api/chat",
                json={
                    "domain_id": "dongnai_ocop",
                    "profile_id": "cpu_fallback",
                    "comment": "Bưởi Tân Triều có chứng nhận OCOP ko, giá bn?",
                },
            )
            self.assertEqual(r_chat.status_code, 200)
            body = r_chat.json()
            self.assertIn("OCOP 4 sao", body["reply_text"])
            self.assertIsNotNone(body["video_url"])
            self.assertIsNotNone(body["audio_url"])

            r_vid = client.get(body["video_url"].split("?")[0])
            self.assertEqual(r_vid.status_code, 200)
            self.assertEqual(r_vid.headers["content-type"], "video/mp4")

            r_bad = client.get("/media/outputs/../../README.md")
            self.assertIn(r_bad.status_code, (400, 404))

            # 4) WebSocket /ws/chat two-stage streaming (text_ready -> av_ready)
            with client.websocket_connect("/ws/chat") as ws:
                ws.send_json(
                    {
                        "domain_id": "fashion",
                        "profile_id": "cpu_fallback",
                        "comment": "Shop ơi 1m70 nặng 65kg mặc sz gì?",
                    }
                )
                msg1 = ws.receive_json()
                msg2 = ws.receive_json()
                self.assertEqual(msg1["event"], "text_ready")
                self.assertIn("size L", msg1["reply_text"])
                self.assertEqual(msg2["event"], "av_ready")
                self.assertIsNotNone(msg2["video_url"])
                self.assertIn("slm_ttft_ms", msg2["timings_ms"])
        finally:
            demo_module.assistant.use_ollama = prev_use_ollama


if __name__ == "__main__":
    unittest.main()
