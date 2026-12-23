#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cac ham tinh chi so dinh luong thuc te cho Chuong 4 (median, p95, accuracy, refusal, WER/CER)."""

from __future__ import annotations

import math
import re
from typing import Iterable, List, Sequence


def compute_percentile(values: Sequence[float], percentile: float) -> float:
    """Tinh phan vi (vi du 50 cho median, 95 cho p95)."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    rank = (percentile / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 3)
    weight = rank - low
    return round(ordered[low] * (1.0 - weight) + ordered[high] * weight, 3)


def summarize_latencies(latencies_ms: Sequence[float]) -> dict:
    """Tra ve count, median_ms, p95_ms va max_ms."""
    if not latencies_ms:
        return {"count": 0, "median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    return {
        "count": len(latencies_ms),
        "median_ms": compute_percentile(latencies_ms, 50.0),
        "p95_ms": compute_percentile(latencies_ms, 95.0),
        "max_ms": round(max(float(v) for v in latencies_ms), 3),
    }


def compute_rate_percent(hits: int, total: int) -> float:
    """Tinh ty le phan tram an toan."""
    if total <= 0:
        return 0.0
    return round((hits / float(total)) * 100.0, 2)


def mean_value(values: Iterable[float]) -> float:
    """Tinh trung binh cong an toan."""
    items: List[float] = [float(v) for v in values]
    if not items:
        return 0.0
    return round(sum(items) / len(items), 4)


def clean_transcript_vi(text: str) -> str:
    """Chuan hoa chu thuong va bo dau cau truoc khi tinh WER/CER."""
    lowered = (text or "").lower().strip()
    cleaned = re.sub(r"[.,!?;:\"()\[\]{}—–\-]", " ", lowered)
    return " ".join(cleaned.split())


def _levenshtein_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    if not seq_a:
        return len(seq_b)
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, tok_a in enumerate(seq_a, 1):
        curr = [i] + [0] * len(seq_b)
        for j, tok_b in enumerate(seq_b, 1):
            cost = 0 if tok_a == tok_b else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_wer_percent(reference: str, hypothesis: str) -> float:
    """Tinh Word Error Rate (%) giua chuoi tham chieu va chuoi ASR."""
    ref_words = clean_transcript_vi(reference).split()
    hyp_words = clean_transcript_vi(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 100.0
    dist = _levenshtein_distance(ref_words, hyp_words)
    return round((dist / float(len(ref_words))) * 100.0, 2)


def compute_cer_percent(reference: str, hypothesis: str) -> float:
    """Tinh Character Error Rate (%) giua chuoi tham chieu va chuoi ASR."""
    ref_chars = list(clean_transcript_vi(reference).replace(" ", ""))
    hyp_chars = list(clean_transcript_vi(hypothesis).replace(" ", ""))
    if not ref_chars:
        return 0.0 if not hyp_chars else 100.0
    dist = _levenshtein_distance(ref_chars, hyp_chars)
    return round((dist / float(len(ref_chars))) * 100.0, 2)


def has_unnormalized_tts_symbols(text: str) -> bool:
    """Kiem tra chuoi dua vao TTS con chua chu so thô, ky hieu %, / hoac viet tat TMDT chua mo rong."""
    if any(ch.isdigit() for ch in text):
        return True
    if "%" in text or "/" in text:
        return True
    return bool(re.search(r"\b(?:sz|freeship|fs|ocop|vietgap|globalgap|ib|bn)\b", text, flags=re.IGNORECASE))
