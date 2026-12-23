#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cac ham tinh chi so dinh luong thuc te cho Chuong 4 (median, p95, accuracy, refusal)."""

from __future__ import annotations

import math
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
