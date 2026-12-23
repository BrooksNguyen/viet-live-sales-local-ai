#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VietEcomTextNormalizer v2 — Chuan hoa van ban TMDT & OCOP tieng Viet cho TTS."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class NormalizationResult:
    """Ket qua chuan hoa ngu am truoc khi dua vao mo hinh TTS."""

    raw_text: str
    normalized_text: str
    transformations_count: int
    applied_rules: List[str]
    latency_ms: float

    def to_dict(self) -> Dict[str, object]:
        """Xuat dict JSON."""
        return {
            "raw_text": self.raw_text,
            "normalized_text": self.normalized_text,
            "transformations_count": self.transformations_count,
            "applied_rules": list(self.applied_rules),
            "latency_ms": self.latency_ms,
        }


class VietEcomTextNormalizer:
    """Chuan hoa so lon, so thap phan, ngay thang, don vi nong san/OCOP va tu viet tat."""

    DIGIT_WORDS: Tuple[str, ...] = (
        "không",
        "một",
        "hai",
        "ba",
        "bốn",
        "năm",
        "sáu",
        "bảy",
        "tám",
        "chín",
    )

    SIZE_PHONETIC_MAP: Dict[str, str] = {
        "xs": "ích ét",
        "s": "ét",
        "m": "em",
        "l": "lờ",
        "xl": "ích lờ",
        "2xl": "hai ích lờ",
        "xxl": "hai ích lờ",
        "3xl": "ba ích lờ",
    }

    LOANWORD_LEXICON: Tuple[Tuple[str, str, str], ...] = (
        (r"\bflash\s*sale\b", "phờ lát sêu", "LOANWORD_FLASH_SALE"),
        (r"\bfreeship\b", "miễn phí vận chuyển", "LOANWORD_FREESHIP"),
        (r"\bfs\b", "miễn phí vận chuyển", "ABBR_FS"),
        (r"\bvoucher\b", "vao chờ", "LOANWORD_VOUCHER"),
        (r"\bdeal\b", "điu", "LOANWORD_DEAL"),
        (r"\bform\b", "phom", "LOANWORD_FORM"),
        (r"\blivestream\b", "lai trym", "LOANWORD_LIVESTREAM"),
        (r"\bshop\b", "sốp", "LOANWORD_SHOP"),
        (r"\bocop\b", "ô cốp", "CERT_OCOP"),
        (r"\bvietgap\b", "việt gáp", "CERT_VIETGAP"),
        (r"\bglobalgap\b", "gờ lô bần gáp", "CERT_GLOBALGAP"),
        (r"\binbox\b", "nhắn tin", "LOANWORD_INBOX"),
        (r"\bib\b", "nhắn tin", "ABBR_IB"),
        (r"\bsp\b", "sản phẩm", "ABBR_SP"),
        (r"\bbn\b", "bao nhiêu", "ABBR_BN"),
        (r"\bko\b", "không", "ABBR_KO"),
        (r"\bdc\b", "được", "ABBR_DC"),
    )

    @classmethod
    def number_to_vietnamese_words(cls, n: int) -> str:
        """Doc so nguyen (0..999.999.999) thanh chu tieng Viet chuan."""
        if n < 0:
            return f"âm {cls.number_to_vietnamese_words(-n)}"
        if n < 10:
            return cls.DIGIT_WORDS[n]
        if n < 100:
            return cls._read_two_digits(n)
        if n < 1000:
            return cls._read_three_digits(n)
        if n < 1_000_000:
            return cls._read_grouped(n, 1000, "nghìn")
        if n < 1_000_000_000:
            return cls._read_grouped(n, 1_000_000, "triệu")
        return str(n)

    @classmethod
    def decimal_to_vietnamese_words(cls, raw_num: str) -> str:
        """Doc so thap phan nhu '1,5' hoac '1.5' -> 'một phẩy năm'."""
        normalized = raw_num.replace(",", ".")
        if "." not in normalized:
            return cls.number_to_vietnamese_words(int(normalized))
        left, right = normalized.split(".", 1)
        left_words = cls.number_to_vietnamese_words(int(left))
        right_words = " ".join(cls.DIGIT_WORDS[int(ch)] for ch in right if ch.isdigit())
        return f"{left_words} phẩy {right_words}".strip()

    @classmethod
    def _read_two_digits(cls, n: int) -> str:
        tens, unit = divmod(n, 10)
        tens_str = "mười" if tens == 1 else f"{cls.DIGIT_WORDS[tens]} mươi"
        if unit == 0:
            return tens_str
        if unit == 1 and tens > 1:
            return f"{tens_str} mốt"
        if unit == 4 and tens > 1:
            return f"{tens_str} tư"
        if unit == 5:
            return f"{tens_str} lăm"
        return f"{tens_str} {cls.DIGIT_WORDS[unit]}"

    @classmethod
    def _read_three_digits(cls, n: int) -> str:
        hundreds, rem = divmod(n, 100)
        prefix = f"{cls.DIGIT_WORDS[hundreds]} trăm"
        if rem == 0:
            return prefix
        if rem < 10:
            return f"{prefix} lẻ {cls.DIGIT_WORDS[rem]}"
        return f"{prefix} {cls._read_two_digits(rem)}"

    @classmethod
    def _read_grouped(cls, n: int, divisor: int, label: str) -> str:
        high, low = divmod(n, divisor)
        head = f"{cls.number_to_vietnamese_words(high)} {label}"
        if low == 0:
            return head
        if low < 100 and divisor == 1000:
            return f"{head} không trăm {cls._read_two_digits(low)}" if low >= 10 else f"{head} không trăm lẻ {cls.DIGIT_WORDS[low]}"
        return f"{head} {cls.number_to_vietnamese_words(low)}"

    def normalize_for_tts(self, text: str) -> NormalizationResult:
        """Chuan hoa chuoi van ban tieng Viet TMDT / OCOP de dua vao TTS."""
        t0 = time.perf_counter()
        applied_rules: List[str] = []
        working = (text or "").strip()

        working = self._expand_dates(working, applied_rules)
        working = self._expand_currency_and_discount(working, applied_rules)
        working = self._expand_measurements(working, applied_rules)
        working = self._expand_size_tokens(working, applied_rules)
        working = self._expand_loanwords(working, applied_rules)
        working = " ".join(working.split())

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return NormalizationResult(
            raw_text=text,
            normalized_text=working,
            transformations_count=len(applied_rules),
            applied_rules=applied_rules,
            latency_ms=elapsed_ms,
        )

    def _expand_dates(self, text: str, rules: List[str]) -> str:
        def _repl(match: re.Match[str]) -> str:
            rules.append("DATE_DMY")
            day, month, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
            return (
                f"ngày {self.number_to_vietnamese_words(day)} "
                f"tháng {self.number_to_vietnamese_words(month)} "
                f"năm {self.number_to_vietnamese_words(year)}"
            )

        return re.sub(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", _repl, text)

    def _expand_measurements(self, text: str, rules: List[str]) -> str:
        def _repl_height(match: re.Match[str]) -> str:
            rules.append("METRIC_HEIGHT_M_CM")
            return f"một mét {self.number_to_vietnamese_words(int(match.group(1)))}"

        text = re.sub(r"\b1\s*m\s*(\d{2})\b", _repl_height, text, flags=re.IGNORECASE)

        def _repl_cm(match: re.Match[str]) -> str:
            rules.append("METRIC_HEIGHT_CM")
            return f"{self.number_to_vietnamese_words(int(match.group(1)))} xen ti mét"

        text = re.sub(r"\b(1[4-9]\d)\s*cm\b", _repl_cm, text, flags=re.IGNORECASE)

        def _repl_kg(match: re.Match[str]) -> str:
            rules.append("METRIC_WEIGHT_KG")
            return f"{self.decimal_to_vietnamese_words(match.group(1))} ký"

        text = re.sub(r"\b(\d{1,3}(?:[.,]\d)?)\s*(?:kg|kí|kilo)\b", _repl_kg, text, flags=re.IGNORECASE)

        def _repl_gram(match: re.Match[str]) -> str:
            rules.append("METRIC_WEIGHT_GRAM")
            return f"{self.number_to_vietnamese_words(int(match.group(1)))} gam"

        return re.sub(r"\b(\d{1,4})\s*(?:gr|gram|g)\b", _repl_gram, text, flags=re.IGNORECASE)

    def _expand_currency_and_discount(self, text: str, rules: List[str]) -> str:
        def _repl_million(match: re.Match[str]) -> str:
            rules.append("CURRENCY_MILLION")
            tr_val = int(match.group(1))
            rem = int(match.group(2)) * 100 if match.group(2) else 0
            base = f"{self.number_to_vietnamese_words(tr_val)} triệu"
            if rem > 0:
                return f"{base} {self.number_to_vietnamese_words(rem)} nghìn đồng"
            return f"{base} đồng"

        text = re.sub(r"\b(\d+)\s*tr(?:iệu)?\s*(\d)?\b", _repl_million, text, flags=re.IGNORECASE)

        def _repl_vnd(match: re.Match[str]) -> str:
            rules.append("CURRENCY_VND_FULL")
            digits = match.group(1).replace(".", "").replace(",", "")
            return f"{self.number_to_vietnamese_words(int(digits))} đồng"

        text = re.sub(r"\b(\d{1,3}(?:[.,]\d{3})+)\s*(?:đ|vnđ|d)?\b", _repl_vnd, text, flags=re.IGNORECASE)

        def _repl_k(match: re.Match[str]) -> str:
            rules.append("CURRENCY_THOUSAND_K")
            return f"{self.number_to_vietnamese_words(int(match.group(1)))} nghìn đồng"

        text = re.sub(r"\b(\d{1,4})\s*k\b", _repl_k, text, flags=re.IGNORECASE)

        def _repl_pct(match: re.Match[str]) -> str:
            rules.append("DISCOUNT_PERCENT")
            prefix = "giảm " if match.group(1) else ""
            return f"{prefix}{self.number_to_vietnamese_words(int(match.group(2)))} phần trăm"

        return re.sub(r"(?<!\w)(-)?(\d{1,3})\s*%", _repl_pct, text)

    def _expand_size_tokens(self, text: str, rules: List[str]) -> str:
        def _repl(match: re.Match[str]) -> str:
            rules.append("APPAREL_SIZE")
            code = match.group(1).lower()
            return f"sai {self.SIZE_PHONETIC_MAP.get(code, code)}"

        return re.sub(
            r"\b(?:size|sz)\s*(xs|s|m|l|xl|2xl|xxl|3xl)\b",
            _repl,
            text,
            flags=re.IGNORECASE,
        )

    def _expand_loanwords(self, text: str, rules: List[str]) -> str:
        working = text
        for pattern, phonetic, rule_name in self.LOANWORD_LEXICON:
            if re.search(pattern, working, flags=re.IGNORECASE):
                working = re.sub(pattern, phonetic, working, flags=re.IGNORECASE)
                rules.append(rule_name)
        return working
