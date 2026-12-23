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
    """Chuan hoa so lon, khoang so, ngay thang, don vi nong san/OCOP va tu viet tat."""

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

    PER_UNIT_MAP: Dict[str, str] = {
        "thùng": "một thùng",
        "hộp": "một hộp",
        "túi": "một túi",
        "gói": "một gói",
        "lốc": "một lốc",
        "chai": "một chai",
        "lon": "một lon",
        "lọ": "một lọ",
        "hũ": "một hũ",
        "kg": "một ký",
        "ký": "một ký",
        "kí": "một ký",
        "chiếc": "một chiếc",
        "cái": "một cái",
        "áo": "một áo",
        "quả": "một quả",
        "trái": "một trái",
        "combo": "một com bô",
    }

    LOANWORD_LEXICON: Tuple[Tuple[str, str, str], ...] = (
        (r"\bflash\s*sale\b", "phờ lát sêu", "LOANWORD_FLASH_SALE"),
        (r"\bfreeship\b", "miễn phí vận chuyển", "LOANWORD_FREESHIP"),
        (r"\bfree\s*ship\b", "miễn phí vận chuyển", "LOANWORD_FREESHIP"),
        (r"\bfs\b", "miễn phí vận chuyển", "ABBR_FS"),
        (r"\bcod\b", "thanh toán khi nhận hàng", "ABBR_COD"),
        (r"\bship\b", "giao hàng", "LOANWORD_SHIP"),
        (r"\bvoucher\b", "vao chờ", "LOANWORD_VOUCHER"),
        (r"\bcombo\b", "com bô", "LOANWORD_COMBO"),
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
        (r"\bk0\b", "không", "ABBR_KO"),
        (r"\bkhum\b", "không", "ABBR_KHUM"),
        (r"\bđc\b", "được", "ABBR_DC"),
        (r"\bdc\b", "được", "ABBR_DC"),
        (r"\bmk\b", "mình", "ABBR_MK"),
        (r"\bny\b", "người yêu", "ABBR_NY"),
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
        right_stripped = right.rstrip("0") or "0"
        if len(right_stripped) == 1:
            right_words = cls.DIGIT_WORDS[int(right_stripped)]
        else:
            right_words = " ".join(cls.DIGIT_WORDS[int(ch)] for ch in right_stripped if ch.isdigit())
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
        if divisor == 1_000_000:
            thousands, rem = divmod(low, 1000)
            if thousands == 0:
                if rem < 10:
                    return f"{head} không nghìn không trăm lẻ {cls.DIGIT_WORDS[rem]}"
                if rem < 100:
                    return f"{head} không nghìn không trăm {cls._read_two_digits(rem)}"
                return f"{head} không nghìn {cls._read_three_digits(rem)}"
            if thousands < 100:
                th_str = (
                    f"không trăm {cls._read_two_digits(thousands)} nghìn"
                    if thousands >= 10
                    else f"không trăm lẻ {cls.DIGIT_WORDS[thousands]} nghìn"
                )
                if rem == 0:
                    return f"{head} {th_str}"
                if rem < 100:
                    rem_str = (
                        f"không trăm {cls._read_two_digits(rem)}"
                        if rem >= 10
                        else f"không trăm lẻ {cls.DIGIT_WORDS[rem]}"
                    )
                    return f"{head} {th_str} {rem_str}"
                return f"{head} {th_str} {cls._read_three_digits(rem)}"
        if low < 100 and divisor == 1000:
            return (
                f"{head} không trăm {cls._read_two_digits(low)}"
                if low >= 10
                else f"{head} không trăm lẻ {cls.DIGIT_WORDS[low]}"
            )
        return f"{head} {cls.number_to_vietnamese_words(low)}"

    def normalize_for_tts(self, text: str) -> NormalizationResult:
        """Chuan hoa chuoi van ban tieng Viet TMDT / OCOP de dua vao TTS."""
        t0 = time.perf_counter()
        applied_rules: List[str] = []
        working = (text or "").strip()

        working = self._expand_dates(working, applied_rules)
        working = self._expand_star_ratings_and_temperature(working, applied_rules)
        working = self._expand_ranges(working, applied_rules)
        working = self._expand_currency_and_discount(working, applied_rules)
        working = self._expand_measurements(working, applied_rules)
        working = self._expand_per_unit_slashes(working, applied_rules)
        working = self._expand_size_tokens(working, applied_rules)
        working = self._expand_loanwords(working, applied_rules)
        working = self._expand_word_slashes(working, applied_rules)
        working = self._expand_standalone_numbers(working, applied_rules)
        working = re.sub(r"\s+([,.;:!?])", r"\1", working)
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
        def _repl_dmy(match: re.Match[str]) -> str:
            day, month, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
            if not (1 <= day <= 31 and 1 <= month <= 12):
                return match.group(0)
            rules.append("DATE_DMY")
            return (
                f"ngày {self.number_to_vietnamese_words(day)} "
                f"tháng {self.number_to_vietnamese_words(month)} "
                f"năm {self.number_to_vietnamese_words(year)}"
            )

        text = re.sub(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", _repl_dmy, text)

        def _repl_iso(match: re.Match[str]) -> str:
            year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
            if not (1 <= day <= 31 and 1 <= month <= 12):
                return match.group(0)
            rules.append("DATE_ISO")
            return (
                f"ngày {self.number_to_vietnamese_words(day)} "
                f"tháng {self.number_to_vietnamese_words(month)} "
                f"năm {self.number_to_vietnamese_words(year)}"
            )

        return re.sub(r"\b(20\d{2})-(\d{2})-(\d{2})\b", _repl_iso, text)

    def _expand_star_ratings_and_temperature(self, text: str, rules: List[str]) -> str:
        def _repl_star(match: re.Match[str]) -> str:
            rules.append("STAR_RATING")
            return f"{self.number_to_vietnamese_words(int(match.group(1)))} sao"

        text = re.sub(r"\b([1-5])\s*\*(?!\w)", _repl_star, text)

        def _repl_temp_range(match: re.Match[str]) -> str:
            rules.append("TEMPERATURE_CELSIUS_RANGE")
            low = self.number_to_vietnamese_words(int(match.group(1)))
            high = self.number_to_vietnamese_words(int(match.group(2)))
            return f"{low} đến {high} độ xê"

        text = re.sub(
            r"\b(\d{1,2})\s*[-–]\s*(\d{1,2})\s*(?:°\s*c|độ\s*c)\b",
            _repl_temp_range,
            text,
            flags=re.IGNORECASE,
        )

        def _repl_temp(match: re.Match[str]) -> str:
            rules.append("TEMPERATURE_CELSIUS")
            return f"{self.number_to_vietnamese_words(int(match.group(1)))} độ xê"

        return re.sub(
            r"\b(\d{1,2})\s*(?:°\s*c|độ\s*c)\b",
            _repl_temp,
            text,
            flags=re.IGNORECASE,
        )

    def _expand_ranges(self, text: str, rules: List[str]) -> str:
        """Mo rong khoang so nhu '48-78kg', '149k-199k', '10-14 ngày', '4-5 quả'."""
        def _repl_price_k_range(match: re.Match[str]) -> str:
            rules.append("RANGE_PRICE_K")
            low = self.number_to_vietnamese_words(int(match.group(1)))
            high = self.number_to_vietnamese_words(int(match.group(2)))
            return f"{low} đến {high} nghìn đồng"

        text = re.sub(
            r"\b(\d{1,4})\s*k\s*[-–]\s*(\d{1,4})\s*k\b",
            _repl_price_k_range,
            text,
            flags=re.IGNORECASE,
        )

        def _repl_weight_range(match: re.Match[str]) -> str:
            rules.append("RANGE_WEIGHT_KG")
            low = self.decimal_to_vietnamese_words(match.group(1))
            high = self.decimal_to_vietnamese_words(match.group(2))
            return f"{low} đến {high} ký"

        text = re.sub(
            r"\b(\d{1,3}(?:[.,]\d)?)\s*[-–]\s*(\d{1,3}(?:[.,]\d)?)\s*(?:kg|kí|kilo)\b",
            _repl_weight_range,
            text,
            flags=re.IGNORECASE,
        )

        def _repl_generic_range(match: re.Match[str]) -> str:
            rules.append("RANGE_NUMERIC")
            low = self.number_to_vietnamese_words(int(match.group(1)))
            high = self.number_to_vietnamese_words(int(match.group(2)))
            return f"{low} đến {high}"

        return re.sub(r"\b(\d{1,4})\s*[-–]\s*(\d{1,4})\b", _repl_generic_range, text)

    def _expand_measurements(self, text: str, rules: List[str]) -> str:
        def _repl_height_two(match: re.Match[str]) -> str:
            rules.append("METRIC_HEIGHT_M_CM")
            meters = self.number_to_vietnamese_words(int(match.group(1)))
            cm_raw = match.group(2)
            cm_val = int(cm_raw)
            if cm_val == 0:
                return f"{meters} mét"
            if cm_raw.startswith("0"):
                return f"{meters} mét lẻ {self.DIGIT_WORDS[cm_val]}"
            return f"{meters} mét {self.number_to_vietnamese_words(cm_val)}"

        text = re.sub(r"\b([12])\s*m\s*(\d{2})\b", _repl_height_two, text, flags=re.IGNORECASE)

        def _repl_height_one(match: re.Match[str]) -> str:
            rules.append("METRIC_HEIGHT_M_DEC")
            meters = self.number_to_vietnamese_words(int(match.group(1)))
            dec_val = int(match.group(2)) * 10
            if dec_val == 0:
                return f"{meters} mét"
            return f"{meters} mét {self.number_to_vietnamese_words(dec_val)}"

        text = re.sub(r"\b([12])\s*m\s*([1-9])\b", _repl_height_one, text, flags=re.IGNORECASE)

        def _repl_cm(match: re.Match[str]) -> str:
            rules.append("METRIC_HEIGHT_CM")
            return f"{self.number_to_vietnamese_words(int(match.group(1)))} xen ti mét"

        text = re.sub(r"\b(\d{2,3})\s*cm\b", _repl_cm, text, flags=re.IGNORECASE)

        def _repl_kg(match: re.Match[str]) -> str:
            rules.append("METRIC_WEIGHT_KG")
            return f"{self.decimal_to_vietnamese_words(match.group(1))} ký"

        text = re.sub(r"\b(\d{1,3}(?:[.,]\d)?)\s*(?:kg|kí|kilo)\b", _repl_kg, text, flags=re.IGNORECASE)

        def _repl_gram(match: re.Match[str]) -> str:
            rules.append("METRIC_WEIGHT_GRAM")
            return f"{self.decimal_to_vietnamese_words(match.group(1))} gam"

        text = re.sub(r"\b(\d{1,4}(?:[.,]\d)?)\s*(?:gr|gram|g)\b", _repl_gram, text, flags=re.IGNORECASE)

        def _repl_ml(match: re.Match[str]) -> str:
            rules.append("METRIC_VOLUME_ML")
            return f"{self.number_to_vietnamese_words(int(match.group(1)))} mi li lít"

        text = re.sub(r"\b(\d{1,4})\s*ml\b", _repl_ml, text, flags=re.IGNORECASE)

        def _repl_liter(match: re.Match[str]) -> str:
            rules.append("METRIC_VOLUME_LITER")
            return f"{self.decimal_to_vietnamese_words(match.group(1))} lít"

        return re.sub(r"\b(\d{1,3}(?:[.,]\d)?)\s*(?:lít|lit)\b", _repl_liter, text, flags=re.IGNORECASE)

    def _expand_per_unit_slashes(self, text: str, rules: List[str]) -> str:
        """Chuan hoa ky hieu '/thùng', '/hộp', '/kg' thanh ' một thùng', ' một hộp', ' một ký'."""
        units_pattern = "|".join(sorted((re.escape(k) for k in self.PER_UNIT_MAP), key=len, reverse=True))

        def _repl(match: re.Match[str]) -> str:
            unit_key = match.group(1).lower()
            spoken = self.PER_UNIT_MAP.get(unit_key)
            if not spoken:
                return match.group(0)
            rules.append("PER_UNIT_SLASH")
            return f" {spoken}"

        return re.sub(rf"\s*/\s*({units_pattern})\b", _repl, text, flags=re.IGNORECASE)

    def _expand_currency_and_discount(self, text: str, rules: List[str]) -> str:
        def _repl_million_dec(match: re.Match[str]) -> str:
            rules.append("CURRENCY_MILLION_DECIMAL")
            return f"{self.decimal_to_vietnamese_words(match.group(1))} triệu đồng"

        text = re.sub(r"\b(\d+[.,]\d+)\s*tr(?:iệu)?\b", _repl_million_dec, text, flags=re.IGNORECASE)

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

        text = re.sub(r"\b(\d{1,3}(?:[.,]\d{3})+)\s*(?:đ|vnđ|vnd|d)?\b", _repl_vnd, text, flags=re.IGNORECASE)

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
        def _repl_slash_list(match: re.Match[str]) -> str:
            rules.append("APPAREL_SIZE_LIST")
            prefix_present = bool(match.group(1))
            parts = [p.strip().lower() for p in match.group(2).split("/")]
            spoken = ", ".join(self.SIZE_PHONETIC_MAP.get(p, p) for p in parts)
            return f"sai {spoken}" if prefix_present else spoken

        text = re.sub(
            r"\b(size\s+|sz\s+)?((?:xs|s|m|l|xl|2xl|xxl|3xl)(?:\s*/\s*(?:xs|s|m|l|xl|2xl|xxl|3xl))+)\b",
            _repl_slash_list,
            text,
            flags=re.IGNORECASE,
        )

        def _repl_comma_list(match: re.Match[str]) -> str:
            rules.append("APPAREL_SIZE_COMMA_LIST")
            lead = match.group(1)
            parts = [p.strip().lower() for p in match.group(2).split(",")]
            spoken = ", ".join(self.SIZE_PHONETIC_MAP.get(p, p) for p in parts)
            if lead.lower().strip() in ("size", "sz"):
                return f"sai {spoken}"
            return f"{lead} {spoken}"

        text = re.sub(
            r"\b(gồm|size|sz)\s+((?:xs|s|m|l|xl|2xl|xxl|3xl)(?:\s*,\s*(?:xs|s|m|l|xl|2xl|xxl|3xl))+)\b",
            _repl_comma_list,
            text,
            flags=re.IGNORECASE,
        )

        def _repl(match: re.Match[str]) -> str:
            rules.append("APPAREL_SIZE")
            code = match.group(1).lower()
            return f"sai {self.SIZE_PHONETIC_MAP.get(code, code)}"

        text = re.sub(
            r"\b(?:size|sz)\s*(xs|s|m|l|xl|2xl|xxl|3xl)\b",
            _repl,
            text,
            flags=re.IGNORECASE,
        )

        def _repl_standalone_multi_char_size(match: re.Match[str]) -> str:
            rules.append("APPAREL_SIZE_CODE")
            code = match.group(1).lower()
            return self.SIZE_PHONETIC_MAP.get(code, code)

        return re.sub(
            r"\b(2xl|3xl|xxl|xl|xs)\b",
            _repl_standalone_multi_char_size,
            text,
            flags=re.IGNORECASE,
        )

    def _expand_word_slashes(self, text: str, rules: List[str]) -> str:
        """Chuan hoa 'anh/chị', 'đổi/trả' thanh 'anh chị', 'đổi trả' cho TTS."""
        if "/" not in text:
            return text
        updated = re.sub(r"([^\W\d_]+)\s*/\s*([^\W\d_]+)", r"\1 \2", text, flags=re.UNICODE)
        if updated != text:
            rules.append("WORD_SLASH_JOIN")
        return updated

    def _expand_loanwords(self, text: str, rules: List[str]) -> str:
        working = text
        for pattern, phonetic, rule_name in self.LOANWORD_LEXICON:
            if re.search(pattern, working, flags=re.IGNORECASE):
                working = re.sub(pattern, phonetic, working, flags=re.IGNORECASE)
                rules.append(rule_name)
        return working

    def _expand_standalone_numbers(self, text: str, rules: List[str]) -> str:
        """Chuan hoa cac so nguyen/so thap phan con sot lai (vi du: '4 sao', '7 ngày', '1,5')."""
        def _repl_dec(match: re.Match[str]) -> str:
            rules.append("STANDALONE_DECIMAL")
            return self.decimal_to_vietnamese_words(match.group(1))

        text = re.sub(r"\b(\d{1,3},\d{1,2})\b", _repl_dec, text)

        def _repl_int(match: re.Match[str]) -> str:
            val = int(match.group(1))
            if val > 999_999_999:
                return match.group(0)
            rules.append("STANDALONE_INTEGER")
            return self.number_to_vietnamese_words(val)

        return re.sub(r"\b(\d{1,9})\b", _repl_int, text)
