#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Structured RAG, phan tich y dinh va SchemaDrivenFactSlotVerifier da mien."""

from __future__ import annotations

import re
import time
from datetime import date
from typing import Iterable, List, Optional, Set, Tuple

from src.domain.schemas import (
    CommentEvent,
    DomainConfig,
    LockedFactSlots,
    ProductRecord,
    VerificationResult,
)


OUT_OF_SCOPE_KEYWORDS: Tuple[str, ...] = (
    "tour",
    "vé máy bay",
    "vé tham quan",
    "khách sạn",
    "đặt phòng",
    "vay tiền",
    "bảo hiểm",
)

CERT_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"\bocop\s*([1-5])\s*(?:sao|\*)\b", "OCOP"),
    (r"\bvietgap\b", "VIETGAP"),
    (r"\bglobalgap\b", "GLOBALGAP"),
    (r"\borganic\b", "ORGANIC"),
)


class VietnameseCommentAnalyzer:
    """Trich xuat y dinh, chieu cao, can nang va chon san pham phu hop."""

    @staticmethod
    def analyze(comment_text: str, domain_config: DomainConfig) -> CommentEvent:
        """Phan tich binh luan dau vao (ho tro 1m70, 1m7, 170cm, 65kg, 65,5kg)."""
        text_lower = (comment_text or "").lower()
        height_cm = VietnameseCommentAnalyzer._extract_height_cm(text_lower)
        weight_match = re.search(r"\b(\d{2,3}(?:[.,]\d)?)\s*(?:kg|kí|kilo)\b", text_lower)
        weight_kg = float(weight_match.group(1).replace(",", ".")) if weight_match else None
        out_of_scope = any(kw in text_lower for kw in OUT_OF_SCOPE_KEYWORDS)

        intent = VietnameseCommentAnalyzer._detect_intent(text_lower, weight_kg, height_cm, out_of_scope)
        return CommentEvent(
            comment_text=comment_text,
            domain_id=domain_config.domain_id,
            intent=intent,
            extracted_weight_kg=weight_kg,
            extracted_height_cm=height_cm,
            out_of_scope=out_of_scope,
        )

    @staticmethod
    def _extract_height_cm(text_lower: str) -> Optional[float]:
        m_two = re.search(r"\b([12])\s*m\s*(\d{2})\b", text_lower)
        if m_two:
            return float(int(m_two.group(1)) * 100 + int(m_two.group(2)))
        m_one = re.search(r"\b([12])\s*m\s*([1-9])\b", text_lower)
        if m_one:
            return float(int(m_one.group(1)) * 100 + int(m_one.group(2)) * 10)
        m_cm = re.search(r"\b(1[4-9]\d|20\d)\s*cm\b", text_lower)
        if m_cm:
            return float(int(m_cm.group(1)))
        return None

    @staticmethod
    def select_product(
        comment_text: str,
        products: List[ProductRecord],
        default_product_id: str,
    ) -> ProductRecord:
        """Chon san pham khop nhieu tu khoa nhat trong knowledge base."""
        text_lower = (comment_text or "").lower()
        best_product: Optional[ProductRecord] = None
        best_score = 0

        for product in products:
            score = sum(len(kw) for kw in product.keywords if kw in text_lower)
            if product.name.lower() in text_lower:
                score += len(product.name)
            if score > best_score:
                best_score = score
                best_product = product

        if best_product is not None:
            return best_product
        for product in products:
            if product.product_id == default_product_id:
                return product
        return products[0]

    @staticmethod
    def _detect_intent(
        text_lower: str,
        weight_kg: Optional[float],
        height_cm: Optional[float],
        out_of_scope: bool,
    ) -> str:
        if out_of_scope:
            return "OUT_OF_SCOPE"
        if weight_kg is not None or height_cm is not None or "size" in text_lower or "sz" in text_lower:
            return "ASK_SIZE"
        if any(tok in text_lower for tok in ("ocop", "vietgap", "globalgap", "chứng nhận", "nguồn gốc", "xuất xứ")):
            return "ASK_ORIGIN_CERT"
        if any(tok in text_lower for tok in ("bảo quản", "hạn sử dụng", "đổi trả", "xù lông", "co rút", "kết tinh", "giặt")):
            return "ASK_STORAGE_POLICY"
        if any(tok in text_lower for tok in ("giá", "bn", "bao nhiêu", "giảm", "sale", "khuyến mãi", "freeship", "fs")):
            return "ASK_PRICE"
        return "GENERAL_PRODUCT"


class SchemaDrivenFactSlotVerifier:
    """Khoa su that truoc khi sinh & hau kiem da mien (gia, % giam, size, quy cach, chung nhan, han hieu luc)."""

    @staticmethod
    def lock_facts(
        event: CommentEvent,
        product: ProductRecord,
        reference_date: Optional[date] = None,
    ) -> LockedFactSlots:
        """Tinh toan tat dinh cac rang buoc tu ProductRecord."""
        today = reference_date or date.today()
        is_expired = SchemaDrivenFactSlotVerifier._is_date_expired(product.valid_until, today)

        matched_size: Optional[str] = None
        out_of_range = False
        if product.size_rules and (event.extracted_weight_kg is not None or event.extracted_height_cm is not None):
            rule = product.find_matching_size(event.extracted_weight_kg, event.extracted_height_cm)
            if rule:
                matched_size = rule.size
            else:
                out_of_range = True

        missing_fields = [
            name
            for name, val in (
                ("origin", product.origin),
                ("packaging", product.packaging),
                ("valid_until", product.valid_until),
            )
            if not val
        ]

        return LockedFactSlots(
            domain_id=product.domain,
            product_id=product.product_id,
            product_name=product.name,
            original_price_vnd=product.original_price_vnd,
            sale_price_vnd=product.sale_price_vnd,
            discount_percent=product.discount_percent,
            unit=product.unit,
            packaging=product.packaging,
            origin=product.origin,
            certifications=list(product.certifications),
            storage_guide=product.storage_guide,
            policy=product.policy,
            updated_at=product.updated_at,
            valid_until=product.valid_until,
            matched_size=matched_size,
            out_of_range_size=out_of_range,
            is_expired=is_expired,
            is_out_of_scope=event.out_of_scope,
            missing_fields=missing_fields,
        )

    @staticmethod
    def build_grounded_reply(event: CommentEvent, product: ProductRecord, slots: LockedFactSlots) -> str:
        """Sinh cau tra loi tat dinh bam 100% LockedFactSlots (dung lam baseline & fallback)."""
        if slots.is_out_of_scope:
            return (
                "Dạ hiện hệ thống chỉ hỗ trợ tư vấn sản phẩm trong danh mục đang mở bán. "
                "Anh/chị nhắn tin để nhân viên phụ trách hỗ trợ đúng nhu cầu ạ."
            )
        if slots.is_expired:
            return (
                f"Dạ thông tin giá hiện tại của {slots.product_name} đã hết hạn cập nhật. "
                "Anh/chị nhắn tin để nhân viên xác nhận giá mới nhất ạ."
            )
        if slots.out_of_range_size:
            weight_str = f"{int(event.extracted_weight_kg)}kg" if event.extracted_weight_kg else "số đo hiện tại"
            if product.size_rules:
                sz_names = ", ".join(r.size for r in product.size_rules)
                min_w = int(min(r.min_weight_kg for r in product.size_rules))
                max_w = int(max(r.max_weight_kg for r in product.size_rules))
                bounds_str = f"{sz_names} ({min_w}-{max_w}kg)"
            else:
                bounds_str = "tiêu chuẩn"
            return (
                f"Dạ bảng size chuẩn {slots.product_name} gồm {bounds_str}. "
                f"Với {weight_str}, anh/chị nhắn tin để nhân viên tư vấn riêng và giữ giá {slots.sale_price_k} ạ."
            )
        return SchemaDrivenFactSlotVerifier._compose_valid_reply(event, product, slots)

    @classmethod
    def verify_and_repair(
        cls,
        candidate_text: str,
        slots: LockedFactSlots,
        fallback_text: str,
        max_words: int = 48,
    ) -> VerificationResult:
        """Kiem tra & sua sai lech gia, % giam, size, quy cach, chung nhan va du lieu het han."""
        t0 = time.perf_counter()
        repaired = (candidate_text or "").strip()
        if not repaired:
            return cls._make_result(fallback_text, True, True, ["EMPTY_OUTPUT"], t0)

        if slots.is_out_of_scope:
            if cls._contains_price_claim(repaired):
                return cls._make_result(fallback_text, True, True, ["OUT_OF_SCOPE_PRICE_HALLUCINATION"], t0)
            return cls._make_result(repaired, False, True, [], t0)

        if slots.is_expired:
            if cls._contains_price_claim(repaired):
                return cls._make_result(fallback_text, True, True, ["EXPIRED_DATA_PRICE_CLAIM"], t0)
            return cls._make_result(repaired, False, True, [], t0)

        violations: List[str] = []
        repaired = cls._check_prices(repaired, slots, violations)
        repaired = cls._check_discounts(repaired, slots, violations)
        repaired, force_fallback = cls._check_sizes(repaired, slots, violations)
        if force_fallback:
            return cls._make_result(fallback_text, True, True, violations, t0)

        cert_bad = cls._check_certifications(repaired, slots.certifications, violations)
        if cert_bad:
            return cls._make_result(fallback_text, True, False, violations, t0)

        pkg_bad = cls._check_packaging_units(repaired, slots, violations)
        if pkg_bad:
            return cls._make_result(fallback_text, True, False, violations, t0)

        repaired = cls._enforce_word_budget(repaired, max_words, violations)
        return cls._make_result(repaired, bool(violations), slots.requires_safe_refusal, violations, t0)

    @staticmethod
    def _compose_valid_reply(event: CommentEvent, product: ProductRecord, slots: LockedFactSlots) -> str:
        if slots.matched_size:
            return (
                f"Dạ mẫu {slots.product_name} mình chọn size {slots.matched_size} là vừa vặn ạ. "
                f"Sản phẩm đang giảm -{slots.discount_percent}% còn {slots.sale_price_k} ạ."
            )
        if event.intent == "ASK_ORIGIN_CERT":
            certs = ", ".join(slots.certifications) if slots.certifications else "chưa ghi nhận chứng nhận riêng"
            return (
                f"Dạ {slots.product_name} có nguồn gốc {slots.origin}, chứng nhận: {certs}. "
                f"Quy cách {slots.packaging}, giá tham khảo {slots.sale_price_k} ạ."
            )
        if event.intent == "ASK_STORAGE_POLICY":
            faq_hit = next((ans for key, ans in product.faq.items() if key in event.comment_text.lower()), "")
            extra = f" {faq_hit}" if faq_hit else ""
            return f"Dạ hướng dẫn bảo quản {slots.product_name}: {slots.storage_guide}.{extra}"
        return (
            f"Dạ {slots.product_name} ({slots.packaging}) có giá tham khảo {slots.sale_price_k}. "
            "Anh/chị nhắn tin nếu cần tư vấn thêm ạ."
        )

    @staticmethod
    def _is_date_expired(valid_until: str, reference_date: date) -> bool:
        if not valid_until:
            return True
        try:
            expiry = date.fromisoformat(valid_until.strip())
        except ValueError:
            return True
        return expiry < reference_date

    @staticmethod
    def _contains_price_claim(text: str) -> bool:
        return bool(
            re.search(r"\b\d{1,4}\s*k\b", text, flags=re.IGNORECASE)
            or re.search(r"\b\d{1,3}(?:[.,]\d{3})+\s*(?:đ|vnđ|vnd|d|đồng)?\b", text, flags=re.IGNORECASE)
            or re.search(r"\b\d+(?:[.,]\d+)?\s*tr(?:iệu)?\s*\d?\b", text, flags=re.IGNORECASE)
        )

    @staticmethod
    def _check_prices(text: str, slots: LockedFactSlots, violations: List[str]) -> str:
        allowed_k = {slots.sale_price_k.lower(), slots.original_price_k.lower()}
        allowed_vnd = {slots.sale_price_vnd, slots.original_price_vnd}
        updated = text

        # 1) Check '...k' tokens (e.g., 99k -> 149k)
        for match in list(re.finditer(r"\b(\d{1,4})\s*k\b", updated, flags=re.IGNORECASE)):
            tok_num = match.group(1)
            if f"{tok_num}k".lower() not in allowed_k:
                violations.append(f"PRICE_MISMATCH:{tok_num}k->{slots.sale_price_k}")
                updated = re.sub(rf"\b{re.escape(tok_num)}\s*k\b", slots.sale_price_k, updated, flags=re.IGNORECASE)

        # 2) Check full VND prices (e.g., 99.000đ, 199,000 vnđ)
        def _repl_full_vnd(match: re.Match[str]) -> str:
            raw_digits = match.group(1).replace(".", "").replace(",", "")
            val = int(raw_digits)
            if val in allowed_vnd:
                return match.group(0)
            violations.append(f"PRICE_VND_MISMATCH:{match.group(0).strip()}->{slots.sale_price_k}")
            return slots.sale_price_k

        updated = re.sub(
            r"\b(\d{1,3}(?:[.,]\d{3})+)\s*(?:đ|vnđ|vnd|d|đồng)?\b",
            _repl_full_vnd,
            updated,
            flags=re.IGNORECASE,
        )

        # 3) Check million shorthand (e.g., 1,2tr, 1tr2, 2 triệu)
        def _repl_million(match: re.Match[str]) -> str:
            raw = match.group(0)
            num_part = match.group(1).replace(",", ".")
            tail_digit = match.group(2)
            val_vnd = int(round(float(num_part) * 1_000_000))
            if tail_digit:
                val_vnd += int(tail_digit) * 100_000
            if val_vnd in allowed_vnd:
                return raw
            violations.append(f"PRICE_MILLION_MISMATCH:{raw.strip()}->{slots.sale_price_k}")
            return slots.sale_price_k

        return re.sub(
            r"\b(\d+(?:[.,]\d+)?)\s*tr(?:iệu)?\s*(\d)?\b",
            _repl_million,
            updated,
            flags=re.IGNORECASE,
        )

    @staticmethod
    def _check_discounts(text: str, slots: LockedFactSlots, violations: List[str]) -> str:
        """Kiem tra va sua phan tram giam gia (vi du: -70% -> -43%)."""
        def _repl_pct(match: re.Match[str]) -> str:
            sign = match.group(1) or ""
            claimed = int(match.group(2))
            if claimed == slots.discount_percent:
                return match.group(0)
            # Chi bat cac phan tram nam trong ngu canh giam gia / khuyen mai
            violations.append(f"DISCOUNT_MISMATCH:{claimed}%->{slots.discount_percent}%")
            return f"{sign}{slots.discount_percent}%"

        # Avoid modifying material composition like 'Spandex 3%' by matching '-XX%' or 'giảm XX%' / 'sale XX%'
        updated = re.sub(r"(?<!\w)(-)(\d{1,3})\s*%", _repl_pct, text)

        def _repl_word_pct(match: re.Match[str]) -> str:
            kw = match.group(1)
            claimed = int(match.group(2))
            if claimed == slots.discount_percent:
                return match.group(0)
            violations.append(f"DISCOUNT_MISMATCH:{claimed}%->{slots.discount_percent}%")
            return f"{kw} {slots.discount_percent}%"

        return re.sub(r"\b(giảm|sale|ưu đãi)\s+(\d{1,3})\s*%", _repl_word_pct, updated, flags=re.IGNORECASE)

    @staticmethod
    def _check_sizes(text: str, slots: LockedFactSlots, violations: List[str]) -> Tuple[str, bool]:
        if slots.out_of_range_size:
            if re.search(
                r"\b(?:chọn ngay|chọn|mặc vừa|lấy ngay|lấy)\s+(?:size|sz)\s*(?:xs|s|m|l|xl|2xl|xxl|3xl)\b",
                text,
                re.IGNORECASE,
            ):
                violations.append("OUT_OF_RANGE_SIZE_CLAIM")
                return text, True
            return text, False

        if not slots.matched_size:
            return text, False

        updated = text
        for sz in re.findall(r"\b(?:size|sz)\s*(xs|s|m|l|xl|2xl|xxl|3xl)\b", updated, flags=re.IGNORECASE):
            if sz.upper() != slots.matched_size.upper():
                violations.append(f"SIZE_MISMATCH:{sz.upper()}->{slots.matched_size}")
                updated = re.sub(
                    rf"\b(?:size|sz)\s*{re.escape(sz)}\b",
                    f"size {slots.matched_size}",
                    updated,
                    flags=re.IGNORECASE,
                )
        return updated, False

    @staticmethod
    def _check_certifications(
        text: str,
        allowed_certs: Iterable[str],
        violations: List[str],
    ) -> bool:
        allowed_norm = " ".join(c.lower() for c in allowed_certs)
        for pattern, label in CERT_PATTERNS:
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                if label == "OCOP":
                    star = match.group(1)
                    if f"ocop {star} sao" not in allowed_norm:
                        violations.append(f"CERT_HALLUCINATION:{match.group(0)}")
                        return True
                elif label.lower() not in allowed_norm:
                    violations.append(f"CERT_HALLUCINATION:{match.group(0)}")
                    return True
        return False

    @staticmethod
    def _check_packaging_units(
        text: str,
        slots: LockedFactSlots,
        violations: List[str],
    ) -> bool:
        """Chan bia quy cach dong goi nong san/OCOP (vi du: Hop 500g nhung bia Hop 1kg)."""
        if slots.domain_id != "dongnai_ocop":
            return False
        pkg_units: Set[str] = {
            m.group(0).lower().replace(" ", "")
            for m in re.finditer(r"\b\d+(?:[.,]\d+)?\s*(?:kg|g|gr|gram|ml|lít|lit)\b", slots.packaging, re.IGNORECASE)
        }
        if not pkg_units:
            return False

        for match in re.finditer(
            r"\b(?:hộp|thùng|túi|chai|lốc|gói)\s+(?:zip\s+|thủy tinh\s+|bạc\s+)?(\d+(?:[.,]\d+)?\s*(?:kg|g|gr|gram|ml|lít|lit))\b",
            text,
            re.IGNORECASE,
        ):
            claimed_unit = match.group(1).lower().replace(" ", "").replace("gr", "g").replace("gram", "g")
            normalized_allowed = {u.replace("gr", "g").replace("gram", "g") for u in pkg_units}
            if claimed_unit not in normalized_allowed:
                violations.append(f"PACKAGING_MISMATCH:{match.group(1)}!={slots.packaging}")
                return True
        return False

    @staticmethod
    def _enforce_word_budget(text: str, max_words: int, violations: List[str]) -> str:
        words = text.split()
        if max_words <= 0 or len(words) <= max_words:
            return text
        violations.append(f"WORD_BUDGET_TRIMMED:{len(words)}->{max_words}")
        trimmed = " ".join(words[:max_words]).rstrip(",;:")
        if not trimmed.endswith((".", "!", "?")):
            trimmed += " ạ."
        return trimmed

    @staticmethod
    def _make_result(
        text: str,
        was_repaired: bool,
        safe_refusal: bool,
        violations: List[str],
        t0: float,
    ) -> VerificationResult:
        return VerificationResult(
            verified_text=text,
            was_repaired=was_repaired,
            safe_refusal_triggered=safe_refusal,
            violations=violations,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
