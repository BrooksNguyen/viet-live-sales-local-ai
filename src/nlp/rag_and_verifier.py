#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Structured RAG, phan tich y dinh va SchemaDrivenFactSlotVerifier da mien."""

from __future__ import annotations

import re
import time
from datetime import date
from typing import Iterable, List, Optional, Tuple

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
    "khách sạn",
    "đặt phòng",
    "vay tiền",
    "bảo hiểm",
)

CERT_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"\bocop\s*([1-5])\s*sao\b", "OCOP"),
    (r"\bvietgap\b", "VIETGAP"),
    (r"\bglobalgap\b", "GLOBALGAP"),
    (r"\borganic\b", "ORGANIC"),
)


class VietnameseCommentAnalyzer:
    """Trich xuat y dinh, chieu cao, can nang va chon san pham phu hop."""

    @staticmethod
    def analyze(comment_text: str, domain_config: DomainConfig) -> CommentEvent:
        """Phan tich binh luan dau vao."""
        text_lower = (comment_text or "").lower()
        height_match = re.search(r"\b1\s*m\s*(\d{2})\b", text_lower)
        height_cm = float(100 + int(height_match.group(1))) if height_match else None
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
        if any(tok in text_lower for tok in ("ocop", "vietgap", "chứng nhận", "nguồn gốc")):
            return "ASK_ORIGIN_CERT"
        if any(tok in text_lower for tok in ("bảo quản", "hạn sử dụng", "đổi trả", "xù lông")):
            return "ASK_STORAGE_POLICY"
        if any(tok in text_lower for tok in ("giá", "bn", "bao nhiêu", "giảm", "sale")):
            return "ASK_PRICE"
        return "GENERAL_PRODUCT"


class SchemaDrivenFactSlotVerifier:
    """Khoa su that truoc khi sinh & hau kiem da mien (gia, size, chung nhan, han hieu luc)."""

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
            return (
                f"Dạ bảng size chuẩn {slots.product_name} gồm M, L, XL (48-78kg). "
                f"Với {weight_str}, anh/chị nhắn tin để nhân viên tư vấn riêng và giữ giá {slots.sale_price_k} ạ."
            )
        return SchemaDrivenFactSlotVerifier._compose_valid_reply(event, product, slots)

    @classmethod
    def verify_and_repair(
        cls,
        candidate_text: str,
        slots: LockedFactSlots,
        fallback_text: str,
    ) -> VerificationResult:
        """Kiem tra & sua sai lech gia, size, chung nhan va du lieu het han."""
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
        repaired, force_fallback = cls._check_sizes(repaired, slots, violations)
        if force_fallback:
            return cls._make_result(fallback_text, True, True, violations, t0)

        cert_bad = cls._check_certifications(repaired, slots.certifications, violations)
        if cert_bad:
            return cls._make_result(fallback_text, True, False, violations, t0)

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
            or re.search(r"\b\d{1,3}(?:[.,]\d{3})+\s*(?:đ|vnđ|d)?\b", text, flags=re.IGNORECASE)
        )

    @staticmethod
    def _check_prices(text: str, slots: LockedFactSlots, violations: List[str]) -> str:
        allowed_k = {slots.sale_price_k.lower(), slots.original_price_k.lower()}
        updated = text
        for tok in re.findall(r"\b(\d{1,4})k\b", updated, flags=re.IGNORECASE):
            if f"{tok}k".lower() not in allowed_k:
                violations.append(f"PRICE_MISMATCH:{tok}k->{slots.sale_price_k}")
                updated = re.sub(rf"\b{re.escape(tok)}k\b", slots.sale_price_k, updated, flags=re.IGNORECASE)
        return updated

    @staticmethod
    def _check_sizes(text: str, slots: LockedFactSlots, violations: List[str]) -> Tuple[str, bool]:
        if slots.out_of_range_size:
            if re.search(r"\b(?:chọn ngay|mặc vừa|lấy)\s+(?:size|sz)\s*(?:xs|s|m|l|xl|2xl)\b", text, re.IGNORECASE):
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
                phrase = match.group(0).lower()
                if label == "OCOP":
                    if phrase not in allowed_norm and f"ocop {match.group(1)} sao" not in allowed_norm:
                        violations.append(f"CERT_HALLUCINATION:{match.group(0)}")
                        return True
                elif label.lower() not in allowed_norm:
                    violations.append(f"CERT_HALLUCINATION:{match.group(0)}")
                    return True
        return False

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
