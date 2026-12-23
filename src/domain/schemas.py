#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dataclasses va bo nap cau hinh JSON/YAML an toan cho Local AI v2."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class SizeRule:
    """Quy tac anh xa chieu cao / can nang sang size quan ao."""

    size: str
    min_weight_kg: float
    max_weight_kg: float
    min_height_cm: float = 0.0
    max_height_cm: float = 300.0

    def matches(self, weight_kg: Optional[float], height_cm: Optional[float]) -> bool:
        """Kiem tra so do co nam trong pham vi size nay khong."""
        if weight_kg is not None and not (self.min_weight_kg <= weight_kg <= self.max_weight_kg):
            return False
        if height_cm is not None and not (self.min_height_cm <= height_cm <= self.max_height_cm):
            return False
        return weight_kg is not None or height_cm is not None


@dataclass
class ProductRecord:
    """Ho so san pham da mien (Thoi trang & OCOP Dong Nai)."""

    product_id: str
    domain: str
    name: str
    keywords: List[str]
    original_price_vnd: int
    sale_price_vnd: int
    discount_percent: int
    unit: str
    packaging: str
    origin: str
    certifications: List[str]
    material: str
    storage_guide: str
    policy: str
    updated_at: str
    valid_until: str
    is_sample_data: bool = True
    size_rules: List[SizeRule] = field(default_factory=list)
    faq: Dict[str, str] = field(default_factory=dict)

    @property
    def sale_price_k(self) -> str:
        """Gia khuyen mai dang rut gon '...k'."""
        return f"{self.sale_price_vnd // 1000}k"

    @property
    def original_price_k(self) -> str:
        """Gia goc dang rut gon '...k'."""
        return f"{self.original_price_vnd // 1000}k"

    def find_matching_size(
        self,
        weight_kg: Optional[float],
        height_cm: Optional[float],
    ) -> Optional[SizeRule]:
        """Tra bang size chuan cho san pham thoi trang."""
        if not self.size_rules:
            return None
        for rule in self.size_rules:
            if rule.matches(weight_kg, height_cm):
                return rule
        return None


@dataclass(frozen=True)
class DomainConfig:
    """Cau hinh mot mien kich ban (fashion / dongnai_ocop)."""

    domain_id: str
    display_name: str
    assistant_name: str
    knowledge_base_path: str
    default_product_id: str
    handoff_message: str
    max_reply_words: int = 32


@dataclass(frozen=True)
class HardwareProfile:
    """Ho so phan cung thuc thi (lite_4gb / standard_6gb / cpu_fallback / cloud_gpu_hourly)."""

    profile_id: str
    description: str
    slm_model: str
    ollama_tag: str
    slm_num_ctx: int
    slm_num_predict: int
    tts_engine: str
    tts_device: str
    lipsync_mode: str
    lipsync_roi_size: int
    lipsync_batch_size: int
    onnx_gpu_mem_limit_mb: int
    estimated_total_vram_gb: float


@dataclass
class CommentEvent:
    """Su kien binh luan dau vao da phan tich so bo."""

    comment_text: str
    domain_id: str
    intent: str
    extracted_weight_kg: Optional[float] = None
    extracted_height_cm: Optional[float] = None
    out_of_scope: bool = False


@dataclass
class LockedFactSlots:
    """Tap su that duoc khoa truoc khi goi SLM (Pre-generation Slot Locking)."""

    domain_id: str
    product_id: str
    product_name: str
    original_price_vnd: int
    sale_price_vnd: int
    discount_percent: int
    unit: str
    packaging: str
    origin: str
    certifications: List[str]
    storage_guide: str
    policy: str
    updated_at: str
    valid_until: str
    matched_size: Optional[str] = None
    out_of_range_size: bool = False
    is_expired: bool = False
    is_out_of_scope: bool = False
    missing_fields: List[str] = field(default_factory=list)

    @property
    def sale_price_k(self) -> str:
        """Gia ban dang '...k'."""
        return f"{self.sale_price_vnd // 1000}k"

    @property
    def original_price_k(self) -> str:
        """Gia goc dang '...k'."""
        return f"{self.original_price_vnd // 1000}k"

    @property
    def requires_safe_refusal(self) -> bool:
        """Co bat buoc tu choi / chuyen nhan vien khong."""
        return self.is_expired or self.out_of_range_size or self.is_out_of_scope

    def to_dict(self) -> Dict[str, Any]:
        """Xuat dict JSON phục vụ API & giao dien Demo."""
        data = asdict(self)
        data["sale_price_k"] = self.sale_price_k
        data["original_price_k"] = self.original_price_k
        data["requires_safe_refusal"] = self.requires_safe_refusal
        return data


@dataclass
class VerificationResult:
    """Ket qua hau kiem cua SchemaDrivenFactSlotVerifier."""

    verified_text: str
    was_repaired: bool
    safe_refusal_triggered: bool
    violations: List[str]
    latency_ms: float


@dataclass
class TTSResult:
    """Ket qua tong hop tieng noi thuc te."""

    engine: str
    backend: str
    wav_path: Optional[str]
    sample_rate_hz: int
    audio_duration_sec: float
    compute_ms: float
    rtf: float
    normalized_text: str


@dataclass
class LipSyncResult:
    """Ket qua dong bo khau hinh 2D."""

    mode: str
    backend: str
    output_video_path: Optional[str]
    roi_size: int
    fps: float
    frames_rendered: int
    compute_ms: float
    feather_mask_used: bool
    audio_muxed: bool


@dataclass
class PipelineTurnResult:
    """Ket qua tron ven 1 luot xu ly da phuong thuc."""

    domain_id: str
    comment_text: str
    intent: str
    slm_backend: str
    reply_text: str
    normalized_text: str
    locked_slots: Dict[str, Any]
    verification_violations: List[str]
    safe_refusal_triggered: bool
    was_repaired: bool
    tts: Dict[str, Any]
    lipsync: Dict[str, Any]
    timings_ms: Dict[str, float]
    system_resources: Dict[str, Any]


DEFAULT_DOMAINS: Dict[str, DomainConfig] = {
    "fashion": DomainConfig(
        domain_id="fashion",
        display_name="Thời trang mẫu (Áo Polo)",
        assistant_name="Trợ lý Thời trang",
        knowledge_base_path="data/knowledge_base/products_fashion.json",
        default_product_id="polo_bamboo_001",
        handoff_message="Anh/chị vui lòng nhắn tin trực tiếp để nhân viên tư vấn chi tiết hơn ạ.",
        max_reply_words=32,
    ),
    "dongnai_ocop": DomainConfig(
        domain_id="dongnai_ocop",
        display_name="Nông sản / OCOP Đồng Nai (dữ liệu mẫu)",
        assistant_name="Trợ lý OCOP Đồng Nai",
        knowledge_base_path="data/knowledge_base/products_dongnai_ocop.json",
        default_product_id="dn_buoi_tan_trieu_001",
        handoff_message=(
            "Thông tin này chưa có dữ liệu cập nhật mới trong hệ thống. "
            "Anh/chị nhắn tin để nhân viên phụ trách xác nhận chính xác ạ."
        ),
        max_reply_words=36,
    ),
}

DEFAULT_HARDWARE_PROFILES: Dict[str, HardwareProfile] = {
    "lite_4gb": HardwareProfile(
        profile_id="lite_4gb",
        description="Laptop GPU 4 GB VRAM",
        slm_model="sail/Sailor2-1B-Chat",
        ollama_tag="sailor2:1b",
        slm_num_ctx=2048,
        slm_num_predict=64,
        tts_engine="piper",
        tts_device="cpu",
        lipsync_mode="wav2lip_onnx",
        lipsync_roi_size=96,
        lipsync_batch_size=4,
        onnx_gpu_mem_limit_mb=1024,
        estimated_total_vram_gb=3.3,
    ),
    "standard_6gb": HardwareProfile(
        profile_id="standard_6gb",
        description="Laptop/PC GPU 6-8 GB VRAM",
        slm_model="Qwen/Qwen2.5-3B-Instruct",
        ollama_tag="qwen2.5:3b",
        slm_num_ctx=2048,
        slm_num_predict=64,
        tts_engine="piper",
        tts_device="cpu",
        lipsync_mode="wav2lip_onnx",
        lipsync_roi_size=96,
        lipsync_batch_size=8,
        onnx_gpu_mem_limit_mb=1536,
        estimated_total_vram_gb=4.8,
    ),
    "cpu_fallback": HardwareProfile(
        profile_id="cpu_fallback",
        description="May chi co iGPU / khong co GPU roi",
        slm_model="sail/Sailor2-1B-Chat",
        ollama_tag="sailor2:1b",
        slm_num_ctx=1536,
        slm_num_predict=56,
        tts_engine="piper",
        tts_device="cpu",
        lipsync_mode="opencv_viseme_fallback",
        lipsync_roi_size=256,
        lipsync_batch_size=1,
        onnx_gpu_mem_limit_mb=0,
        estimated_total_vram_gb=0.0,
    ),
}


def load_yaml_if_available(path: Path) -> Optional[Dict[str, Any]]:
    """Nap YAML neu da cai PyYAML; tra ve None neu chua cai de fallback an toan."""
    try:
        import yaml  # type: ignore
    except ImportError:
        return None
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data if isinstance(data, dict) else None


def load_domain_config(domain_id: str, root: Path = PROJECT_ROOT) -> DomainConfig:
    """Nap cau hinh mien tu configs/domains/*.yaml hoac mac dinh noi bo."""
    file_map = {
        "fashion": "fashion_sample.yaml",
        "dongnai_ocop": "dongnai_ocop_sample.yaml",
    }
    filename = file_map.get(domain_id)
    if filename:
        raw = load_yaml_if_available(root / "configs" / "domains" / filename)
        if raw:
            return DomainConfig(
                domain_id=str(raw["domain_id"]),
                display_name=str(raw["display_name"]),
                assistant_name=str(raw["assistant_name"]),
                knowledge_base_path=str(raw["knowledge_base_path"]),
                default_product_id=str(raw["default_product_id"]),
                handoff_message=str(raw["handoff_message"]),
                max_reply_words=int(raw.get("max_reply_words", 32)),
            )
    if domain_id in DEFAULT_DOMAINS:
        return DEFAULT_DOMAINS[domain_id]
    raise ValueError(f"Mien khong ton tai: {domain_id}")


def load_hardware_profile(profile_id: str, root: Path = PROJECT_ROOT) -> HardwareProfile:
    """Nap ho so phan cung tu configs/hardware_profiles.yaml hoac mac dinh."""
    raw = load_yaml_if_available(root / "configs" / "hardware_profiles.yaml")
    if raw and isinstance(raw.get("profiles"), dict) and profile_id in raw["profiles"]:
        item = raw["profiles"][profile_id]
        return HardwareProfile(
            profile_id=profile_id,
            description=str(item["description"]),
            slm_model=str(item["slm_model"]),
            ollama_tag=str(item["ollama_tag"]),
            slm_num_ctx=int(item["slm_num_ctx"]),
            slm_num_predict=int(item["slm_num_predict"]),
            tts_engine=str(item["tts_engine"]),
            tts_device=str(item["tts_device"]),
            lipsync_mode=str(item["lipsync_mode"]),
            lipsync_roi_size=int(item["lipsync_roi_size"]),
            lipsync_batch_size=int(item["lipsync_batch_size"]),
            onnx_gpu_mem_limit_mb=int(item["onnx_gpu_mem_limit_mb"]),
            estimated_total_vram_gb=float(item["estimated_total_vram_gb"]),
        )
    if profile_id in DEFAULT_HARDWARE_PROFILES:
        return DEFAULT_HARDWARE_PROFILES[profile_id]
    return DEFAULT_HARDWARE_PROFILES["standard_6gb"]


def load_products(domain_config: DomainConfig, root: Path = PROJECT_ROOT) -> List[ProductRecord]:
    """Nap danh sach san pham tu tep JSON tri thuc."""
    kb_path = root / domain_config.knowledge_base_path
    with kb_path.open("r", encoding="utf-8") as handle:
        raw_items = json.load(handle)

    records: List[ProductRecord] = []
    for item in raw_items:
        rules = [
            SizeRule(
                size=str(rule["size"]),
                min_weight_kg=float(rule["min_weight_kg"]),
                max_weight_kg=float(rule["max_weight_kg"]),
                min_height_cm=float(rule.get("min_height_cm", 0.0)),
                max_height_cm=float(rule.get("max_height_cm", 300.0)),
            )
            for rule in item.get("size_rules", [])
        ]
        records.append(
            ProductRecord(
                product_id=str(item["product_id"]),
                domain=str(item["domain"]),
                name=str(item["name"]),
                keywords=[str(kw).lower() for kw in item.get("keywords", [])],
                original_price_vnd=int(item["original_price_vnd"]),
                sale_price_vnd=int(item["sale_price_vnd"]),
                discount_percent=int(item.get("discount_percent", 0)),
                unit=str(item["unit"]),
                packaging=str(item["packaging"]),
                origin=str(item["origin"]),
                certifications=[str(cert) for cert in item.get("certifications", [])],
                material=str(item.get("material", "")),
                storage_guide=str(item.get("storage_guide", "")),
                policy=str(item.get("policy", "")),
                updated_at=str(item.get("updated_at", "")),
                valid_until=str(item.get("valid_until", "")),
                is_sample_data=bool(item.get("is_sample_data", True)),
                size_rules=rules,
                faq={str(k).lower(): str(v) for k, v in item.get("faq", {}).items()},
            )
        )
    return records
