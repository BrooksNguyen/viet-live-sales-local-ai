#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Adapter ket noi that toi Ollama (/api/chat) ho tro NDJSON streaming, do TTFT that, khoa tran VRAM va warmup."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

from src.domain.schemas import CommentEvent, HardwareProfile, LockedFactSlots


@dataclass(frozen=True)
class OllamaOptions:
    """Cau hinh goi Ollama."""

    base_url: str = "http://127.0.0.1:11434"
    timeout_sec: float = 15.0
    temperature: float = 0.2
    keep_alive: str | int = -1
    stream: bool = True


@dataclass(frozen=True)
class SLMGenerationMetrics:
    """Ket qua sinh van ban kem so do TTFT va tong thoi gian thuc te."""

    text: str
    backend: str
    ttft_ms: float
    total_ms: float
    eval_tokens: int


class OllamaLocalSLM:
    """Dieu phoi sinh cau tra loi tu dich vu nen Ollama cuc bo."""

    def __init__(self, options: Optional[OllamaOptions] = None):
        self.options = options or OllamaOptions()
        self.base_url = self.options.base_url.rstrip("/")

    def is_available(self, timeout_sec: float = 1.5) -> bool:
        """Kiem tra Ollama daemon co dang bat tren may cuc bo khong."""
        req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return resp.status == 200
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    def list_installed_models(self, timeout_sec: float = 1.5) -> list[str]:
        """Lay danh sach model tag da pull tren Ollama cuc bo."""
        req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                if resp.status != 200:
                    return []
                payload = json.loads(resp.read().decode("utf-8"))
                return [str(m.get("name", "")) for m in payload.get("models", []) if m.get("name")]
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return []

    def resolve_active_model_tag(self, preferred_tag: str) -> str:
        """Chon preferred_tag neu da cai; neu chua pull thi fallback sang model Ollama san co."""
        installed = self.list_installed_models()
        if not installed:
            return preferred_tag
        if preferred_tag in installed:
            return preferred_tag
        pref_base = preferred_tag.split(":", 1)[0]
        for tag in installed:
            if tag.split(":", 1)[0] == pref_base:
                return tag
        return installed[0]

    def warmup(self, model_tag: str, profile: HardwareProfile) -> bool:
        """Nap san model len VRAM truoc buoi demo de tranh cold-start."""
        payload = {
            "model": model_tag,
            "messages": [{"role": "user", "content": "Chào bạn"}],
            "stream": False,
            "keep_alive": self.options.keep_alive,
            "options": {"num_ctx": profile.slm_num_ctx, "num_predict": 4},
        }
        return self._post_chat_non_stream(payload, timeout_sec=30.0) is not None

    def generate(
        self,
        event: CommentEvent,
        slots: LockedFactSlots,
        profile: HardwareProfile,
        fallback_text: str,
        use_ollama: bool = True,
    ) -> Tuple[str, str]:
        """Tra ve (raw_reply, execution_backend) tuong thich nguoc."""
        metrics = self.generate_with_metrics(
            event=event,
            slots=slots,
            profile=profile,
            fallback_text=fallback_text,
            use_ollama=use_ollama,
        )
        return metrics.text, metrics.backend

    def generate_with_metrics(
        self,
        event: CommentEvent,
        slots: LockedFactSlots,
        profile: HardwareProfile,
        fallback_text: str,
        use_ollama: bool = True,
    ) -> SLMGenerationMetrics:
        """Goi Ollama (/api/chat) co streaming de do chinh xac TTFT (ms) va tong do tre."""
        t0 = time.perf_counter()
        if not use_ollama:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
            return SLMGenerationMetrics(
                text=fallback_text,
                backend="DETERMINISTIC_RAG_BASELINE",
                ttft_ms=elapsed,
                total_ms=elapsed,
                eval_tokens=len(fallback_text.split()),
            )

        active_tag = self.resolve_active_model_tag(profile.ollama_tag)
        prompt = self._build_locked_prompt(event, slots)
        payload = {
            "model": active_tag,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Bạn là trợ lý bán hàng livestream tiếng Việt. "
                        "Chỉ trả lời 1-2 câu ngắn (tối đa 30 từ), bám đúng 100% LOCKED_FACTS. "
                        "Không tự thêm giá, size hay chứng nhận ngoài dữ liệu. "
                        "Nếu is_expired=true hoặc is_out_of_scope=true, từ chối báo giá và mời nhắn nhân viên."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "stream": self.options.stream,
            "keep_alive": self.options.keep_alive,
            "options": {
                "num_ctx": profile.slm_num_ctx,
                "num_predict": profile.slm_num_predict,
                "temperature": self.options.temperature,
            },
        }

        if self.options.stream:
            streamed = self._post_chat_stream(payload, timeout_sec=self.options.timeout_sec, t0=t0)
            if streamed is not None:
                return streamed
        else:
            response = self._post_chat_non_stream(payload, timeout_sec=self.options.timeout_sec)
            if response:
                total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                return SLMGenerationMetrics(
                    text=response,
                    backend=f"OLLAMA:{active_tag}",
                    ttft_ms=total_ms,
                    total_ms=total_ms,
                    eval_tokens=len(response.split()),
                )

        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
        return SLMGenerationMetrics(
            text=fallback_text,
            backend="FALLBACK_OLLAMA_UNAVAILABLE",
            ttft_ms=elapsed,
            total_ms=elapsed,
            eval_tokens=len(fallback_text.split()),
        )

    @staticmethod
    def _build_locked_prompt(event: CommentEvent, slots: LockedFactSlots) -> str:
        facts_json = json.dumps(slots.to_dict(), ensure_ascii=False)
        return (
            f"LOCKED_FACTS: {facts_json}\n"
            f"Bình luận khách: {event.comment_text}\n"
            "Hãy trả lời ngắn gọn, lịch sự, đúng dữ liệu."
        )

    @staticmethod
    def parse_ndjson_stream(
        lines: Iterable[bytes],
        model_tag: str,
        t0: float,
    ) -> Optional[SLMGenerationMetrics]:
        """Phan tich luong NDJSON cua Ollama /api/chat va ghi nhan TTFT ngay chunk dau tien."""
        chunks: list[str] = []
        ttft_ms: Optional[float] = None
        eval_count = 0

        for raw_line in lines:
            decoded = raw_line.decode("utf-8", errors="replace").strip()
            if not decoded:
                continue
            obj = json.loads(decoded)
            piece = str(obj.get("message", {}).get("content", ""))
            if piece:
                if ttft_ms is None and piece.strip():
                    ttft_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                chunks.append(piece)
            if obj.get("done"):
                eval_count = int(obj.get("eval_count") or 0)
                break

        full_text = "".join(chunks).strip()
        if not full_text:
            return None
        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return SLMGenerationMetrics(
            text=full_text,
            backend=f"OLLAMA:{model_tag}",
            ttft_ms=ttft_ms if ttft_ms is not None else total_ms,
            total_ms=total_ms,
            eval_tokens=eval_count or len(full_text.split()),
        )

    def _post_chat_stream(
        self,
        payload: dict,
        timeout_sec: float,
        t0: float,
    ) -> Optional[SLMGenerationMetrics]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return self.parse_ndjson_stream(resp, str(payload["model"]), t0)
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return None

    def _post_chat_non_stream(self, payload: dict, timeout_sec: float) -> Optional[str]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                msg = data.get("message", {})
                content = str(msg.get("content", "")).strip()
                return content or None
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return None
