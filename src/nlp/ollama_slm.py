#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Adapter ket noi that toi Ollama (/api/chat) kem khoa tran VRAM va warmup."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional, Tuple

from src.domain.schemas import CommentEvent, HardwareProfile, LockedFactSlots


@dataclass(frozen=True)
class OllamaOptions:
    """Cau hinh goi Ollama."""

    base_url: str = "http://127.0.0.1:11434"
    timeout_sec: float = 15.0
    temperature: float = 0.2
    keep_alive: str | int = -1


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

    def warmup(self, model_tag: str, profile: HardwareProfile) -> bool:
        """Nap san model len VRAM truoc buoi demo de tranh cold-start."""
        payload = {
            "model": model_tag,
            "messages": [{"role": "user", "content": "Chào bạn"}],
            "stream": False,
            "keep_alive": self.options.keep_alive,
            "options": {"num_ctx": profile.slm_num_ctx, "num_predict": 4},
        }
        return self._post_chat(payload, timeout_sec=30.0) is not None

    def generate(
        self,
        event: CommentEvent,
        slots: LockedFactSlots,
        profile: HardwareProfile,
        fallback_text: str,
        use_ollama: bool = True,
    ) -> Tuple[str, str]:
        """Tra ve (raw_reply, execution_backend)."""
        if not use_ollama:
            return fallback_text, "DETERMINISTIC_RAG_BASELINE"

        prompt = self._build_locked_prompt(event, slots)
        payload = {
            "model": profile.ollama_tag,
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
            "stream": False,
            "keep_alive": self.options.keep_alive,
            "options": {
                "num_ctx": profile.slm_num_ctx,
                "num_predict": profile.slm_num_predict,
                "temperature": self.options.temperature,
            },
        }
        response = self._post_chat(payload, timeout_sec=self.options.timeout_sec)
        if response:
            return response, f"OLLAMA:{profile.ollama_tag}"
        return fallback_text, "FALLBACK_OLLAMA_UNAVAILABLE"

    @staticmethod
    def _build_locked_prompt(event: CommentEvent, slots: LockedFactSlots) -> str:
        facts_json = json.dumps(slots.to_dict(), ensure_ascii=False)
        return (
            f"LOCKED_FACTS: {facts_json}\n"
            f"Bình luận khách: {event.comment_text}\n"
            "Hãy trả lời ngắn gọn, lịch sự, đúng dữ liệu."
        )

    def _post_chat(self, payload: dict, timeout_sec: float) -> Optional[str]:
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
