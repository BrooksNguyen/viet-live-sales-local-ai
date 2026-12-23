#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Giao dien Demo cuc bo (FastAPI + WebSocket + HTML5) — Idle Loop & 2 mien kich ban."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.pipeline.realtime_assistant import RealtimeSalesAssistant, sample_system_resources


app = FastAPI(title="Viet Live Sales Local AI v2", version="2.0.0")
assistant = RealtimeSalesAssistant(profile_id="standard_6gb", use_ollama=True)


class ChatRequest(BaseModel):
    comment: str
    domain_id: str = "fashion"


DEMO_HTML = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <title>Local AI v2 Demo — 2 Miền (Thời trang &amp; OCOP Đồng Nai)</title>
  <style>
    body { font-family: "Segoe UI", Arial, sans-serif; max-width: 920px; margin: 24px auto; padding: 0 16px; background: #f8fafc; color: #0f172a; }
    .card { background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 18px; margin-bottom: 16px; }
    .row { display: flex; gap: 8px; margin-bottom: 10px; flex-wrap: wrap; }
    input, select, button { padding: 9px 12px; border-radius: 6px; border: 1px solid #cbd5e1; font-size: 0.92rem; }
    input { flex: 1; min-width: 240px; }
    button { background: #1e3a8a; color: #fff; border: none; cursor: pointer; font-weight: 600; }
    button.preset { background: #e2e8f0; color: #0f172a; font-weight: 500; font-size: 0.82rem; }
    pre { background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 0.8rem; }
  </style>
</head>
<body>
  <div class="card">
    <h2>Trợ lý ảo bán hàng trực tuyến cục bộ (v2.0 — Demo-First)</h2>
    <div class="row">
      <button class="preset" onclick="pick('fashion','Shop ơi 1m70 nặng 65kg mặc sz gì, giá 149k có fs ko?')">Thời trang: 1m70/65kg</button>
      <button class="preset" onclick="pick('fashion','Cao 1m88 nặng 98kg có sz nào vừa không shop?')">Thời trang: 98kg (vượt ngưỡng)</button>
      <button class="preset" onclick="pick('dongnai_ocop','Bưởi Tân Triều có chứng nhận OCOP ko, giá bn?')">OCOP: Bưởi Tân Triều</button>
      <button class="preset" onclick="pick('dongnai_ocop','Bột ca cao nguyên chất Đồng Nai hiện giá bao nhiêu?')">OCOP: Ca cao (hết hạn giá)</button>
    </div>
    <div class="row">
      <select id="domain">
        <option value="fashion">Miền: Thời trang</option>
        <option value="dongnai_ocop">Miền: OCOP Đồng Nai</option>
      </select>
      <input id="comment" placeholder="Nhập bình luận khách hàng..." value="Shop ơi 1m70 nặng 65kg mặc sz gì, giá 149k có fs ko?" />
      <button onclick="sendComment()">Gửi bình luận</button>
    </div>
  </div>
  <div class="card" id="replyBox"><strong>Phản hồi:</strong> Nhấn gửi bình luận để kiểm thử.</div>
  <div class="card"><strong>Chi tiết Fact Slots, Normalizer &amp; Độ trễ thực tế:</strong><pre id="debug">{}</pre></div>
  <script>
    function pick(d, c) { document.getElementById('domain').value = d; document.getElementById('comment').value = c; sendComment(); }
    async function sendComment() {
      const payload = { domain_id: document.getElementById('domain').value, comment: document.getElementById('comment').value };
      const res = await fetch('/api/chat', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload) });
      const data = await res.json();
      document.getElementById('replyBox').innerHTML =
        `<strong>Backend SLM:</strong> <code>${data.slm_backend}</code><br/>` +
        `<strong>Câu trả lời:</strong> ${data.reply_text}<br/>` +
        `<strong>Chuỗi TTS đã chuẩn hóa:</strong> <em>${data.normalized_text}</em>`;
      document.getElementById('debug').textContent = JSON.stringify({
        timings_ms: data.timings_ms,
        safe_refusal_triggered: data.safe_refusal_triggered,
        verification_violations: data.verification_violations,
        locked_slots: data.locked_slots,
        system_resources: data.system_resources,
      }, null, 2);
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Trang giao dien Demo cuc bo."""
    return DEMO_HTML


@app.get("/health")
def health() -> dict:
    """Kiem tra trang thai he thong, Ollama va VRAM/RAM."""
    return {
        "status": "ok",
        "profile": assistant.profile.profile_id,
        "ollama_available": assistant.slm.is_available(),
        "resources": sample_system_resources(),
    }


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict:
    """Xu ly 1 binh luan qua duong ong day du."""
    result = assistant.handle_comment(comment_text=req.comment, domain_id=req.domain_id)
    return asdict(result)


@app.websocket("/ws/chat")
async def ws_chat(websocket: WebSocket) -> None:
    """Kenh WebSocket cho tuong tac thoi gian thuc."""
    await websocket.accept()
    try:
        while True:
            payload = await websocket.receive_json()
            res = assistant.handle_comment(
                comment_text=str(payload.get("comment", "")),
                domain_id=str(payload.get("domain_id", "fashion")),
            )
            await websocket.send_json(asdict(res))
    except WebSocketDisconnect:
        return
