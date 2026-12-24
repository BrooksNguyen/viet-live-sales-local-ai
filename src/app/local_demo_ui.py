#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Giao dien Demo cuc bo (FastAPI + WebSocket + HTML5) — Idle Loop, Speaking A/V & 2 mien kich ban."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
import os
from pathlib import Path
import time
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from src.pipeline.realtime_assistant import RealtimeSalesAssistant, sample_system_resources


assistant = RealtimeSalesAssistant(profile_id="standard_6gb", use_ollama=True)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    if os.environ.get("SKIP_DEMO_WARMUP") != "1" and assistant.use_ollama:
        assistant.warmup_all()
    yield


app = FastAPI(title="Viet Live Sales Local AI v2", version="2.0.0", lifespan=_lifespan)


class ChatRequest(BaseModel):
    comment: str
    domain_id: str = "fashion"
    profile_id: Optional[str] = None


def _build_media_urls(result_dict: Dict[str, Any]) -> Dict[str, Optional[str]]:
    stamp = int(time.time() * 1000)
    wav_path = result_dict.get("tts", {}).get("wav_path")
    mp4_path = result_dict.get("lipsync", {}).get("output_video_path")
    audio_url = f"/media/outputs/{Path(wav_path).name}?t={stamp}" if wav_path and Path(wav_path).exists() else None
    video_url = f"/media/outputs/{Path(mp4_path).name}?t={stamp}" if mp4_path and Path(mp4_path).exists() else None
    return {"audio_url": audio_url, "video_url": video_url}


DEMO_HTML = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Local AI v2.0 — Trợ lý Livestream Đa phương thức (Thời trang &amp; OCOP Đồng Nai)</title>
  <style>
    :root { --primary: #1e3a8a; --accent: #0f766e; --bg: #f1f5f9; --card: #ffffff; --border: #cbd5e1; --text: #0f172a; --muted: #475569; }
    * { box-sizing: border-box; }
    body { font-family: "Segoe UI", system-ui, sans-serif; margin: 0; padding: 20px 16px 48px; background: var(--bg); color: var(--text); }
    .container { max-width: 1120px; margin: 0 auto; }
    .header { background: var(--primary); color: #fff; padding: 18px 22px; border-radius: 10px; margin-bottom: 16px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
    .header h1 { font-size: 1.2rem; margin: 0; }
    .header .sub { font-size: 0.82rem; color: #bfdbfe; margin-top: 3px; }
    .status-pill { background: rgba(255,255,255,0.16); padding: 6px 12px; border-radius: 999px; font-size: 0.8rem; font-weight: 600; }
    .layout { display: grid; grid-template-columns: 380px 1fr; gap: 16px; align-items: start; }
    @media (max-width: 860px) { .layout { grid-template-columns: 1fr; } }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; margin-bottom: 16px; }
    .card h3 { margin: 0 0 10px; font-size: 0.98rem; color: var(--primary); }
    .video-stage { position: relative; width: 100%; aspect-ratio: 1 / 1; background: #0f172a; border-radius: 8px; overflow: hidden; border: 1px solid var(--border); }
    .video-stage video { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }
    #speakVideo { display: none; }
    .stage-badge { position: absolute; top: 10px; left: 10px; padding: 4px 10px; border-radius: 999px; font-size: 0.74rem; font-weight: 700; background: rgba(15, 23, 42, 0.78); color: #e2e8f0; z-index: 5; }
    .stage-badge.speaking { background: #dc2626; color: #fff; }
    .row { display: flex; gap: 8px; margin-bottom: 10px; flex-wrap: wrap; }
    input, select, button { padding: 9px 12px; border-radius: 6px; border: 1px solid var(--border); font-size: 0.9rem; }
    input { flex: 1; min-width: 220px; }
    button.primary { background: var(--primary); color: #fff; border: none; cursor: pointer; font-weight: 600; }
    button.primary:disabled { opacity: 0.6; cursor: wait; }
    button.preset { background: #f8fafc; color: var(--text); font-size: 0.79rem; padding: 5px 10px; cursor: pointer; }
    button.preset:hover { border-color: var(--primary); background: #eff6ff; }
    .badge { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; margin-right: 6px; }
    .b-ok { background: #dcfce7; color: #166534; }
    .b-warn { background: #fef3c7; color: #92400e; }
    .b-refuse { background: #fee2e2; color: #991b1b; }
    .metrics-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(115px, 1fr)); gap: 8px; margin-top: 10px; }
    .m-box { background: #f8fafc; border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; }
    .m-box .k { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; }
    .m-box .v { font-size: 0.96rem; font-weight: 700; color: var(--primary); margin-top: 2px; }
    pre { background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 0.79rem; margin: 8px 0 0; max-height: 280px; }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h1>Trợ lý ảo Livestream Tiếng Việt Cục bộ (Local AI v2.0 — Golden Stack)</h1>
        <div class="sub">Idle Loop + Turn-Based Chunked A/V &bull; Pre-generation Slot Locking &bull; Schema-Driven FactSlotVerifier</div>
      </div>
      <div class="status-pill" id="healthPill">Đang kiểm tra hệ thống...</div>
    </div>

    <div class="layout">
      <div>
        <div class="card">
          <h3>Khung Nhân vật Ảo 2D (25 FPS)</h3>
          <div class="video-stage">
            <div class="stage-badge" id="stageBadge">IDLE LOOP</div>
            <video id="idleVideo" src="/media/idle_avatar.mp4" autoplay loop muted playsinline></video>
            <video id="speakVideo" playsinline></video>
          </div>
          <audio id="fallbackAudio" style="display:none;"></audio>
          <div style="font-size:0.79rem;color:var(--muted);margin-top:8px;">
            Tự động phát vòng lặp chờ (<code>sample_avatar.mp4</code>) và chuyển mượt sang clip trả lời đã ghép tiếng (H.264/AAC).
          </div>
        </div>
      </div>

      <div>
        <div class="card">
          <h3>Điều khiển Kịch bản &amp; Bình luận Trực tiếp</h3>
          <div class="row">
            <select id="domain">
              <option value="fashion">Miền 1: Thời trang (5 sản phẩm)</option>
              <option value="dongnai_ocop">Miền 2: Nông sản / OCOP Đồng Nai (6 mẫu)</option>
            </select>
            <select id="profile">
              <option value="standard_6gb">Profile: standard_6gb (Qwen2.5-3B)</option>
              <option value="lite_4gb">Profile: lite_4gb (Sailor2-1B)</option>
              <option value="cpu_fallback">Profile: cpu_fallback (0 VRAM)</option>
            </select>
          </div>
          <div class="row">
            <button class="preset" onclick="pick('fashion','Shop ơi 1m70 nặng 65kg mặc sz gì, giá 149k có fs ko?')">Polo: 1m70 / 65kg</button>
            <button class="preset" onclick="pick('fashion','Áo sơ mi linen cao 1m75 nặng 74kg mặc size gì, giá bn?')">Sơ mi Linen: 74kg</button>
            <button class="preset" onclick="pick('fashion','Cao 1m88 nặng 98kg có sz nào vừa không shop?')">Bẫy vượt size: 98kg</button>
            <button class="preset" onclick="pick('dongnai_ocop','Bưởi Tân Triều có chứng nhận OCOP ko, giá bn?')">OCOP: Bưởi Tân Triều</button>
            <button class="preset" onclick="pick('dongnai_ocop','Mít sấy Cẩm Mỹ đạt chứng nhận OCOP mấy sao shop?')">OCOP: Mít sấy (chưa gắn sao)</button>
            <button class="preset" onclick="pick('dongnai_ocop','Bột ca cao nguyên chất Đồng Nai hiện giá bao nhiêu?')">Bẫy hết hạn giá: Ca cao</button>
          </div>
          <div class="row" style="margin-bottom:0;">
            <input id="comment" placeholder="Nhập bình luận khách hàng..." value="Shop ơi 1m70 nặng 65kg mặc sz gì, giá 149k có fs ko?" onkeydown="if(event.key==='Enter') sendComment()" />
            <button class="primary" id="sendBtn" onclick="sendComment()">Gửi bình luận</button>
          </div>
        </div>

        <div class="card">
          <h3>Phản hồi Trợ lý &amp; Chuẩn hóa Ngữ âm TTS</h3>
          <div id="badgesRow" style="margin-bottom:8px;"></div>
          <div id="replyBox" style="line-height:1.55;">Nhấn <strong>Gửi bình luận</strong> hoặc chọn một tình huống mẫu phía trên để kiểm thử.</div>
          <div class="metrics-grid" id="metricsGrid"></div>
        </div>

        <div class="card">
          <h3>Locked Fact Slots &amp; Telemetry Kiểm chứng</h3>
          <pre id="debug">{}</pre>
        </div>
      </div>
    </div>
  </div>

  <script>
    const idleVideo = document.getElementById('idleVideo');
    const speakVideo = document.getElementById('speakVideo');
    const fallbackAudio = document.getElementById('fallbackAudio');
    const stageBadge = document.getElementById('stageBadge');
    let ws = null;

    async function refreshHealth() {
      try {
        const res = await fetch('/health');
        const h = await res.json();
        const ollamaTxt = h.ollama_available ? 'Ollama: ONLINE' : 'Ollama: OFFLINE (Deterministic RAG)';
        const ramTxt = h.resources && h.resources.ram_used_mb ? ` | RAM: ${h.resources.ram_used_mb} MB` : '';
        document.getElementById('healthPill').textContent = `${h.profile} | ${ollamaTxt}${ramTxt}`;
      } catch (_) {}
    }

    function switchToIdle() {
      speakVideo.style.display = 'none';
      idleVideo.style.display = 'block';
      stageBadge.textContent = 'IDLE LOOP';
      stageBadge.classList.remove('speaking');
      idleVideo.play().catch(() => {});
    }

    function playSpeakingMedia(videoUrl, audioUrl, audioMuxed) {
      if (videoUrl) {
        speakVideo.src = videoUrl;
        speakVideo.muted = !audioMuxed;
        speakVideo.style.display = 'block';
        idleVideo.style.display = 'none';
        stageBadge.textContent = 'SPEAKING LIVE';
        stageBadge.classList.add('speaking');
        speakVideo.onended = switchToIdle;
        speakVideo.onerror = switchToIdle;
        speakVideo.play().catch(() => { switchToIdle(); });
        if (!audioMuxed && audioUrl) {
          fallbackAudio.src = audioUrl;
          fallbackAudio.play().catch(() => {});
        }
      } else if (audioUrl) {
        fallbackAudio.src = audioUrl;
        stageBadge.textContent = 'AUDIO ONLY';
        stageBadge.classList.add('speaking');
        fallbackAudio.onended = switchToIdle;
        fallbackAudio.play().catch(() => {});
      }
    }

    function renderTextStage(data) {
      let badges = `<span class="badge b-ok">${data.slm_backend}</span>`;
      if (data.safe_refusal_triggered) {
        badges += `<span class="badge b-refuse">SAFE REFUSAL / HANDOFF</span>`;
      } else if (data.was_repaired) {
        badges += `<span class="badge b-warn">REPAIRED BY VERIFIER</span>`;
      } else {
        badges += `<span class="badge b-ok">FACT VERIFIED 100%</span>`;
      }
      document.getElementById('badgesRow').innerHTML = badges;
      document.getElementById('replyBox').innerHTML =
        `<div><strong>Câu trả lời hiển thị:</strong> ${data.reply_text}</div>` +
        `<div style="margin-top:6px;color:#334155;font-size:0.88rem;"><strong>Chuỗi âm vị đưa vào TTS:</strong> <em>"${data.normalized_text}"</em></div>`;
    }

    function renderFullTelemetry(data) {
      const t = data.timings_ms || {};
      const tts = data.tts || {};
      const ls = data.lipsync || {};
      const items = [
        ['SLM TTFT', `${t.slm_ttft_ms ?? 0} ms`],
        ['Audio Ready', `${t.audio_ready_ms ?? 0} ms`],
        ['TTS RTF', `${tts.rtf ?? 0}`],
        ['LipSync FPS', `${ls.fps ?? 0} FPS`],
        ['Total Turn', `${t.total_ms ?? 0} ms`],
      ];
      document.getElementById('metricsGrid').innerHTML = items
        .map(([k, v]) => `<div class="m-box"><div class="k">${k}</div><div class="v">${v}</div></div>`)
        .join('');
      document.getElementById('debug').textContent = JSON.stringify({
        intent: data.intent,
        timings_ms: data.timings_ms,
        safe_refusal_triggered: data.safe_refusal_triggered,
        verification_violations: data.verification_violations,
        locked_slots: data.locked_slots,
        tts_backend: tts.backend,
        lipsync_backend: ls.backend,
        audio_muxed: ls.audio_muxed,
        system_resources: data.system_resources,
      }, null, 2);
    }

    function pick(domain, comment) {
      document.getElementById('domain').value = domain;
      document.getElementById('comment').value = comment;
      sendComment();
    }

    function sendComment() {
      const btn = document.getElementById('sendBtn');
      const payload = {
        domain_id: document.getElementById('domain').value,
        profile_id: document.getElementById('profile').value,
        comment: document.getElementById('comment').value,
      };
      btn.disabled = true;

      const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
      if (!ws || ws.readyState !== WebSocket.OPEN) {
        ws = new WebSocket(`${proto}//${location.host}/ws/chat`);
        ws.onmessage = handleWsMessage;
        ws.onerror = () => sendViaRest(payload);
        ws.onopen = () => ws.send(JSON.stringify(payload));
      } else {
        ws.send(JSON.stringify(payload));
      }
    }

    function handleWsMessage(ev) {
      const msg = JSON.parse(ev.data);
      if (msg.event === 'text_ready') {
        renderTextStage(msg);
      } else if (msg.event === 'av_ready') {
        renderTextStage(msg);
        renderFullTelemetry(msg);
        playSpeakingMedia(msg.video_url, msg.audio_url, msg.lipsync && msg.lipsync.audio_muxed);
        document.getElementById('sendBtn').disabled = false;
        refreshHealth();
      }
    }

    async function sendViaRest(payload) {
      try {
        const res = await fetch('/api/chat', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        renderTextStage(data);
        renderFullTelemetry(data);
        playSpeakingMedia(data.video_url, data.audio_url, data.lipsync && data.lipsync.audio_muxed);
      } finally {
        document.getElementById('sendBtn').disabled = false;
        refreshHealth();
      }
    }

    refreshHealth();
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


@app.get("/media/idle_avatar.mp4")
def get_idle_avatar() -> FileResponse:
    """Tra ve video nhan vat mau cho vong lap Idle Loop (tu sinh neu chua co)."""
    avatar_path = assistant.ensure_avatar_ready()
    return FileResponse(path=str(avatar_path), media_type="video/mp4")


@app.get("/media/outputs/{filename}")
def get_generated_media(filename: str) -> FileResponse:
    """Phuc vu tep .mp4 / .wav vua render trong tmp_outputs/ (chong path traversal)."""
    safe_name = Path(filename).name
    if safe_name != filename or Path(safe_name).suffix.lower() not in {".mp4", ".wav"}:
        raise HTTPException(status_code=400, detail="Ten tep media khong hop le.")
    target = assistant.output_dir / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Khong tim thay tep media.")
    media_type = "video/mp4" if target.suffix.lower() == ".mp4" else "audio/wav"
    return FileResponse(path=str(target), media_type=media_type)


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict:
    """Xu ly 1 binh luan qua duong ong day du va tra ve kem URL video/audio."""
    if req.profile_id and req.profile_id != assistant.profile.profile_id:
        assistant.apply_hardware_profile(req.profile_id)
    assistant.ensure_avatar_ready()
    stem = assistant.next_turn_stem()
    result = assistant.handle_comment(
        comment_text=req.comment,
        domain_id=req.domain_id,
        output_stem=stem,
    )
    payload = asdict(result)
    payload.update(_build_media_urls(payload))
    return payload


@app.websocket("/ws/chat")
async def ws_chat(websocket: WebSocket) -> None:
    """Kenh WebSocket 2 chang: phan hoi tuc thi text_ready -> tiep noi av_ready."""
    await websocket.accept()
    try:
        while True:
            payload = await websocket.receive_json()
            req_profile = payload.get("profile_id")
            if req_profile and str(req_profile) != assistant.profile.profile_id:
                assistant.apply_hardware_profile(str(req_profile))
            assistant.ensure_avatar_ready()

            comment_text = str(payload.get("comment", ""))
            domain_id = str(payload.get("domain_id", "fashion"))

            # Stage 1: Immediate text + verified LockedFactSlots response
            bundle = assistant.run_text_stage(comment_text=comment_text, domain_id=domain_id)
            await websocket.send_json(
                {
                    "event": "text_ready",
                    "domain_id": bundle.domain_id,
                    "intent": bundle.event.intent,
                    "slm_backend": bundle.slm_metrics.backend,
                    "reply_text": bundle.verification.verified_text,
                    "normalized_text": bundle.norm.normalized_text,
                    "locked_slots": bundle.slots.to_dict(),
                    "verification_violations": bundle.verification.violations,
                    "safe_refusal_triggered": bundle.verification.safe_refusal_triggered,
                    "was_repaired": bundle.verification.was_repaired,
                }
            )

            # Stage 2: TTS synthesis + Lip-Sync rendering + H.264/AAC muxing
            stem = assistant.next_turn_stem()
            full_res = assistant.run_av_stage(bundle, output_stem=stem)
            res_dict = asdict(full_res)
            res_dict["event"] = "av_ready"
            res_dict.update(_build_media_urls(res_dict))
            await websocket.send_json(res_dict)
    except WebSocketDisconnect:
        return
