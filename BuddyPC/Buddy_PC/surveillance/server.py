"""
Surveillance FastAPI server — runs on the PC.

Captures from the local webcam, runs PoseEngine + EventDetector every frame,
and exposes two endpoints the Pi can consume:

  GET /latest   — returns the most-recent batch of events as JSON (polling)
  GET /stream   — Server-Sent Events stream, one JSON line per event batch

Run from Buddy_PC/surveillance/:
    python server.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import AsyncGenerator, List

# Suppress mediapipe/TensorFlow noise before any imports
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")
os.environ.setdefault("MEDIAPIPE_DISABLE_ABSL_LOG", "1")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")

try:
    from dotenv import load_dotenv
    _env = Path(__file__).resolve().parent.parent / "llm_service" / ".env"
    if _env.exists():
        load_dotenv(_env)
except ImportError:
    pass

import cv2
import numpy as np
import requests
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

# Allow running as plain `python server.py` from the surveillance/ directory
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from surveillance.event_detector import EventDetector
    from surveillance.models import SurveillanceEvent
    from surveillance.pose_engine import PoseEngine
else:
    from .event_detector import EventDetector
    from .models import SurveillanceEvent
    from .pose_engine import PoseEngine

app = FastAPI(title="Buddy Surveillance Server", version="1.0.0")

# ---------------------------------------------------------------------------
# Shared state — written by the background capture thread, read by endpoints
# ---------------------------------------------------------------------------

_lock = threading.Lock()
_latest_events: List[dict] = []          # serialised events, held until consumed or TTL expires
_event_ttl: float = 0.0                  # timestamp until which _latest_events should be kept
_EVENT_HOLD_SECONDS = 3.0                # hold events for 3s so the Pi can poll them
_frame_count: int = 0
_person_detected: bool = False
_running: bool = False
_capture_thread: threading.Thread | None = None


def _serialise(event: SurveillanceEvent) -> dict:
    return {
        "event_type": event.event_type.value,
        "confidence": round(event.confidence, 3),
        "timestamp": event.timestamp,
        "description": event.description,
        "extra": event.extra,
    }


# ---------------------------------------------------------------------------
# Background capture + detection loop
# Reads from the MJPEG stream served by stream_server.py (localhost:5000)
# so the physical camera is never opened twice.
# ---------------------------------------------------------------------------

STREAM_URL = os.getenv("BUDDY_STREAM_URL", "http://localhost:5000/video")

_TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
_TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
_last_telegram: dict[str, float] = {}
_TELEGRAM_COOLDOWN = 60

_CRITICAL_EVENTS = {
    "fall":          ("🚨 FALL DETECTED",          "Someone may have fallen! Immediate attention needed."),
    "hand_on_chest": ("🚨 HEART ATTACK POSSIBLE",  "Hand(s) on chest detected. Possible cardiac event."),
    "trembling":     ("⚠️ TREMBLING DETECTED",     "Possible seizure or shock detected."),
    "eyes_closed":   ("⚠️ EYES CLOSED",           "Person's eyes have been closed for an extended period."),
    "head_drooping": ("⚠️ HEAD DROOPING",         "Head drooping detected. Possible fainting."),
    "person_down":   ("🚨 PERSON DOWN",           "Person appears to be lying on the floor."),
}


def _send_telegram_alert(event_type: str, description: str, frame: np.ndarray):
    if not _TELEGRAM_TOKEN or not _TELEGRAM_CHAT_ID:
        return
    now = time.time()
    if now - _last_telegram.get(event_type, 0) < _TELEGRAM_COOLDOWN:
        return
    _last_telegram[event_type] = now

    title, note = _CRITICAL_EVENTS.get(event_type, (f"⚠️ {event_type.upper()}", description))
    caption = f"{title}\n{note}\nDetail: {description}"

    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if ok:
        try:
            requests.post(
                f"https://api.telegram.org/bot{_TELEGRAM_TOKEN}/sendPhoto",
                data={"chat_id": _TELEGRAM_CHAT_ID, "caption": caption},
                files={"photo": ("alert.jpg", buf.tobytes(), "image/jpeg")},
                timeout=15,
            )
            print(f"[Surveillance] ✅ Telegram alert sent: {event_type}")
        except Exception as exc:
            print(f"[Surveillance] Telegram error: {exc}")


def _iter_mjpeg_frames(url: str):
    """Generator that yields decoded BGR frames from an MJPEG HTTP stream."""
    import urllib.request
    while _running:
        try:
            stream = urllib.request.urlopen(url, timeout=10)
            buf = b""
            while _running:
                buf += stream.read(4096)
                start = buf.find(b"\xff\xd8")
                end   = buf.find(b"\xff\xd9")
                if start != -1 and end != -1:
                    jpg = buf[start:end + 2]
                    buf = buf[end + 2:]
                    frame = cv2.imdecode(
                        np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR
                    )
                    if frame is not None:
                        yield frame
        except Exception as exc:
            print(f"[Surveillance] Stream error: {exc} — retrying in 2s")
            time.sleep(2.0)


def _capture_loop() -> None:
    global _latest_events, _frame_count, _person_detected, _running, _event_ttl

    print(f"[Surveillance] Connecting to stream: {STREAM_URL}")
    engine   = PoseEngine(model_complexity=1)
    detector = EventDetector(
        inactivity_threshold=30.0,
        cooldown=15.0,              # reduced from 120s — fire again after 15s
        eye_closed_threshold=0.18,
        eye_closed_seconds=3.0,     # reduced from 5s
    )
    print("[Surveillance] Capture loop started.")

    try:
        for frame in _iter_mjpeg_frames(STREAM_URL):
            if not _running:
                break

            pose_data = engine.process(frame)
            face_data = engine.process_face(frame)
            events    = detector.update(pose_data, face_data)
            serialised = [_serialise(e) for e in events]

            with _lock:
                # Only replace events if new ones arrived, or TTL has expired
                now = time.time()
                if serialised:
                    _latest_events = serialised
                    _event_ttl     = now + _EVENT_HOLD_SECONDS
                elif now >= _event_ttl:
                    _latest_events = []
                _frame_count    += 1
                _person_detected = pose_data.has_person

            if serialised:
                for e in serialised:
                    print(f"[Surveillance] EVENT: {e['event_type']} | {e['description']} ({e['confidence']:.0%})")
                    if e['event_type'] in _CRITICAL_EVENTS:
                        threading.Thread(
                            target=_send_telegram_alert,
                            args=(e['event_type'], e['description'], frame.copy()),
                            daemon=True,
                        ).start()

            time.sleep(0.033)   # ~30 fps cap
    finally:
        engine.close()
        print("[Surveillance] Capture loop stopped.")


# ---------------------------------------------------------------------------
# FastAPI lifecycle
# ---------------------------------------------------------------------------

@app.on_event("startup")
def _startup() -> None:
    global _running, _capture_thread
    _running = True
    _capture_thread = threading.Thread(target=_capture_loop, daemon=True)
    _capture_thread.start()


@app.on_event("shutdown")
def _shutdown() -> None:
    global _running
    _running = False


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> dict:
    with _lock:
        return {
            "status": "ok",
            "running": _running,
            "frames_processed": _frame_count,
            "person_detected": _person_detected,
        }


@app.get("/latest")
def latest_events() -> dict:
    """
    Returns the most-recent event batch.
    The Pi polls this endpoint (e.g. every 0.5 s).
    Response shape:
        {
            "person_detected": bool,
            "events": [ { event_type, confidence, timestamp, description, extra }, ... ]
        }
    """
    with _lock:
        return {
            "person_detected": _person_detected,
            "events": list(_latest_events),
        }


async def _sse_generator() -> AsyncGenerator[str, None]:
    """Yields SSE lines whenever new events arrive."""
    last_seen: list[dict] = []
    while _running:
        with _lock:
            current = list(_latest_events)
        if current != last_seen:
            last_seen = current
            payload = json.dumps({"person_detected": _person_detected, "events": current})
            yield f"data: {payload}\n\n"
        await asyncio.sleep(0.1)


@app.get("/stream")
def event_stream() -> StreamingResponse:
    """Server-Sent Events — connect once and receive a stream of event batches."""
    return StreamingResponse(
        _sse_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Direct run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    print("=" * 55)
    print("  Buddy Surveillance Server v1.0")
    print("  Endpoints:")
    print("    GET /health   — liveness check")
    print("    GET /latest   — poll latest events (JSON)")
    print("    GET /stream   — SSE event stream")
    print("=" * 55)
    uvicorn.run(app, host="0.0.0.0", port=8001)
