"""
Localhost web UI for both live-event demos.

Run on the venue laptop, then open Chrome:

    python web_app.py

    http://127.0.0.1:8000

Camera and mic are requested by the browser (easier on a laptop that is
not yours than Terminal privacy prompts). YOLO + Whisper still run in
this Python process. Demo B still needs OPENROUTER_API_KEY.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import random
import socket
import sys
import threading
import time
import traceback
import wave
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Optional, Tuple

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.cors import CORSMiddleware

import demo_a_selector as demo_a
import demo_b_speech_to_image as demo_b

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "web" / "static"
ASSETS_DIR = ROOT / "assets"

HOST = "127.0.0.1"
PORT = 8000

PersonMap = Dict[int, Tuple[float, float, float, float]]  # id -> norm box

_yolo = None
_yolo_lock = threading.Lock()
_transcriber: Optional[demo_b.Transcriber] = None
_transcribe_lock = threading.Lock()
_status = {
    "yolo": False,
    "whisper": False,
    "yolo_error": "",
    "whisper_error": "",
    "whisper_backend": "",
}


def load_dotenv() -> None:
    path = ROOT / ".env"
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _lan_ip() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except Exception:
        return "unknown"
    finally:
        sock.close()


def _fallback_bytes() -> bytes:
    path = demo_b.FALLBACK_IMAGE_PATH
    if path.exists():
        return path.read_bytes()
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[:] = (18, 24, 40)
    cv2.putText(
        img,
        "backup masterpiece",
        (280, 380),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.8,
        (24, 197, 245),
        3,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Could not build fallback image.")
    return buf.tobytes()


def _wav_to_float32(data: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(data), "rb") as wf:
        channels = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise RuntimeError(f"Unsupported WAV sample width: {sw}")
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return demo_b._resample(audio, sr, demo_b.SAMPLE_RATE)


def _norm_people(people: demo_a.PersonMap, width: int, height: int) -> PersonMap:
    out: PersonMap = {}
    for tid, (x1, y1, x2, y2) in people.items():
        out[int(tid)] = (
            x1 / width,
            y1 / height,
            x2 / width,
            y2 / height,
        )
    return out


def _reset_tracker() -> None:
    """Drop ByteTrack state so a new browser session starts with fresh IDs.

    Must delete the attribute (not assign []). Ultralytics sees an empty list,
    skips re-init because persist=True, then crashes on trackers[0].
    """
    if _yolo is None:
        return
    try:
        predictor = getattr(_yolo, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            del predictor.trackers
    except Exception:
        try:
            _yolo.predictor = None
        except Exception:
            pass


def _people_from_result(result) -> demo_a.PersonMap:
    people = demo_a.parse_people(result)
    if people:
        return people
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return {}
    xyxy = boxes.xyxy.cpu().numpy()
    return {i + 1: tuple(int(v) for v in xy) for i, xy in enumerate(xyxy)}


def _track_frame(frame: np.ndarray) -> demo_a.PersonMap:
    global _yolo
    if _yolo is None:
        return {}
    kwargs = dict(
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        conf=demo_a.YOLO_CONFIDENCE,
        imgsz=demo_a.YOLO_IMGSZ,
        verbose=False,
    )
    if demo_a.YOLO_DEVICE:
        kwargs["device"] = demo_a.YOLO_DEVICE
    with _yolo_lock:
        predictor = getattr(_yolo, "predictor", None)
        if predictor is not None and not getattr(predictor, "trackers", None):
            if hasattr(predictor, "trackers"):
                del predictor.trackers
        try:
            results = _yolo.track(frame, **kwargs)
        except IndexError:
            _yolo.predictor = None
            results = _yolo.track(frame, **kwargs)
        except Exception:
            predict_kwargs = dict(
                classes=[0],
                conf=demo_a.YOLO_CONFIDENCE,
                imgsz=demo_a.YOLO_IMGSZ,
                verbose=False,
            )
            if demo_a.YOLO_DEVICE:
                predict_kwargs["device"] = demo_a.YOLO_DEVICE
            results = _yolo.predict(frame, **predict_kwargs)
    if not results:
        return {}
    return _people_from_result(results[0])


class SelectorSession:
    def __init__(self) -> None:
        self.state = demo_a.STATE_IDLE
        self.winner_id: Optional[int] = None
        self.highlight_id: Optional[int] = None
        self.scan_deadline = 0.0
        self.frames_on_highlight = 0
        self.last_seen_winner = 0.0
        self.last_winner_box: Optional[Tuple[float, float, float, float]] = None
        self.flash = False
        self.people: PersonMap = {}

    def command(self, cmd: str) -> None:
        if cmd in ("scan", "reset"):
            self.state = demo_a.STATE_SCANNING
            self.winner_id = None
            self.highlight_id = None
            self.frames_on_highlight = demo_a.SCAN_CYCLE_FRAMES
            self.scan_deadline = time.time() + demo_a.SCAN_DURATION_SEC
            self.flash = False
            print(f"[web A] {'Reset + re-scan' if cmd == 'reset' else 'Scanning'}…")

    def step(self, people: PersonMap, now: float) -> dict:
        self.people = people
        count = len(people)

        if self.state == demo_a.STATE_SCANNING:
            if count == 0:
                self.highlight_id = None
            else:
                ids = list(people.keys())
                self.frames_on_highlight += 1
                if (
                    self.highlight_id not in people
                    or self.frames_on_highlight >= demo_a.SCAN_CYCLE_FRAMES
                ):
                    candidates = [i for i in ids if i != self.highlight_id] or ids
                    self.highlight_id = random.choice(candidates)
                    self.frames_on_highlight = 0
            if now >= self.scan_deadline:
                if count == 0:
                    self.state = demo_a.STATE_IDLE
                    self.winner_id = None
                    self.highlight_id = None
                else:
                    if self.highlight_id in people:
                        self.winner_id = self.highlight_id
                    else:
                        self.winner_id = random.choice(list(people.keys()))
                    self.last_seen_winner = now
                    self.last_winner_box = people.get(self.winner_id)
                    self.flash = True
                    self.state = demo_a.STATE_LOCKED
                    print(f"[web A] WINNER track id = {self.winner_id}")

        elif self.state == demo_a.STATE_LOCKED and self.winner_id is not None:
            if self.winner_id in people:
                self.last_seen_winner = now
                self.last_winner_box = people[self.winner_id]

        lost = False
        if (
            self.state == demo_a.STATE_LOCKED
            and self.winner_id is not None
            and self.winner_id not in people
            and (now - self.last_seen_winner) > demo_a.LOST_TRACK_TIMEOUT_SEC
        ):
            lost = True

        payload = {
            "state": self.state,
            "count": count,
            "people": [
                {"id": tid, "box": list(box)} for tid, box in people.items()
            ],
            "highlight_id": self.highlight_id,
            "winner_id": self.winner_id,
            "lost": lost,
            "last_winner_box": list(self.last_winner_box)
            if self.last_winner_box is not None
            else None,
            "flash": self.flash,
        }
        self.flash = False
        return payload


def _preload_models() -> None:
    global _yolo, _transcriber
    print("[web] Loading YOLOv8n (first run downloads yolov8n.pt)…")
    try:
        from ultralytics import YOLO

        _yolo = YOLO(demo_a.YOLO_MODEL_PATH)
        _status["yolo"] = True
        print("[web] YOLO ready.")
    except Exception as exc:
        _status["yolo_error"] = str(exc)
        print(f"[web] YOLO failed: {exc}")

    print("[web] Loading Whisper (first run downloads the model)…")
    try:
        transcriber = demo_b.Transcriber()
        transcriber.load()
        _transcriber = transcriber
        _status["whisper"] = True
        _status["whisper_backend"] = transcriber.backend
        print(f"[web] Whisper ready ({transcriber.backend}).")
    except Exception as exc:
        _status["whisper_error"] = str(exc)
        print(f"[web] Whisper failed: {exc}")


def _wait_flag(name: str, error_key: str, timeout: float = 180.0) -> None:
    t0 = time.time()
    while not _status[name]:
        err = _status[error_key]
        if err:
            raise RuntimeError(err)
        if time.time() - t0 > timeout:
            raise RuntimeError(f"{name} is still loading — try again in a moment.")
        time.sleep(0.15)


load_dotenv()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_preload_models, daemon=True).start()
    if not demo_b._api_key():
        print("[web] WARNING: OPENROUTER_API_KEY is not set.")
        print("      Put it in a .env file or export it. Demo B will use fallback art.")
    yield


app = FastAPI(title="Live Event Demos", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {
        "yolo": _status["yolo"],
        "whisper": _status["whisper"],
        "yolo_error": _status["yolo_error"],
        "whisper_error": _status["whisper_error"],
        "whisper_backend": _status["whisper_backend"],
        "api_key": bool(demo_b._api_key()),
        "record_sec": demo_b.RECORD_DURATION_SEC,
        "show_text_sec": demo_b.SHOW_TRANSCRIPT_SEC,
        "reveal_sec": demo_b.REVEAL_DURATION_SEC,
    }


class PromptBody(BaseModel):
    prompt: str


@app.post("/api/transcribe")
async def transcribe(file: UploadFile = File(...)) -> JSONResponse:
    try:
        await asyncio.to_thread(_wait_flag, "whisper", "whisper_error")
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)
    data = await file.read()
    if not data:
        return JSONResponse({"error": "Empty audio."}, status_code=400)

    def _job() -> str:
        assert _transcriber is not None
        audio = _wav_to_float32(data)
        with _transcribe_lock:
            return _transcriber.transcribe(audio)

    try:
        text = await asyncio.to_thread(_job)
    except Exception as exc:
        traceback.print_exc()
        return JSONResponse({"error": str(exc)}, status_code=500)
    text = (text or "").strip()
    print(f"[web B] Transcript: {text or '(empty)'}")
    return JSONResponse({"text": text})


@app.post("/api/generate")
async def generate(body: PromptBody):
    prompt = (body.prompt or "").strip()
    if not prompt:
        return JSONResponse({"error": "Empty prompt."}, status_code=400)

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def push(kind: str, payload) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, (kind, payload))

    def on_partial(data: bytes) -> None:
        push("partial", data)

    def _job() -> None:
        try:
            data = demo_b.generate_image(prompt, on_partial=on_partial)
            push("done", data)
        except Exception as exc:
            traceback.print_exc()
            print(f"[web B] Image API failed: {exc}")
            try:
                push("fallback", _fallback_bytes())
            except Exception as exc2:
                push("error", str(exc2))

    threading.Thread(target=_job, daemon=True).start()

    async def lines():
        while True:
            kind, payload = await queue.get()
            if kind == "error":
                yield json.dumps({"type": "error", "error": str(payload)}) + "\n"
                return
            b64 = base64.b64encode(payload).decode("ascii")
            used_fallback = kind == "fallback"
            event = "done" if kind in ("done", "fallback") else "partial"
            yield json.dumps(
                {
                    "type": event,
                    "image": b64,
                    "fallback": used_fallback,
                    "message": demo_b.FALLBACK_MESSAGE if used_fallback else "",
                }
            ) + "\n"
            if event == "done":
                return

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.websocket("/ws/selector")
async def selector_ws(ws: WebSocket) -> None:
    await ws.accept()
    await ws.send_json({"status": "loading", "state": "idle", "count": 0, "people": []})
    try:
        await asyncio.to_thread(_wait_flag, "yolo", "yolo_error")
    except RuntimeError as exc:
        await ws.send_json({"error": str(exc)})
        await ws.close()
        return
    await ws.send_json({"status": "ready", "state": "idle", "count": 0, "people": []})

    session = SelectorSession()
    _reset_tracker()
    print("[web A] Selector connected.")
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            text = msg.get("text")
            if text:
                try:
                    data = json.loads(text)
                except json.JSONDecodeError:
                    continue
                session.command(str(data.get("cmd") or ""))
                await ws.send_json(session.step(session.people, time.time()))
                continue
            raw = msg.get("bytes")
            if not raw:
                continue
            arr = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue
            h, w = frame.shape[:2]
            try:
                people = await asyncio.to_thread(_track_frame, frame)
            except Exception as exc:
                print(f"[web A] tracker error (continuing): {exc}")
                people = {}
            await ws.send_json(
                session.step(_norm_people(people, w, h), time.time())
            )
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        print(f"[web A] websocket error: {exc}")
    print("[web A] Selector disconnected.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Event Demos — localhost web UI")
    parser.add_argument("--host", default=HOST, help="Bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument(
        "--lan",
        action="store_true",
        help="Bind 0.0.0.0 so other devices on Wi-Fi can try the page "
        "(camera/mic still need a secure origin — prefer localhost on this laptop)",
    )
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open Chrome")
    args = parser.parse_args()
    host = "0.0.0.0" if args.lan else args.host

    url = f"http://127.0.0.1:{args.port}"
    print("=" * 64, flush=True)
    print(" Live Event Demos — localhost", flush=True)
    print(flush=True)
    print(f"   Open on this laptop:  {url}", flush=True)
    if args.lan:
        print(
            f"   LAN (no camera unless HTTPS):  http://{_lan_ip()}:{args.port}",
            flush=True,
        )
    print(flush=True)
    print("   Allow camera + microphone when Chrome asks.", flush=True)
    print("   Demo B: set OPENROUTER_API_KEY or put it in .env", flush=True)
    print("=" * 64, flush=True)

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    import uvicorn

    uvicorn.run(app, host=host, port=args.port, log_level="info")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[web] Goodbye.")
        sys.exit(0)
