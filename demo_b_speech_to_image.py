"""
Demo B — Speech-to-Image
========================
Record a short clip from the USB mic, transcribe locally with Whisper,
send the text to OpenRouter (Flux 2 Klein 4B), and show the image fullscreen
on the TV.

Flow
----
  1. "PRESS SPACEBAR TO SPEAK"
  2. Recording (countdown + waveform)
  3. "TRANSCRIBING..."
  4. Show the transcript large for ~2 seconds
  5. Live point-render unique to this image (edges first, real colors)
     — streams partial frames when the model supports it
  6. Fullscreen image + prompt caption
  7. Spacebar resets to step 1

  If the API fails or takes longer than API_TIMEOUT_SEC, a local fallback
  image is shown instead of an error.

Keyboard
--------
    SPACE  Start recording / skip the rest of the live render / reset after the image
    T      Open / close the phrase × image table
    E      Empty the table (table view only)
    ESC    Close the table, or return to the launcher

    On the wait and result screens, click VIEW TABLE.
    In the table, click a row to view that image; EMPTY THE TABLE clears it.

Rehearse standalone:

    export OPENROUTER_API_KEY="your-key"
    python demo_b_speech_to_image.py
"""

from __future__ import annotations

import base64
import html
import io
import json
import math
import os
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Callable, Deque, List, Optional, Tuple

import numpy as np
import pygame
import requests

# ---------------------------------------------------------------------------
# CONFIG — venue tweaks live here
# ---------------------------------------------------------------------------

# Display
FULLSCREEN = True
WINDOW_SIZE = (1920, 1080)  # used only when FULLSCREEN is False
SHOW_TRANSCRIPT_SEC = 2.0

# Microphone / recording
RECORD_DURATION_SEC = 6.0
SAMPLE_RATE = 16000  # Whisper's native rate; we resample if the device refuses
MIC_DEVICE = None  # None = system default. Run `python -m sounddevice` to list.
MIC_CHANNELS = 1

# Whisper (smaller = faster. "base" is the live-event default; "small" if
# the room is noisy and you can spare ~1s extra.)
WHISPER_MODEL_SIZE = "base"
WHISPER_DEVICE = "cpu"  # faster-whisper does not use Apple MPS reliably
WHISPER_COMPUTE_TYPE = "int8"  # int8 on CPU is the low-latency sweet spot

# Image generation  (isolated in generate_image() so you can swap models/APIs)
OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/images"
# Klein 4B is the fastest Flux 2 on OpenRouter (~3s) — live-event default.
# gpt-image-1-mini is slower; flux.2-pro / flux.2-flex if you want more quality.
OPENROUTER_MODEL = "black-forest-labs/flux.2-klein-4b"
API_TIMEOUT_SEC = 15.0
API_KEY_ENV_VARS = ("OPENROUTER_API_KEY",)
ASPECT_RATIO = "16:9"  # matches a typical HDMI TV
OUTPUT_FORMAT = "jpeg"


def _load_dotenv() -> None:
    """Pick up OPENROUTER_API_KEY from a local .env (gitignored) if unset."""
    path = Path(__file__).resolve().parent / ".env"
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


_load_dotenv()

# Live point-render. The path is rebuilt from each image (edges, contrast,
# palette) — not a canned gold animation. STREAM_PARTIALS tries OpenRouter
# SSE so supporting models paint while they generate; Flux Klein cannot
# stream, so the unique reveal starts the moment the final frame arrives.
REVEAL_DURATION_SEC = 3.2
STREAM_PARTIALS = True

# Fallback art shown if the API errors / times out
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
FALLBACK_IMAGE_PATH = ASSETS_DIR / "fallback.png"
FALLBACK_MESSAGE = "Our AI is feeling shy, here's a backup masterpiece!"

# Phrase × image table (persists across runs)
HISTORY_DIR = Path(__file__).resolve().parent / "history"
HISTORY_JSON = HISTORY_DIR / "table.json"
HISTORY_IMAGES = HISTORY_DIR / "images"
HISTORY_HTML = HISTORY_DIR / "gallery.html"

# Theme (RGB) — dark stage, gold type, readable at 10–30 feet
COLOR_BG = (8, 12, 22)
COLOR_GOLD = (245, 197, 24)
COLOR_WHITE = (245, 245, 245)
COLOR_MUTED = (150, 158, 176)
COLOR_REC = (220, 48, 48)
COLOR_BAR = (245, 197, 24)

# States
WAIT = "wait"
RECORDING = "recording"
TRANSCRIBING = "transcribing"
SHOW_TEXT = "show_text"
GENERATING = "generating"
SHOW_IMAGE = "show_image"
HISTORY = "history"


# ---------------------------------------------------------------------------
# Image generation — SWAP THIS FUNCTION to use another API
# ---------------------------------------------------------------------------

def _api_key() -> str:
    for name in API_KEY_ENV_VARS:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def _decode_openrouter_image(item: dict) -> bytes:
    b64 = item.get("b64_json") or item.get("b64")
    if b64:
        if isinstance(b64, str) and b64.startswith("data:") and "," in b64:
            b64 = b64.split(",", 1)[1]
        return base64.b64decode(b64)
    url = item.get("url")
    if url:
        img_resp = requests.get(url, timeout=10)
        img_resp.raise_for_status()
        return img_resp.content
    raise RuntimeError(f"Unexpected image payload: {item!r}")


def _openrouter_headers(key: str) -> dict:
    return {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "X-Title": "Live Event Demo B",
    }


def _openrouter_error(response: requests.Response) -> str:
    detail = response.text[:400]
    try:
        err = response.json().get("error")
        if isinstance(err, dict):
            detail = err.get("message") or detail
        elif err:
            detail = str(err)
    except Exception:
        pass
    return f"OpenRouter HTTP {response.status_code}: {detail}"


def _is_openai_image(model: str) -> bool:
    m = model.lower()
    return m.startswith("openai/gpt-image") or (
        m.startswith("openai/gpt-5") and "image" in m
    )


def _payload_for_prompt(prompt: str) -> dict:
    payload = {
        "model": OPENROUTER_MODEL,
        "prompt": prompt,
    }
    # gpt-image-* rejects Flux-style fields (16:9, jpeg, n). OpenAI's
    # landscape options on OpenRouter are 1:1, 3:2, 2:3, auto.
    if _is_openai_image(OPENROUTER_MODEL):
        payload["aspect_ratio"] = "3:2"
    else:
        payload["aspect_ratio"] = ASPECT_RATIO
        payload["output_format"] = OUTPUT_FORMAT
        payload["n"] = 1
    return payload


def _generate_blocking(payload: dict, headers: dict) -> bytes:
    response = requests.post(
        OPENROUTER_ENDPOINT,
        json=payload,
        headers=headers,
        timeout=API_TIMEOUT_SEC,
    )
    if not response.ok:
        raise RuntimeError(_openrouter_error(response))
    data = response.json()
    images = data.get("data") or []
    if not images:
        raise RuntimeError(f"Unexpected API response: {data!r}")
    return _decode_openrouter_image(images[0])


def _read_sse_images(
    response: requests.Response,
    on_partial: Optional[Callable[[bytes], None]],
) -> bytes:
    final: Optional[bytes] = None
    last_partial: Optional[bytes] = None
    for raw in response.iter_lines(decode_unicode=True):
        if not raw:
            continue
        if not raw.startswith("data:"):
            continue
        data_str = raw[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            event = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        etype = event.get("type") or ""
        if etype == "error":
            err = event.get("error") or {}
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise RuntimeError(f"OpenRouter stream error: {msg or event!r}")
        blob = None
        if event.get("b64_json"):
            blob = _decode_openrouter_image(event)
        elif event.get("data"):
            try:
                blob = _decode_openrouter_image(event["data"][0])
            except Exception:
                blob = None
        if not blob:
            continue
        if etype.endswith("partial_image") or etype == "image_generation.partial_image":
            last_partial = blob
            if on_partial:
                on_partial(blob)
        elif etype.endswith("completed") or etype == "image_generation.completed":
            final = blob
    if final:
        return final
    if last_partial:
        return last_partial
    raise RuntimeError("OpenRouter stream ended without an image.")


# None = unknown; True/False remembered after the first request so a
# non-streaming model (Flux Klein) does not pay a 400 retry every time.
_STREAM_SUPPORTED: Optional[bool] = None


def _model_likely_streams(model: str) -> bool:
    m = model.lower()
    return m.startswith("openai/gpt-image") or (
        m.startswith("openai/gpt-5") and "image" in m
    )


def generate_image(
    prompt: str,
    on_partial: Optional[Callable[[bytes], None]] = None,
) -> bytes:
    """
    Call OpenRouter's image API and return JPEG/PNG bytes.

    When STREAM_PARTIALS is on and the model supports SSE, `on_partial` is
    called with each preview frame so the TV can paint in realtime.
    """
    key = _api_key()
    if not key:
        raise RuntimeError(
            "No API key. Set OPENROUTER_API_KEY in your environment."
        )

    payload = _payload_for_prompt(prompt)
    headers = _openrouter_headers(key)

    global _STREAM_SUPPORTED
    want_stream = bool(on_partial) and STREAM_PARTIALS and _STREAM_SUPPORTED is not False
    if not want_stream:
        return _generate_blocking(payload, headers)

    stream_payload = dict(payload)
    stream_payload["stream"] = True
    response = requests.post(
        OPENROUTER_ENDPOINT,
        json=stream_payload,
        headers=headers,
        stream=True,
        timeout=(5.0, API_TIMEOUT_SEC),
    )
    if response.status_code == 400:
        err = _openrouter_error(response)
        response.close()
        # A 400 about aspect_ratio / output_format is a bad payload, not
        # "this model cannot stream". Only skip SSE when the complaint is stream.
        looks_like_no_stream = "stream" in err.lower() and "aspect_ratio" not in err.lower()
        if looks_like_no_stream:
            _STREAM_SUPPORTED = False
            print("[demo B] Model does not stream partials; revealing from the final frame.")
        else:
            print(f"[demo B] Stream request failed; retrying without SSE. {err}")
        return _generate_blocking(payload, headers)
    if not response.ok:
        raise RuntimeError(_openrouter_error(response))

    ctype = (response.headers.get("Content-Type") or "").lower()
    if "event-stream" not in ctype:
        _STREAM_SUPPORTED = False
        data = response.json()
        images = data.get("data") or []
        if not images:
            raise RuntimeError(f"Unexpected API response: {data!r}")
        return _decode_openrouter_image(images[0])

    _STREAM_SUPPORTED = True
    return _read_sse_images(response, on_partial)


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------

def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or audio.size == 0:
        return audio.astype(np.float32)
    duration = audio.shape[0] / float(orig_sr)
    target_len = max(1, int(duration * target_sr))
    x_old = np.linspace(0.0, 1.0, audio.shape[0], endpoint=False)
    x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
    return np.interp(x_new, x_old, audio.astype(np.float32)).astype(np.float32)


class MicRecorder:
    """Non-blocking capture so the pygame loop can animate a waveform."""

    def __init__(self, samplerate: int, device, channels: int) -> None:
        self.requested_sr = samplerate
        self.actual_sr = samplerate
        self.device = device
        self.channels = channels
        self._chunks: List[np.ndarray] = []
        self.levels: Deque[float] = deque(maxlen=96)
        self._stream = None
        self._lock = threading.Lock()
        self.error: Optional[str] = None

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ARG002
        if status:
            # Overruns happen; don't crash the live show.
            pass
        mono = indata[:, 0].copy() if indata.ndim > 1 else indata.copy()
        rms = float(np.sqrt(np.mean(np.square(mono))) + 1e-9)
        with self._lock:
            self._chunks.append(mono)
            self.levels.append(rms)

    def start(self) -> None:
        import sounddevice as sd

        self._chunks = []
        self.levels.clear()
        self.error = None
        try:
            self.actual_sr = int(self.requested_sr)
            self._stream = sd.InputStream(
                samplerate=self.actual_sr,
                channels=self.channels,
                device=self.device,
                dtype="float32",
                blocksize=1024,
                callback=self._callback,
            )
            self._stream.start()
        except Exception:
            # Some USB mics refuse 16 kHz — fall back to 44.1 kHz and resample.
            try:
                self.actual_sr = 44100
                self._stream = sd.InputStream(
                    samplerate=self.actual_sr,
                    channels=self.channels,
                    device=self.device,
                    dtype="float32",
                    blocksize=1024,
                    callback=self._callback,
                )
                self._stream.start()
                print("[demo B] Mic does not support 16 kHz; recording at 44100 Hz.")
            except Exception as exc:
                self.error = str(exc)
                raise

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        with self._lock:
            if not self._chunks:
                return np.zeros(int(SAMPLE_RATE * 0.1), dtype=np.float32)
            audio = np.concatenate(self._chunks).astype(np.float32)
        return _resample(audio, self.actual_sr, SAMPLE_RATE)

    def snapshot_levels(self) -> List[float]:
        with self._lock:
            return list(self.levels)


def print_mic_help(exc: BaseException) -> None:
    print("=" * 64)
    print("ERROR: Could not open the microphone.")
    print(f"  {exc}")
    print()
    print("Quick fixes:")
    print("  • Plug in the USB mic / headset and set it as the system default.")
    print("  • Close Zoom / Meet / Discord — they often hog the input device.")
    print("  • List devices:  python -m sounddevice")
    print("  • Then set MIC_DEVICE to an integer index at the top of this file.")
    print("  macOS: System Settings → Privacy & Security → Microphone")
    print("         → enable Terminal / Python / Cursor.")
    print("  Windows: Settings → Privacy → Microphone → allow desktop apps.")
    print("  macOS also needs PortAudio (bundled with the sounddevice wheel).")
    print("=" * 64)


# ---------------------------------------------------------------------------
# Whisper
# ---------------------------------------------------------------------------

class Transcriber:
    """Loads once. Tries faster-whisper, then openai-whisper."""

    def __init__(self) -> None:
        self._impl: Optional[Callable[[np.ndarray], str]] = None
        self.backend = ""

    def load(self) -> None:
        try:
            from faster_whisper import WhisperModel

            model = WhisperModel(
                WHISPER_MODEL_SIZE,
                device=WHISPER_DEVICE,
                compute_type=WHISPER_COMPUTE_TYPE,
            )

            def _fw(audio: np.ndarray) -> str:
                segments, _info = model.transcribe(
                    audio,
                    language="en",
                    beam_size=1,  # greedy = lowest latency
                    vad_filter=True,
                )
                return " ".join(seg.text.strip() for seg in segments).strip()

            self._impl = _fw
            self.backend = f"faster-whisper/{WHISPER_MODEL_SIZE}"
            print(f"[demo B] STT backend: {self.backend}")
            return
        except Exception as exc:
            print(f"[demo B] faster-whisper unavailable ({exc}); trying openai-whisper…")

        try:
            import whisper

            model = whisper.load_model(WHISPER_MODEL_SIZE)

            def _ow(audio: np.ndarray) -> str:
                result = model.transcribe(audio, language="en", fp16=False)
                return (result.get("text") or "").strip()

            self._impl = _ow
            self.backend = f"openai-whisper/{WHISPER_MODEL_SIZE}"
            print(f"[demo B] STT backend: {self.backend}")
            return
        except Exception as exc:
            raise RuntimeError(
                "Could not load Whisper. Install faster-whisper "
                "(or openai-whisper as a fallback)."
            ) from exc

    def transcribe(self, audio: np.ndarray) -> str:
        if self._impl is None:
            raise RuntimeError("Transcriber.load() was not called.")
        # Guard against clipping / DC; Whisper likes ~[-1, 1] float32.
        peak = float(np.max(np.abs(audio)) + 1e-9)
        if peak > 1.0:
            audio = audio / peak
        return self._impl(audio)


# ---------------------------------------------------------------------------
# Pygame helpers
# ---------------------------------------------------------------------------

def _load_font(size: int, bold: bool = False) -> pygame.font.Font:
    for name in ("Arial", "Helvetica", "Segoe UI", "DejaVuSans", "FreeSans"):
        path = pygame.font.match_font(name, bold=bold)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.Font(None, size)


def _blit_center(screen: pygame.Surface, surf: pygame.Surface, y: int) -> None:
    x = (screen.get_width() - surf.get_width()) // 2
    screen.blit(surf, (x, y))


def wrap_text(text: str, font: pygame.font.Font, max_width: int) -> List[str]:
    words = text.split()
    if not words:
        return [""]
    lines: List[str] = []
    current = words[0]
    for word in words[1:]:
        trial = current + " " + word
        if font.size(trial)[0] <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def blit_wrapped(
    screen: pygame.Surface,
    text: str,
    font: pygame.font.Font,
    color,
    y: int,
    max_width: int,
    center: bool = True,
    line_gap: int = 10,
) -> int:
    """Draw wrapped text; returns the y coordinate under the last line."""
    lines = wrap_text(text, font, max_width)
    for line in lines:
        surf = font.render(line, True, color)
        if center:
            _blit_center(screen, surf, y)
        else:
            x = (screen.get_width() - max_width) // 2
            screen.blit(surf, (x, y))
        y += surf.get_height() + line_gap
    return y


def draw_spinner(screen: pygame.Surface, cx: int, cy: int, t: float, radius: int = 48) -> None:
    """Simple arc spinner — cheap and readable on a big TV."""
    start = t * 6.0
    rect = pygame.Rect(cx - radius, cy - radius, radius * 2, radius * 2)
    pygame.draw.arc(screen, COLOR_GOLD, rect, start, start + 4.2, 8)
    pygame.draw.circle(screen, (30, 36, 52), (cx, cy), radius - 14)


def draw_waveform(screen: pygame.Surface, levels: List[float], rect: pygame.Rect) -> None:
    if not levels:
        return
    n = len(levels)
    gap = 4
    bar_w = max(4, (rect.width - gap * (n - 1)) // max(n, 1))
    peak = max(max(levels), 0.02)
    for i, rms in enumerate(levels):
        h = max(6, int((rms / peak) * rect.height))
        x = rect.x + i * (bar_w + gap)
        y = rect.y + (rect.height - h)
        pygame.draw.rect(screen, COLOR_BAR, (x, y, bar_w, h), border_radius=3)


def surface_from_bytes(data: bytes, max_w: int, max_h: int) -> pygame.Surface:
    surf = pygame.image.load(io.BytesIO(data)).convert()
    w, h = surf.get_size()
    scale = min(max_w / w, max_h / h)
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return pygame.transform.smoothscale(surf, new_size)


def _plan_from_image(src: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a reveal order unique to this frame: strong edges first.

    `src` is pygame-style (width, height, 3). Returns xs, ys, radius maps
    for walking the picture as points of that image's own colors.
    """
    width, height = int(src.shape[0]), int(src.shape[1])
    gray = src.mean(axis=2).astype(np.float32)
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[1:-1, :] = gray[2:, :] - gray[:-2, :]
    gy[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    edge = np.hypot(gx, gy)
    edge /= float(edge.max()) + 1e-6
    lum = gray / 255.0
    # Seed from this image so two prompts never share a path, but the
    # same pixels replay stably if we ever rebuild the same frame.
    sample = src[:: max(1, width // 12), :: max(1, height // 12)]
    seed = int(sample.sum()) & 0x7FFFFFFF
    rng = np.random.default_rng(seed)
    score = edge * 2.4 + lum * 0.35 + rng.random(gray.shape, dtype=np.float32) * 0.12
    order = np.argsort(-score.ravel(), kind="mergesort")
    xs = (order // height).astype(np.int32)
    ys = (order % height).astype(np.int32)
    radius = np.clip(((1.0 - edge) * 8.0) + 1.0, 1, 10).astype(np.int32)
    return xs, ys, radius


class LivePointRenderer:
    """Paints each generated image as points, using that image's structure.

    Waiting for bytes: empty frame + spinner (no fake gold specks).
    Frame in hand: walk *this* picture's edges → flats, in its own colors.
    Streaming partials: ingest each preview so the TV updates in realtime.
    """

    def __init__(self, width: int, height: int) -> None:
        self.w = max(8, width)
        self.h = max(8, height)
        self.canvas = pygame.Surface((self.w, self.h)).convert()
        self.target: Optional[pygame.Surface] = None
        self._src: Optional[np.ndarray] = None
        self._xs: Optional[np.ndarray] = None
        self._ys: Optional[np.ndarray] = None
        self._radius: Optional[np.ndarray] = None
        self._i = 0
        self.t0 = 0.0
        self.target_t0: Optional[float] = None
        self.finished = False
        self.reset()

    def reset(self) -> None:
        self.canvas.fill((6, 8, 16))
        self.target = None
        self._src = None
        self._xs = None
        self._ys = None
        self._radius = None
        self._i = 0
        self.t0 = time.time()
        self.target_t0 = None
        self.finished = False

    def ingest(self, surf: pygame.Surface, *, final: bool = True) -> None:
        """Load a (partial or final) frame and rebuild the per-image plan."""
        if surf.get_size() != (self.w, self.h):
            surf = pygame.transform.smoothscale(surf, (self.w, self.h))
        first = self.target is None
        self.target = surf.convert()
        self._src = np.ascontiguousarray(pygame.surfarray.array3d(self.target))
        self._xs, self._ys, self._radius = _plan_from_image(self._src)
        self.finished = False
        if first:
            self._i = 0
            self.target_t0 = time.time()
            return
        # A newer preview/final: immediately restamp this frame's strongest
        # edges so the canvas tracks the realtime image, then keep filling.
        burst = min(int(self._xs.size * 0.08), 18000)
        self._stamp_range(0, burst)
        if final:
            self._i = burst
            self.target_t0 = time.time() - (REVEAL_DURATION_SEC * 0.08)

    def set_target(self, surf: pygame.Surface) -> None:
        self.ingest(surf, final=True)

    def finish_now(self) -> None:
        if self.target is not None:
            self.canvas.blit(self.target, (0, 0))
            self.finished = True

    def _stamp_range(self, start: int, end: int) -> None:
        if self._src is None or self._xs is None or self._ys is None:
            return
        end = min(end, int(self._xs.size))
        start = max(0, start)
        if end <= start:
            return
        xs = self._xs[start:end]
        ys = self._ys[start:end]
        src = self._src
        dst = pygame.surfarray.pixels3d(self.canvas)
        dst[xs, ys] = src[xs, ys]
        del dst
        # Early in the walk, fatten flat regions into visible points whose
        # size comes from this image's local smoothness (sky vs eyelashes).
        if self._radius is None:
            return
        n = end - start
        if n < 8:
            return
        step = max(1, n // 160)
        pick = slice(0, n, step)
        px = xs[pick]
        py = ys[pick]
        for x, y in zip(px.tolist(), py.tolist()):
            r = int(self._radius[x, y])
            if r <= 1:
                continue
            color = (int(src[x, y, 0]), int(src[x, y, 1]), int(src[x, y, 2]))
            pygame.draw.circle(self.canvas, color, (int(x), int(y)), r)

    def tick(self, now: float) -> None:
        if self.finished or self.target is None or self._xs is None:
            return
        n = int(self._xs.size)
        elapsed = now - (self.target_t0 or now)
        duration = max(0.2, REVEAL_DURATION_SEC)
        target_i = int(n * min(1.0, elapsed / duration))
        # Cap so a hitch can't dump the whole image in one frame.
        cap = max(6000, n // 24)
        end = min(n, self._i + cap, max(self._i + 1, target_i))
        self._stamp_range(self._i, end)
        self._i = end
        if self._i >= n:
            if self.target is not None:
                self.canvas.blit(self.target, (0, 0))
            self.finished = True

    def draw(
        self,
        screen: pygame.Surface,
        x: int,
        y: int,
        now: float,
    ) -> pygame.Rect:
        rect = self.canvas.get_rect(topleft=(x, y))
        frame = rect.inflate(8, 8)
        pygame.draw.rect(screen, (28, 34, 52), frame)
        pygame.draw.rect(screen, COLOR_GOLD, frame, 2)
        screen.blit(self.canvas, rect)
        if self.target is None:
            draw_spinner(screen, x + self.w // 2, y + self.h // 2, now, radius=36)
        return frame


def load_fallback_surface(max_w: int, max_h: int) -> pygame.Surface:
    if FALLBACK_IMAGE_PATH.exists():
        data = FALLBACK_IMAGE_PATH.read_bytes()
        try:
            return surface_from_bytes(data, max_w, max_h)
        except Exception as exc:
            print(f"[demo B] fallback.png unreadable ({exc}); drawing a placeholder.")
    surf = pygame.Surface((max_w, max_h))
    surf.fill((18, 24, 40))
    font = _load_font(64, bold=True)
    label = font.render("backup masterpiece", True, COLOR_GOLD)
    surf.blit(label, ((max_w - label.get_width()) // 2, max_h // 2 - 40))
    return surf


def _history_rows() -> List[dict]:
    if not HISTORY_JSON.exists():
        return []
    try:
        data = json.loads(HISTORY_JSON.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _write_gallery(rows: List[dict]) -> None:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    cards = []
    for row in reversed(rows):
        phrase = html.escape(str(row.get("phrase") or ""))
        when = html.escape(str(row.get("time") or ""))
        rel = Path(str(row.get("image") or "")).name
        note = " <em>(fallback)</em>" if row.get("fallback") else ""
        cards.append(
            "<tr>"
            f"<td style='white-space:nowrap;color:#969eb0'>{when}</td>"
            f"<td>{phrase}{note}</td>"
            f"<td><img src='images/{html.escape(rel)}' style='max-width:360px;height:auto'></td>"
            "</tr>"
        )
    body = "\n".join(cards) or "<tr><td colspan='3'>Table is empty.</td></tr>"
    HISTORY_HTML.write_text(
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>Speech-to-image table</title>"
        "<style>body{font-family:Arial,sans-serif;background:#080c16;color:#f5f5f5;"
        "margin:32px} table{border-collapse:collapse;width:100%}"
        "td,th{border-bottom:1px solid #28324a;padding:12px 16px;vertical-align:top;"
        "text-align:left} th{color:#f5c518}</style></head><body>"
        "<h1>Phrase × image</h1>"
        "<table><thead><tr><th>Time</th><th>Phrase</th><th>Image</th></tr></thead>"
        f"<tbody>{body}</tbody></table></body></html>",
        encoding="utf-8",
    )


def _save_history(rows: List[dict]) -> None:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_IMAGES.mkdir(parents=True, exist_ok=True)
    HISTORY_JSON.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_gallery(rows)


def history_add(phrase: str, image_bytes: bytes, *, fallback: bool = False) -> None:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_IMAGES.mkdir(parents=True, exist_ok=True)
    ext = ".png" if image_bytes[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    name = f"{stamp}_{int(time.time() * 1000) % 1000:03d}{ext}"
    path = HISTORY_IMAGES / name
    path.write_bytes(image_bytes)
    rows = _history_rows()
    rows.append(
        {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "phrase": phrase,
            "image": str(path.relative_to(HISTORY_DIR.parent)),
            "fallback": fallback,
        }
    )
    _save_history(rows)
    print(f"[demo B] Saved table row ({len(rows)}): {phrase!r}")


def history_empty() -> None:
    for row in _history_rows():
        rel = Path(str(row.get("image") or ""))
        path = rel if rel.is_absolute() else HISTORY_DIR.parent / rel
        try:
            path.unlink(missing_ok=True)
        except Exception:
            pass
    _save_history([])
    print("[demo B] Phrase × image table emptied.")


def _row_image_path(row: dict) -> Path:
    rel = Path(str(row.get("image") or ""))
    return rel if rel.is_absolute() else HISTORY_DIR.parent / rel


def draw_history_table(
    screen: pygame.Surface,
    fonts: dict,
    rows: List[dict],
    thumb_cache: dict,
    scroll: int,
    scale: float,
) -> pygame.Rect:
    """Returns the Empty-the-table button and clickable row rects."""
    w, h = screen.get_size()
    row_hits: List[Tuple[pygame.Rect, dict]] = []
    _blit_center(
        screen,
        fonts["title"].render("PHRASE  ×  IMAGE", True, COLOR_GOLD),
        int(h * 0.04),
    )
    if not rows:
        _blit_center(
            screen,
            fonts["body"].render("Table is empty", True, COLOR_MUTED),
            int(h * 0.42),
        )
    row_h = int(118 * scale)
    top = int(h * 0.14)
    bottom = int(h * 0.78)
    visible = max(1, (bottom - top) // row_h)
    scroll = max(0, min(scroll, max(0, len(rows) - visible)))
    shown = list(reversed(rows))[scroll : scroll + visible]
    pad = int(w * 0.06)
    thumb_w = int(200 * scale)
    thumb_h = int(112 * scale)
    for i, row in enumerate(shown):
        y = top + i * row_h
        rect = pygame.Rect(pad, y, w - pad * 2, row_h - 10)
        pygame.draw.rect(screen, (16, 22, 38), rect, border_radius=12)
        pygame.draw.rect(screen, (40, 50, 74), rect, width=2, border_radius=12)
        row_hits.append((rect, row))
        path = _row_image_path(row)
        key = str(path)
        if key not in thumb_cache and path.exists():
            try:
                thumb_cache[key] = surface_from_bytes(path.read_bytes(), thumb_w, thumb_h)
            except Exception:
                thumb_cache[key] = None
        thumb = thumb_cache.get(key)
        if thumb is not None:
            screen.blit(thumb, (rect.x + 16, rect.y + (rect.height - thumb.get_height()) // 2))
        phrase = str(row.get("phrase") or "")
        when = str(row.get("time") or "")
        text_x = rect.x + thumb_w + 36
        screen.blit(fonts["caption"].render(when, True, COLOR_MUTED), (text_x, rect.y + 16))
        max_text = rect.right - text_x - 20
        words = phrase.split()
        line = ""
        lines: List[str] = []
        for word in words or [""]:
            trial = (line + " " + word).strip()
            if fonts["body"].size(trial)[0] <= max_text:
                line = trial
            else:
                if line:
                    lines.append(line)
                line = word
        if line:
            lines.append(line)
        ty = rect.y + 48
        for line in lines[:2]:
            screen.blit(fonts["body"].render(line, True, COLOR_WHITE), (text_x, ty))
            ty += fonts["body"].get_height() + 4

    btn_w, btn_h = int(420 * scale), int(64 * scale)
    btn = pygame.Rect((w - btn_w) // 2, int(h * 0.82), btn_w, btn_h)
    pygame.draw.rect(screen, (48, 18, 18), btn, border_radius=12)
    pygame.draw.rect(screen, COLOR_REC, btn, width=3, border_radius=12)
    label = fonts["body"].render("EMPTY THE TABLE", True, COLOR_WHITE)
    screen.blit(
        label,
        (btn.centerx - label.get_width() // 2, btn.centery - label.get_height() // 2),
    )
    _blit_center(
        screen,
        fonts["hint"].render("T  close table   ·   E  empty   ·   scroll  ↑ ↓", True, COLOR_MUTED),
        int(h * 0.94),
    )
    return btn, row_hits


def draw_view_table_button(
    screen: pygame.Surface, fonts: dict, scale: float, count: int
) -> pygame.Rect:
    w, _h = screen.get_size()
    text = f"VIEW TABLE  ({count})" if count else "VIEW TABLE"
    surf = fonts["caption"].render(text, True, COLOR_BG)
    pad_x, pad_y = int(22 * scale), int(14 * scale)
    rect = pygame.Rect(0, 0, surf.get_width() + pad_x * 2, surf.get_height() + pad_y * 2)
    rect.topright = (w - int(28 * scale), int(24 * scale))
    pygame.draw.rect(screen, COLOR_GOLD, rect, border_radius=10)
    screen.blit(surf, (rect.x + pad_x, rect.y + pad_y))
    return rect


def draw_history_preview(
    screen: pygame.Surface,
    fonts: dict,
    row: dict,
    scale: float,
) -> None:
    w, h = screen.get_size()
    path = _row_image_path(row)
    if path.exists():
        try:
            img = surface_from_bytes(
                path.read_bytes(), int(w * 0.92), int(h * 0.70)
            )
            screen.blit(img, ((w - img.get_width()) // 2, int(h * 0.05)))
        except Exception:
            _blit_center(
                screen,
                fonts["body"].render("Could not open that image", True, COLOR_MUTED),
                int(h * 0.40),
            )
    phrase = str(row.get("phrase") or "")
    blit_wrapped(
        screen,
        phrase,
        fonts["caption"],
        COLOR_WHITE,
        int(h * 0.78),
        int(w * 0.86),
    )
    _blit_center(
        screen,
        fonts["hint"].render("click or ESC  ·  back to table", True, COLOR_MUTED),
        int(h * 0.94),
    )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def run() -> None:
    try:
        import sounddevice as sd  # noqa: F401  — imported for the device check
    except ImportError:
        print("ERROR: sounddevice is not installed. Run:  pip install -r requirements.txt")
        return

    try:
        import sounddevice as sd

        sd.check_input_settings(
            device=MIC_DEVICE,
            samplerate=SAMPLE_RATE,
            channels=MIC_CHANNELS,
        )
    except Exception as exc:
        # 16 kHz may be rejected even when the mic works — try a probe at 44.1.
        try:
            import sounddevice as sd

            sd.check_input_settings(
                device=MIC_DEVICE,
                samplerate=44100,
                channels=MIC_CHANNELS,
            )
        except Exception as exc2:
            print_mic_help(exc2 if str(exc2) else exc)
            return

    pygame.init()
    pygame.display.set_caption("Speech to Image")
    flags = pygame.FULLSCREEN if FULLSCREEN else 0
    size = (0, 0) if FULLSCREEN else WINDOW_SIZE
    try:
        screen = pygame.display.set_mode(size, flags)
    except pygame.error as exc:
        print(f"[demo B] Fullscreen failed ({exc}); using a window.")
        screen = pygame.display.set_mode(WINDOW_SIZE)

    w, h = screen.get_size()
    scale = max(h / 1080, 0.75)
    live_h = int(h * 0.78)
    live_w = min(int(w * 0.96), max(16, int(live_h * 16 / 9)))
    live_h = min(live_h, max(16, int(live_w * 9 / 16)))
    live_renderer = LivePointRenderer(live_w, live_h)
    live_x = (w - live_w) // 2
    live_y = int(h * 0.04)
    fonts = {
        "hero": _load_font(int(86 * scale), bold=True),
        "title": _load_font(int(56 * scale), bold=True),
        "body": _load_font(int(36 * scale)),
        "caption": _load_font(int(28 * scale)),
        "hint": _load_font(int(24 * scale)),
        "count": _load_font(int(160 * scale), bold=True),
    }

    # Loading screen while Whisper weights come off disk / Hugging Face.
    screen.fill(COLOR_BG)
    _blit_center(screen, fonts["title"].render("LOADING WHISPER…", True, COLOR_GOLD), int(h * 0.42))
    _blit_center(
        screen,
        fonts["caption"].render("First run downloads the model. This is normal.", True, COLOR_MUTED),
        int(h * 0.52),
    )
    pygame.display.flip()
    pygame.event.pump()

    transcriber = Transcriber()
    try:
        transcriber.load()
    except Exception as exc:
        print("=" * 64)
        print("ERROR: Whisper failed to load.")
        print(f"  {exc}")
        print("Install:  pip install faster-whisper")
        print("Fallback: pip install openai-whisper")
        print("=" * 64)
        pygame.quit()
        return

    if not _api_key():
        print("[demo B] WARNING: OPENROUTER_API_KEY is not set.")
        print("          Image generation will use the local fallback art.")

    recorder = MicRecorder(SAMPLE_RATE, MIC_DEVICE, MIC_CHANNELS)
    clock = pygame.time.Clock()
    state = WAIT
    t0 = time.time()
    transcript = ""
    used_fallback = False
    result_image: Optional[pygame.Surface] = None
    worker_error = ""
    events: Deque[Tuple[str, object]] = deque()
    skip_generate = False
    lock = threading.Lock()
    last_image_bytes: Optional[bytes] = None
    saved_this_round = False
    history_scroll = 0
    history_return = WAIT
    empty_btn = pygame.Rect(0, 0, 0, 0)
    view_btn = pygame.Rect(0, 0, 0, 0)
    history_row_hits: List[Tuple[pygame.Rect, dict]] = []
    history_preview: Optional[dict] = None
    thumb_cache: dict = {}

    def push_event(kind: str, payload) -> None:
        with lock:
            events.append((kind, payload))

    def start_transcribe(audio: np.ndarray) -> None:
        def _job() -> None:
            try:
                text = transcriber.transcribe(audio)
                push_event("transcript", text or "")
            except Exception as exc:
                traceback.print_exc()
                push_event("transcript_error", str(exc))

        threading.Thread(target=_job, daemon=True).start()

    def start_generate(prompt: str) -> None:
        def _job() -> None:
            try:
                def on_partial(data: bytes) -> None:
                    push_event("image_partial", data)

                data = generate_image(prompt, on_partial=on_partial)
                push_event("image", data)
            except Exception as exc:
                traceback.print_exc()
                push_event("image_error", str(exc))

        threading.Thread(target=_job, daemon=True).start()

    def apply_frame(data: bytes, *, final: bool) -> None:
        nonlocal result_image, used_fallback
        try:
            result_image = surface_from_bytes(data, live_w, live_h)
            used_fallback = False
        except Exception as exc:
            print(f"[demo B] Could not decode API image ({exc}); using fallback.")
            result_image = load_fallback_surface(live_w, live_h)
            used_fallback = True
            final = True
        live_renderer.ingest(result_image, final=final)

    print("[demo B] Ready. SPACE = record   T = table   ESC = menu")
    running = True

    try:
        while running:
            now = time.time()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEWHEEL and state == HISTORY:
                    history_scroll -= int(event.y)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if state == HISTORY and history_preview is not None:
                        history_preview = None
                    elif state == HISTORY and empty_btn.collidepoint(event.pos):
                        history_empty()
                        thumb_cache.clear()
                        history_preview = None
                    elif state == HISTORY:
                        for rect, row in history_row_hits:
                            if rect.collidepoint(event.pos):
                                history_preview = row
                                break
                    elif state in (WAIT, SHOW_IMAGE) and view_btn.collidepoint(event.pos):
                        history_return = state
                        history_scroll = 0
                        history_preview = None
                        state = HISTORY
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        if state == HISTORY and history_preview is not None:
                            history_preview = None
                        elif state == HISTORY:
                            state = history_return
                        else:
                            running = False
                    elif event.key == pygame.K_t:
                        if state == HISTORY:
                            history_preview = None
                            state = history_return
                        elif state in (WAIT, SHOW_IMAGE):
                            history_return = state
                            history_scroll = 0
                            history_preview = None
                            state = HISTORY
                    elif event.key == pygame.K_e and state == HISTORY:
                        history_empty()
                        thumb_cache.clear()
                        history_preview = None
                    elif event.key == pygame.K_UP and state == HISTORY:
                        history_scroll = max(0, history_scroll - 1)
                    elif event.key == pygame.K_DOWN and state == HISTORY:
                        history_scroll += 1
                    elif event.key == pygame.K_SPACE:
                        if state == HISTORY:
                            continue
                        if state == WAIT:
                            try:
                                recorder.start()
                            except Exception as exc:
                                print_mic_help(exc)
                                continue
                            state = RECORDING
                            t0 = now
                            transcript = ""
                            used_fallback = False
                            result_image = None
                            worker_error = ""
                            skip_generate = False
                            saved_this_round = False
                            last_image_bytes = None
                            live_renderer.reset()
                        elif state == GENERATING and live_renderer.target is not None:
                            live_renderer.finish_now()
                        elif state == SHOW_IMAGE:
                            state = WAIT
                            transcript = ""
                            result_image = None
                            used_fallback = False

            # Pull background-thread results without blocking the UI.
            batch: List[Tuple[str, object]] = []
            with lock:
                while events:
                    batch.append(events.popleft())

            for kind, payload in batch:
                if kind == "transcript":
                    transcript = (payload or "").strip()
                    if not transcript:
                        transcript = "(didn't catch that — try speaking a little louder)"
                        skip_generate = True
                    else:
                        skip_generate = False
                        print(f"[demo B] Transcript: {transcript}")
                    state = SHOW_TEXT
                    t0 = now
                elif kind == "transcript_error":
                    worker_error = payload
                    transcript = "Transcription hiccup. Try one more time."
                    skip_generate = True
                    state = SHOW_TEXT
                    t0 = now
                elif kind == "image_partial":
                    apply_frame(payload, final=False)
                elif kind == "image":
                    apply_frame(payload, final=True)
                    last_image_bytes = payload
                    if transcript and not saved_this_round:
                        history_add(transcript, payload, fallback=False)
                        saved_this_round = True
                        thumb_cache.clear()
                elif kind == "image_error":
                    print(f"[demo B] Image API failed: {payload}")
                    result_image = load_fallback_surface(live_w, live_h)
                    used_fallback = True
                    live_renderer.ingest(result_image, final=True)
                    if transcript and not saved_this_round:
                        fb = (
                            FALLBACK_IMAGE_PATH.read_bytes()
                            if FALLBACK_IMAGE_PATH.exists()
                            else b""
                        )
                        if fb:
                            history_add(transcript, fb, fallback=True)
                            saved_this_round = True
                            thumb_cache.clear()

            # Auto-stop recording after RECORD_DURATION_SEC.
            if state == RECORDING and (now - t0) >= RECORD_DURATION_SEC:
                audio = recorder.stop()
                state = TRANSCRIBING
                t0 = now
                start_transcribe(audio)

            # Hold transcript, then kick off generation (or return to idle).
            if state == SHOW_TEXT and (now - t0) >= SHOW_TRANSCRIPT_SEC:
                if skip_generate or not transcript:
                    state = WAIT
                else:
                    state = GENERATING
                    t0 = now
                    live_renderer.reset()
                    start_generate(transcript)

            # Live point-render ticks even before we paint, so the frame
            # that finishes the reveal can show the photo immediately.
            if state == GENERATING:
                live_renderer.tick(now)
                if live_renderer.finished:
                    result_image = live_renderer.canvas.copy()
                    state = SHOW_IMAGE

            # ----- draw ---------------------------------------------------------
            screen.fill(COLOR_BG)
            cx, cy = w // 2, h // 2
            view_btn = pygame.Rect(0, 0, 0, 0)

            if state == WAIT:
                _blit_center(
                    screen,
                    fonts["hero"].render("PRESS SPACEBAR TO SPEAK", True, COLOR_WHITE),
                    int(h * 0.40),
                )
                _blit_center(
                    screen,
                    fonts["body"].render(
                        f"We'll record {int(RECORD_DURATION_SEC)} seconds  ·  then paint what you said",
                        True,
                        COLOR_MUTED,
                    ),
                    int(h * 0.54),
                )
                _blit_center(
                    screen,
                    fonts["hint"].render(
                        "T  phrase table    ·    ESC returns to the menu",
                        True,
                        COLOR_MUTED,
                    ),
                    int(h * 0.88),
                )
                view_btn = draw_view_table_button(
                    screen, fonts, scale, len(_history_rows())
                )

            elif state == RECORDING:
                remaining = max(0.0, RECORD_DURATION_SEC - (now - t0))
                count = str(max(1, math.ceil(remaining)))
                pygame.draw.circle(screen, COLOR_REC, (80, 80), 22)
                _blit_center(
                    screen,
                    fonts["title"].render("RECORDING", True, COLOR_REC),
                    int(h * 0.16),
                )
                _blit_center(
                    screen,
                    fonts["count"].render(count, True, COLOR_WHITE),
                    int(h * 0.28),
                )
                wave_rect = pygame.Rect(int(w * 0.18), int(h * 0.62), int(w * 0.64), int(h * 0.16))
                pygame.draw.rect(screen, (16, 22, 38), wave_rect, border_radius=12)
                draw_waveform(screen, recorder.snapshot_levels(), wave_rect.inflate(-24, -24))
                _blit_center(
                    screen,
                    fonts["hint"].render("Speak clearly toward the mic", True, COLOR_MUTED),
                    int(h * 0.86),
                )

            elif state == TRANSCRIBING:
                draw_spinner(screen, cx, int(h * 0.38), now)
                _blit_center(
                    screen,
                    fonts["title"].render("TRANSCRIBING…", True, COLOR_GOLD),
                    int(h * 0.52),
                )
                _blit_center(
                    screen,
                    fonts["caption"].render("Turning your voice into words", True, COLOR_MUTED),
                    int(h * 0.62),
                )

            elif state == SHOW_TEXT:
                _blit_center(
                    screen,
                    fonts["caption"].render("YOU SAID", True, COLOR_GOLD),
                    int(h * 0.22),
                )
                blit_wrapped(
                    screen,
                    f"“{transcript}”",
                    fonts["title"],
                    COLOR_WHITE,
                    int(h * 0.36),
                    int(w * 0.80),
                )

            elif state == GENERATING:
                frame = live_renderer.draw(screen, live_x, live_y, now)
                caption_y = frame.bottom + int(14 * scale)
                _blit_center(
                    screen,
                    fonts["caption"].render("RENDERING…", True, COLOR_GOLD),
                    caption_y,
                )
                blit_wrapped(
                    screen,
                    transcript,
                    fonts["hint"],
                    COLOR_MUTED,
                    caption_y + int(36 * scale),
                    int(w * 0.80),
                )
                if live_renderer.target is not None:
                    _blit_center(
                        screen,
                        fonts["hint"].render("SPACE  ·  skip to the photo", True, COLOR_MUTED),
                        int(h * 0.94),
                    )

            elif state == SHOW_IMAGE and result_image is not None:
                img_x = (w - result_image.get_width()) // 2
                img_y = int(h * 0.04)
                screen.blit(result_image, (img_x, img_y))
                caption_y = img_y + result_image.get_height() + int(18 * scale)
                if used_fallback:
                    _blit_center(
                        screen,
                        fonts["body"].render(FALLBACK_MESSAGE, True, COLOR_GOLD),
                        caption_y,
                    )
                    caption_y += int(48 * scale)
                blit_wrapped(
                    screen,
                    transcript,
                    fonts["caption"],
                    COLOR_WHITE,
                    caption_y,
                    int(w * 0.86),
                )
                _blit_center(
                    screen,
                    fonts["hint"].render(
                        "SPACEBAR  ·  go again     T  phrase table",
                        True,
                        COLOR_MUTED,
                    ),
                    int(h * 0.94),
                )
                view_btn = draw_view_table_button(
                    screen, fonts, scale, len(_history_rows())
                )

            elif state == HISTORY:
                if history_preview is not None:
                    draw_history_preview(screen, fonts, history_preview, scale)
                    empty_btn = pygame.Rect(0, 0, 0, 0)
                    history_row_hits = []
                else:
                    empty_btn, history_row_hits = draw_history_table(
                        screen,
                        fonts,
                        _history_rows(),
                        thumb_cache,
                        history_scroll,
                        scale,
                    )

            pygame.display.flip()
            clock.tick(60)
    finally:
        try:
            recorder.stop()
        except Exception:
            pass
        pygame.quit()
        print("[demo B] Closed.")


if __name__ == "__main__":
    run()