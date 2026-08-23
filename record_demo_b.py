"""
Record a short WhatsApp-ready MP4 of Demo B's real UI.

Uses the dummy SDL driver (no fullscreen takeover). Prefers a cached
Flux frame at assets/demo_b_sample.jpg; pass --fresh to regenerate.

    python record_demo_b.py
    python record_demo_b.py --prompt "a tiger made of neon in the rain"
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame

import demo_b_speech_to_image as demo_b

W, H = 1280, 720
FPS = 30
SAMPLE_PATH = demo_b.ASSETS_DIR / "demo_b_sample.jpg"
DEFAULT_PROMPT = "a golden robot on a concert stage"
DEFAULT_OUT = Path(__file__).resolve().parent / "demo_b.mp4"

# Snappy timings for a ~17s shareable clip (seconds)
WAIT_SEC = 1.8
RECORD_SEC = 4.0
TRANSCRIBE_SEC = 1.4
SHOW_TEXT_SEC = 2.2
SPIN_SEC = 0.7
HOLD_IMAGE_SEC = 3.6


def _fonts(h: int) -> dict:
    scale = max(h / 1080, 0.75)
    return {
        "hero": demo_b._load_font(int(86 * scale), bold=True),
        "title": demo_b._load_font(int(56 * scale), bold=True),
        "body": demo_b._load_font(int(36 * scale)),
        "caption": demo_b._load_font(int(28 * scale)),
        "hint": demo_b._load_font(int(24 * scale)),
        "count": demo_b._load_font(int(160 * scale), bold=True),
    }


def _speech_levels(elapsed: float, n: int = 64) -> list[float]:
    """Speech-shaped bars that fill in from the left as recording proceeds."""
    filled = max(8, int(n * min(1.0, elapsed / max(RECORD_SEC, 0.01))))
    levels: list[float] = []
    for i in range(filled):
        env = 0.18 + 0.82 * abs(math.sin(elapsed * 4.1 + i * 0.04))
        env *= 0.45 + 0.55 * abs(math.sin(elapsed * 1.6))
        bar = env * (0.3 + 0.7 * abs(math.sin(elapsed * 13.0 + i * 0.41)))
        levels.append(bar)
    return levels


def _load_image_bytes(prompt: str, fresh: bool) -> tuple[bytes, bool]:
    if SAMPLE_PATH.exists() and not fresh:
        print(f"[record] using cached {SAMPLE_PATH}")
        return SAMPLE_PATH.read_bytes(), False
    print(f"[record] generating: {prompt}")
    try:
        data = demo_b.generate_image(prompt)
        SAMPLE_PATH.write_bytes(data)
        print(f"[record] saved {SAMPLE_PATH} ({len(data)} bytes)")
        return data, False
    except Exception as exc:
        print(f"[record] API failed ({exc}); using fallback art.")
        return demo_b.FALLBACK_IMAGE_PATH.read_bytes(), True


def _open_ffmpeg(path: Path) -> subprocess.Popen:
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=channel_layout=stereo:sample_rate=44100",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-c:a",
        "aac",
        "-shortest",
        "-movflags",
        "+faststart",
        str(path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _write_frame(proc: subprocess.Popen, screen: pygame.Surface) -> None:
    arr = np.transpose(pygame.surfarray.array3d(screen), (1, 0, 2))
    assert proc.stdin is not None
    proc.stdin.write(np.ascontiguousarray(arr, dtype=np.uint8).tobytes())


def record(prompt: str, out_path: Path, fresh: bool) -> None:
    pygame.init()
    pygame.display.set_caption("Speech to Image")
    screen = pygame.display.set_mode((W, H))
    w, h = screen.get_size()
    scale = max(h / 1080, 0.75)
    fonts = _fonts(h)

    live_h = int(h * 0.78)
    live_w = min(int(w * 0.96), max(16, int(live_h * 16 / 9)))
    live_h = min(live_h, max(16, int(live_w * 9 / 16)))
    live_renderer = demo_b.LivePointRenderer(live_w, live_h)
    live_x = (w - live_w) // 2
    live_y = int(h * 0.04)

    image_bytes, used_fallback = _load_image_bytes(prompt, fresh)
    result_image = demo_b.surface_from_bytes(image_bytes, live_w, live_h)
    transcript = prompt

    t_wait = WAIT_SEC
    t_rec = t_wait + RECORD_SEC
    t_stt = t_rec + TRANSCRIBE_SEC
    t_text = t_stt + SHOW_TEXT_SEC
    t_spin = t_text + SPIN_SEC
    t_reveal = t_spin + demo_b.REVEAL_DURATION_SEC
    t_end = t_reveal + HOLD_IMAGE_SEC

    ingested = False
    finished_copy = None
    proc = _open_ffmpeg(out_path)
    total_frames = int(round(t_end * FPS))
    t0 = time.time()

    print(f"[record] writing {out_path}  ({t_end:.1f}s @ {FPS} fps, {total_frames} frames)")
    try:
        for frame_i in range(total_frames):
            elapsed = frame_i / float(FPS)
            now = t0 + elapsed
            pygame.event.pump()

            screen.fill(demo_b.COLOR_BG)
            cx = w // 2

            if elapsed < t_wait:
                demo_b._blit_center(
                    screen,
                    fonts["hero"].render("PRESS SPACEBAR TO SPEAK", True, demo_b.COLOR_WHITE),
                    int(h * 0.40),
                )
                demo_b._blit_center(
                    screen,
                    fonts["body"].render(
                        f"We'll record {int(RECORD_SEC)} seconds  ·  then paint what you said",
                        True,
                        demo_b.COLOR_MUTED,
                    ),
                    int(h * 0.54),
                )
                demo_b._blit_center(
                    screen,
                    fonts["hint"].render("ESC returns to the menu", True, demo_b.COLOR_MUTED),
                    int(h * 0.88),
                )

            elif elapsed < t_rec:
                rec_elapsed = elapsed - t_wait
                remaining = max(0.0, RECORD_SEC - rec_elapsed)
                count = str(max(1, math.ceil(remaining)))
                pygame.draw.circle(screen, demo_b.COLOR_REC, (80, 80), 22)
                demo_b._blit_center(
                    screen,
                    fonts["title"].render("RECORDING", True, demo_b.COLOR_REC),
                    int(h * 0.16),
                )
                demo_b._blit_center(
                    screen,
                    fonts["count"].render(count, True, demo_b.COLOR_WHITE),
                    int(h * 0.28),
                )
                wave_rect = pygame.Rect(int(w * 0.18), int(h * 0.62), int(w * 0.64), int(h * 0.16))
                pygame.draw.rect(screen, (16, 22, 38), wave_rect, border_radius=12)
                demo_b.draw_waveform(
                    screen,
                    _speech_levels(rec_elapsed),
                    wave_rect.inflate(-24, -24),
                )
                demo_b._blit_center(
                    screen,
                    fonts["hint"].render("Speak clearly toward the mic", True, demo_b.COLOR_MUTED),
                    int(h * 0.86),
                )

            elif elapsed < t_stt:
                demo_b.draw_spinner(screen, cx, int(h * 0.38), now)
                demo_b._blit_center(
                    screen,
                    fonts["title"].render("TRANSCRIBING…", True, demo_b.COLOR_GOLD),
                    int(h * 0.52),
                )
                demo_b._blit_center(
                    screen,
                    fonts["caption"].render("Turning your voice into words", True, demo_b.COLOR_MUTED),
                    int(h * 0.62),
                )

            elif elapsed < t_text:
                demo_b._blit_center(
                    screen,
                    fonts["caption"].render("YOU SAID", True, demo_b.COLOR_GOLD),
                    int(h * 0.22),
                )
                demo_b.blit_wrapped(
                    screen,
                    f"“{transcript}”",
                    fonts["title"],
                    demo_b.COLOR_WHITE,
                    int(h * 0.36),
                    int(w * 0.80),
                )

            elif elapsed < t_reveal:
                if elapsed >= t_spin and not ingested:
                    live_renderer.reset()
                    live_renderer.ingest(result_image, final=True)
                    live_renderer.target_t0 = now
                    ingested = True
                if ingested:
                    live_renderer.tick(now)
                frame = live_renderer.draw(screen, live_x, live_y, now)
                caption_y = frame.bottom + int(14 * scale)
                demo_b._blit_center(
                    screen,
                    fonts["caption"].render("RENDERING…", True, demo_b.COLOR_GOLD),
                    caption_y,
                )
                demo_b.blit_wrapped(
                    screen,
                    transcript,
                    fonts["hint"],
                    demo_b.COLOR_MUTED,
                    caption_y + int(36 * scale),
                    int(w * 0.80),
                )
                if live_renderer.finished and finished_copy is None:
                    finished_copy = live_renderer.canvas.copy()

            else:
                img = finished_copy or result_image
                img_x = (w - img.get_width()) // 2
                img_y = int(h * 0.04)
                screen.blit(img, (img_x, img_y))
                caption_y = img_y + img.get_height() + int(18 * scale)
                if used_fallback:
                    demo_b._blit_center(
                        screen,
                        fonts["body"].render(demo_b.FALLBACK_MESSAGE, True, demo_b.COLOR_GOLD),
                        caption_y,
                    )
                    caption_y += int(48 * scale)
                demo_b.blit_wrapped(
                    screen,
                    transcript,
                    fonts["caption"],
                    demo_b.COLOR_WHITE,
                    caption_y,
                    int(w * 0.86),
                )
                demo_b._blit_center(
                    screen,
                    fonts["hint"].render("SPACEBAR  ·  go again", True, demo_b.COLOR_MUTED),
                    int(h * 0.94),
                )

            pygame.display.flip()
            _write_frame(proc, screen)
    finally:
        if proc.stdin:
            proc.stdin.close()
        rc = proc.wait()
        pygame.quit()

    if rc != 0:
        raise RuntimeError(f"ffmpeg exited {rc}")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[record] done  {total_frames} frames  {size_mb:.1f} MB  →  {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a Demo B MP4")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--fresh", action="store_true", help="regenerate the Flux image")
    args = parser.parse_args()
    if not demo_b._api_key() and (args.fresh or not SAMPLE_PATH.exists()):
        print("[record] OPENROUTER_API_KEY is not set; fallback art will be used if needed.")
    record(args.prompt, args.out, args.fresh)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
