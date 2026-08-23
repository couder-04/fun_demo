"""
Demo A — Lucky Student Selector + Live Tracking
===============================================
Point a USB webcam at the audience. YOLOv8n + ByteTrack finds every person,
runs a short slot-machine "SCANNING..." highlight, then locks onto one
random track ID and follows them with a glowing gold box (standing up,
walking to stage, etc.).

Keyboard (window must be focused)
---------------------------------
    s    Start / restart the scanning animation
    r    Reset and immediately re-scan for a new winner
    ESC  Return to the launcher (or quit if run standalone)

Everyone is drawn in blue. When the scan locks, that box turns gold,
ByteTrack keeps following them, and the KBC "aap yahan aa jaaye" sting
(first 5 seconds) plays.

Rehearse standalone:

    python demo_a_selector.py
"""

from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# CONFIG — change these first if something looks wrong on the venue laptop
# ---------------------------------------------------------------------------

# Camera
CAMERA_INDEX = 0  # try 1 or 2 if you see the laptop's built-in cam instead
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
MIRROR_FRAME = True  # True = selfie/mirror (usually feels right on a TV)

# Display
FULLSCREEN = True
WINDOW_NAME = "Lucky Student Selector"
SHOW_OTHER_BOXES = True  # thin boxes on everyone who is not the winner
SHOW_OPERATOR_HINTS = True  # small "S / R / ESC" strip for the person at the laptop
SHOW_FPS = False

# YOLO + ByteTrack (nano model = lowest latency; bump imgsz if back-row
# people are being missed, at a cost of FPS)
YOLO_MODEL_PATH = "yolov8n.pt"
YOLO_CONFIDENCE = 0.35
YOLO_IMGSZ = 640  # 960 helps distant faces; 480 is faster on weak CPUs
YOLO_DEVICE = None  # None = auto (cuda / mps / cpu). Set "cpu" to force CPU.

# Scanning animation
SCAN_DURATION_SEC = 3.5  # ~3–4 seconds of cycling highlights
SCAN_CYCLE_FRAMES = 4  # swap the blue highlight every N frames
LOST_TRACK_TIMEOUT_SEC = 2.0  # after this, show "still tracking..."

# KBC "aap yahan aa jaaye" sting — first 5s, plays when the winner locks
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
WINNER_STING_PATH = ASSETS_DIR / "winner_sting.wav"
WINNER_STING_FALLBACK = ASSETS_DIR / "winner_sting.mp3"

# Colors are BGR (OpenCV)
COLOR_GOLD = (0, 200, 255)
COLOR_GOLD_DIM = (0, 120, 170)
COLOR_BLUE = (230, 110, 20)  # everyone, until a winner is locked
COLOR_BLUE_BRIGHT = (255, 170, 50)  # scanning highlight
COLOR_SCAN = COLOR_BLUE_BRIGHT
COLOR_OTHER = COLOR_BLUE
COLOR_WHITE = (255, 255, 255)
COLOR_RED = (60, 60, 220)
COLOR_HUD_BG = (0, 0, 0)

# States
STATE_IDLE = "idle"
STATE_SCANNING = "scanning"
STATE_LOCKED = "locked"


PersonMap = Dict[int, Tuple[int, int, int, int]]  # track_id -> (x1, y1, x2, y2)


def _open_camera(index: int) -> cv2.VideoCapture:
    """Open the webcam with the backend that has lowest latency on this OS."""
    if sys.platform == "darwin":
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    elif sys.platform.startswith("win"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(index)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    # Drop buffered frames so the box tracks the live person, not 200ms ago.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _print_camera_help(index: int) -> None:
    print("=" * 64)
    print(f"ERROR: Could not open webcam (CAMERA_INDEX={index}).")
    print()
    print("Quick fixes:")
    print("  • Unplug / replug the USB webcam, then retry.")
    print("  • Change CAMERA_INDEX at the top of demo_a_selector.py (try 0, 1, 2).")
    print("  • Close Zoom / Meet / Photo Booth — they lock the camera.")
    print("  macOS: System Settings → Privacy & Security → Camera")
    print("         → enable Terminal / Python / Cursor.")
    print("  Windows: Settings → Privacy → Camera → allow desktop apps.")
    print("=" * 64)


def _draw_label(
    frame: np.ndarray,
    text: str,
    org: Tuple[int, int],
    font_scale: float = 1.2,
    color: Tuple[int, int, int] = COLOR_WHITE,
    thickness: int = 3,
    bg: Optional[Tuple[int, int, int]] = COLOR_HUD_BG,
    pad: int = 10,
) -> None:
    """High-contrast caption, readable from the back of a hall."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = org
    if bg is not None:
        cv2.rectangle(
            frame,
            (x - pad, y - th - pad),
            (x + tw + pad, y + baseline + pad // 2),
            bg,
            thickness=-1,
        )
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def _draw_centered_banner(
    frame: np.ndarray,
    text: str,
    y_ratio: float,
    font_scale: float,
    color: Tuple[int, int, int],
    thickness: int = 4,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    h, w = frame.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x = max(20, (w - tw) // 2)
    y = int(h * y_ratio)
    overlay = frame.copy()
    cv2.rectangle(overlay, (x - 24, y - th - 20), (x + tw + 24, y + 20), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def _draw_glow_box(
    frame: np.ndarray,
    box: Tuple[int, int, int, int],
    color: Tuple[int, int, int],
    thickness: int = 6,
) -> None:
    """Nested gold rectangles = cheap 'glow' that still runs at camera FPS."""
    x1, y1, x2, y2 = box
    layers = (
        (18, 10, tuple(int(c * 0.35) for c in color)),
        (12, 6, tuple(int(c * 0.6) for c in color)),
        (8, 3, color),
        (thickness, 0, color),
    )
    for t, pad, c in layers:
        cv2.rectangle(frame, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), c, t)


def _draw_thin_box(frame: np.ndarray, box: Tuple[int, int, int, int]) -> None:
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_BLUE, 2)


def _sting_path() -> Optional[Path]:
    if WINNER_STING_PATH.exists():
        return WINNER_STING_PATH
    if WINNER_STING_FALLBACK.exists():
        return WINNER_STING_FALLBACK
    return None


def _init_winner_audio() -> bool:
    path = _sting_path()
    if path is None:
        print(f"[demo A] Winner sting missing ({WINNER_STING_PATH.name}).")
        return False
    try:
        import pygame

        pygame.mixer.init()
        print(f"[demo A] Winner sting ready: {path.name}")
        return True
    except Exception as exc:
        print(f"[demo A] Audio init failed ({exc}); continuing without sting.")
        return False


def _play_winner_sting() -> None:
    path = _sting_path()
    if path is None:
        return
    try:
        import pygame

        pygame.mixer.music.load(str(path))
        pygame.mixer.music.play()
        print("[demo A] Playing winner sting.")
    except Exception as exc:
        print(f"[demo A] Could not play sting: {exc}")


def _stop_winner_sting() -> None:
    try:
        import pygame

        if pygame.mixer.get_init():
            pygame.mixer.music.stop()
    except Exception:
        pass


def parse_people(result) -> PersonMap:
    """Extract ByteTrack IDs → pixel boxes. Skip detections with no ID yet."""
    people: PersonMap = {}
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return people
    xyxy = boxes.xyxy.cpu().numpy()
    if boxes.id is None:
        return people
    track_ids = boxes.id.cpu().numpy().astype(int)
    for tid, xy in zip(track_ids, xyxy):
        x1, y1, x2, y2 = (int(v) for v in xy)
        people[int(tid)] = (x1, y1, x2, y2)
    return people


def _enter_fullscreen() -> None:
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    if FULLSCREEN:
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


def run() -> None:
    """Main demo loop. Always returns cleanly so the launcher can resume."""
    # Import here so the launcher stays snappy until Demo A is chosen.
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics is not installed. Run:  pip install -r requirements.txt")
        return

    print("[demo A] Loading YOLOv8n (first run downloads yolov8n.pt)…")
    try:
        model = YOLO(YOLO_MODEL_PATH)
    except Exception as exc:
        print(f"ERROR: Could not load YOLO model '{YOLO_MODEL_PATH}': {exc}")
        print("Check your network on first run, or place yolov8n.pt next to this file.")
        return

    cap = _open_camera(CAMERA_INDEX)
    if not cap.isOpened():
        _print_camera_help(CAMERA_INDEX)
        return

    _enter_fullscreen()
    audio_ok = _init_winner_audio()
    print("[demo A] Camera open. Keys:  s = scan   r = reset+rescan   ESC = menu")
    if not audio_ok:
        print("[demo A] Place winner_sting.wav in assets/ to play the KBC sting on lock.")

    state = STATE_IDLE
    winner_id: Optional[int] = None
    highlight_id: Optional[int] = None
    scan_deadline = 0.0
    frames_on_highlight = 0
    last_seen_winner = 0.0
    last_winner_box: Optional[Tuple[int, int, int, int]] = None
    flash_frames = 0
    fps_t0 = time.time()
    fps_n = 0
    fps_val = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[demo A] Camera frame grab failed — is the USB cable loose?")
                time.sleep(0.05)
                continue

            if MIRROR_FRAME:
                frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]

            # ByteTrack keeps IDs stable across frames via persist=True.
            try:
                track_kwargs = dict(
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=[0],  # COCO person
                    conf=YOLO_CONFIDENCE,
                    imgsz=YOLO_IMGSZ,
                    verbose=False,
                )
                if YOLO_DEVICE:
                    track_kwargs["device"] = YOLO_DEVICE
                results = model.track(frame, **track_kwargs)
                people = parse_people(results[0]) if results else {}
            except Exception as exc:
                print(f"[demo A] tracker error (continuing): {exc}")
                people = {}

            now = time.time()
            person_count = len(people)

            # ----- state machine ------------------------------------------------
            if state == STATE_SCANNING:
                if person_count == 0:
                    highlight_id = None
                else:
                    ids: List[int] = list(people.keys())
                    frames_on_highlight += 1
                    if (
                        highlight_id not in people
                        or frames_on_highlight >= SCAN_CYCLE_FRAMES
                    ):
                        # Slot-machine tick: jump to a different person when we can.
                        candidates = [i for i in ids if i != highlight_id] or ids
                        highlight_id = random.choice(candidates)
                        frames_on_highlight = 0

                if now >= scan_deadline:
                    if person_count == 0:
                        state = STATE_IDLE
                        winner_id = None
                        highlight_id = None
                    else:
                        # Prefer locking the person currently highlighted so the
                        # animation "lands" instead of jumping at the last frame.
                        if highlight_id in people:
                            winner_id = highlight_id
                        else:
                            winner_id = random.choice(list(people.keys()))
                        last_seen_winner = now
                        last_winner_box = people.get(winner_id)
                        flash_frames = 8
                        state = STATE_LOCKED
                        _play_winner_sting()
                        print(f"[demo A] WINNER track id = {winner_id}")

            elif state == STATE_LOCKED and winner_id is not None:
                if winner_id in people:
                    last_seen_winner = now
                    last_winner_box = people[winner_id]

            # ----- drawing ------------------------------------------------------
            # Everyone else first so the gold box paints on top.
            if SHOW_OTHER_BOXES:
                for tid, box in people.items():
                    if state == STATE_LOCKED and tid == winner_id:
                        continue
                    if state == STATE_SCANNING and tid == highlight_id:
                        continue
                    _draw_thin_box(frame, box)

            if state == STATE_SCANNING and highlight_id in people:
                _draw_glow_box(frame, people[highlight_id], COLOR_SCAN, thickness=5)

            if state == STATE_LOCKED and winner_id is not None:
                if winner_id in people:
                    box = people[winner_id]
                    _draw_glow_box(frame, box, COLOR_GOLD, thickness=7)
                    x1, y1, x2, _y2 = box
                    label = "WINNER!"
                    font_scale = 1.6
                    thickness = 4
                    (tw, th), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
                    )
                    lx = int((x1 + x2 - tw) / 2)
                    ly = max(th + 24, y1 - 18)
                    _draw_label(frame, label, (lx, ly), font_scale, COLOR_GOLD, thickness)
                else:
                    missing_for = now - last_seen_winner
                    if missing_for > LOST_TRACK_TIMEOUT_SEC:
                        _draw_centered_banner(
                            frame,
                            "still tracking...",
                            0.90,
                            1.1,
                            COLOR_GOLD_DIM,
                            thickness=3,
                        )
                        if last_winner_box is not None:
                            # Ghost of last known box so the audience still has a target.
                            x1, y1, x2, y2 = last_winner_box
                            cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_GOLD_DIM, 2)

            if flash_frames > 0:
                overlay = frame.copy()
                overlay[:] = (0, 180, 255)
                alpha = 0.18 * (flash_frames / 8)
                cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
                flash_frames -= 1

            # HUD
            _draw_label(
                frame,
                f"PEOPLE  {person_count}",
                (28, 56),
                font_scale=1.15,
                color=COLOR_WHITE,
            )

            if state == STATE_SCANNING:
                dots = "." * (int(now * 3) % 4)
                _draw_centered_banner(
                    frame, f"SCANNING{dots}", 0.12, 2.0, COLOR_SCAN, thickness=5
                )
            elif state == STATE_IDLE:
                if person_count == 0:
                    _draw_centered_banner(
                        frame, "NO ONE DETECTED", 0.48, 1.8, COLOR_RED, thickness=4
                    )
                    _draw_centered_banner(
                        frame,
                        "Point the camera at the crowd, then press S",
                        0.60,
                        0.9,
                        COLOR_WHITE,
                        thickness=2,
                    )
                else:
                    _draw_centered_banner(
                        frame, "PRESS  S  TO SCAN", 0.12, 1.5, COLOR_GOLD, thickness=4
                    )

            if SHOW_OPERATOR_HINTS:
                _draw_label(
                    frame,
                    "S  scan    R  new winner    ESC  menu",
                    (28, h - 28),
                    font_scale=0.7,
                    color=(200, 200, 200),
                    thickness=2,
                )

            if SHOW_FPS:
                fps_n += 1
                if now - fps_t0 >= 0.5:
                    fps_val = fps_n / (now - fps_t0)
                    fps_n = 0
                    fps_t0 = now
                _draw_label(
                    frame,
                    f"{fps_val:.0f} fps",
                    (w - 180, 56),
                    font_scale=0.8,
                    color=(180, 180, 180),
                    thickness=2,
                )

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == 27:  # ESC
                break
            if key in (ord("s"), ord("S")):
                _stop_winner_sting()
                state = STATE_SCANNING
                winner_id = None
                highlight_id = None
                frames_on_highlight = SCAN_CYCLE_FRAMES  # force a pick this frame
                scan_deadline = time.time() + SCAN_DURATION_SEC
                print("[demo A] Scanning…")
            if key in (ord("r"), ord("R")):
                _stop_winner_sting()
                state = STATE_SCANNING
                winner_id = None
                highlight_id = None
                frames_on_highlight = SCAN_CYCLE_FRAMES
                scan_deadline = time.time() + SCAN_DURATION_SEC
                print("[demo A] Reset + re-scan…")

    finally:
        _stop_winner_sting()
        cap.release()
        cv2.destroyAllWindows()
        # One extra waitKey lets HighGUI actually close on macOS.
        cv2.waitKey(1)
        print("[demo A] Camera released.")


if __name__ == "__main__":
    run()
