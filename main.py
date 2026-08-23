"""
Live Event Demo Launcher
========================
Fullscreen menu for picking Demo A (lucky student selector) or Demo B
(speech-to-image). Designed to sit on a laptop driving a big TV over HDMI.

Keys
----
    1    Demo A — Lucky Student Selector + Live Tracking
    2    Demo B — Speech-to-Image
    ESC  Quit

Run from the project root:

    python main.py

Each demo can also be launched standalone for rehearsal:

    python demo_a_selector.py
    python demo_b_speech_to_image.py
"""

from __future__ import annotations

import sys
import traceback

import pygame


# ---------------------------------------------------------------------------
# Launcher config — tweak if the menu looks small/large on your TV
# ---------------------------------------------------------------------------
FULLSCREEN = True
WINDOW_SIZE = (1920, 1080)  # used only when FULLSCREEN is False
TITLE = "LIVE EVENT DEMOS"

# Dark stage look, gold accents (matches both demos).
COLOR_BG = (8, 12, 22)
COLOR_GOLD = (245, 197, 24)
COLOR_WHITE = (245, 245, 245)
COLOR_MUTED = (150, 158, 176)
COLOR_CARD = (16, 22, 38)
COLOR_CARD_BORDER = (40, 50, 74)


def _load_font(size: int, bold: bool = False) -> pygame.font.Font:
    """Prefer a clean sans-serif so text stays readable from 10–30 feet."""
    candidates = ("Arial", "Helvetica", "Segoe UI", "DejaVuSans", "FreeSans")
    for name in candidates:
        path = pygame.font.match_font(name, bold=bold)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.Font(None, size)


def _draw_centered(surface: pygame.Surface, font: pygame.font.Font, text: str, y: int, color) -> None:
    rendered = font.render(text, True, color)
    x = (surface.get_width() - rendered.get_width()) // 2
    surface.blit(rendered, (x, y))


def _draw_card(surface: pygame.Surface, rect: pygame.Rect, key: str, title: str, subtitle: str, fonts) -> None:
    pygame.draw.rect(surface, COLOR_CARD, rect, border_radius=18)
    pygame.draw.rect(surface, COLOR_CARD_BORDER, rect, width=3, border_radius=18)

    key_surf = fonts["key"].render(key, True, COLOR_GOLD)
    surface.blit(key_surf, (rect.x + 40, rect.y + 36))

    title_surf = fonts["card_title"].render(title, True, COLOR_WHITE)
    surface.blit(title_surf, (rect.x + 40, rect.y + 120))

    subtitle_surf = fonts["card_sub"].render(subtitle, True, COLOR_MUTED)
    surface.blit(subtitle_surf, (rect.x + 40, rect.y + 178))


def show_menu() -> str | None:
    """
    Block until the operator picks a demo.

    Returns
    -------
    "a" | "b"  — which demo to launch
    None       — operator pressed ESC / closed the window
    """
    pygame.init()
    pygame.display.set_caption(TITLE)

    flags = pygame.FULLSCREEN if FULLSCREEN else 0
    size = (0, 0) if FULLSCREEN else WINDOW_SIZE
    try:
        screen = pygame.display.set_mode(size, flags)
    except pygame.error as exc:
        print(f"[launcher] Fullscreen failed ({exc}); falling back to windowed.")
        screen = pygame.display.set_mode(WINDOW_SIZE)

    w, h = screen.get_size()
    # Scale type a bit with resolution so a 1080p TV and a 4K TV both work.
    scale = max(h / 1080, 0.75)
    fonts = {
        "title": _load_font(int(92 * scale), bold=True),
        "hint": _load_font(int(32 * scale)),
        "key": _load_font(int(56 * scale), bold=True),
        "card_title": _load_font(int(40 * scale), bold=True),
        "card_sub": _load_font(int(26 * scale)),
        "footer": _load_font(int(24 * scale)),
    }

    clock = pygame.time.Clock()
    running = True
    choice: str | None = None

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key in (pygame.K_1, pygame.K_KP1):
                    choice = "a"
                    running = False
                elif event.key in (pygame.K_2, pygame.K_KP2):
                    choice = "b"
                    running = False

        screen.fill(COLOR_BG)
        _draw_centered(screen, fonts["title"], TITLE, int(h * 0.10), COLOR_WHITE)
        _draw_centered(
            screen,
            fonts["hint"],
            "Press  1  or  2   ·   ESC to quit",
            int(h * 0.22),
            COLOR_MUTED,
        )

        card_w = int(w * 0.36)
        card_h = int(h * 0.32)
        gap = int(w * 0.04)
        total = card_w * 2 + gap
        left = (w - total) // 2
        top = int(h * 0.38)

        card_a = pygame.Rect(left, top, card_w, card_h)
        card_b = pygame.Rect(left + card_w + gap, top, card_w, card_h)
        _draw_card(
            screen,
            card_a,
            "1",
            "Lucky Student Selector",
            "Webcam  ·  YOLOv8  ·  live tracking",
            fonts,
        )
        _draw_card(
            screen,
            card_b,
            "2",
            "Speech to Image",
            "Mic  ·  Whisper  ·  Flux Schnell",
            fonts,
        )

        _draw_centered(
            screen,
            fonts["footer"],
            "Point the camera at the crowd  ·  HDMI to the TV  ·  keep this laptop on the podium",
            int(h * 0.86),
            COLOR_MUTED,
        )

        pygame.display.flip()
        clock.tick(30)

    pygame.quit()
    return choice


def main() -> None:
    print("=" * 64)
    print(" Live Event Demos")
    print("   1 = Lucky Student Selector")
    print("   2 = Speech-to-Image")
    print("  ESC = quit")
    print("=" * 64)

    while True:
        choice = show_menu()
        if choice is None:
            print("[launcher] Goodbye.")
            return

        # Drop the pygame display before handing off so OpenCV / a fresh
        # pygame window can take exclusive fullscreen on the TV.
        try:
            if choice == "a":
                from demo_a_selector import run as run_demo_a

                print("[launcher] Starting Demo A…")
                run_demo_a()
            elif choice == "b":
                from demo_b_speech_to_image import run as run_demo_b

                print("[launcher] Starting Demo B…")
                run_demo_b()
        except KeyboardInterrupt:
            print("\n[launcher] Interrupted — returning to menu.")
        except Exception:
            print("\n[launcher] Demo crashed. Returning to menu.\n")
            traceback.print_exc()
            print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[launcher] Goodbye.")
        sys.exit(0)
