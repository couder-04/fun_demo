<p align="center"><img src=".github/banner.svg" width="100%" alt="Live Event Demos: Pick a student, paint a spoken idea" /></p>

# Live Event Demos

Two stage-ready Python demos for a laptop driving a big TV over HDMI, with a USB webcam and USB mic.

| Key | Demo | What the audience sees |
|-----|------|------------------------|
| **1** | Lucky Student Selector | Webcam finds people, a slot-machine scan locks onto one, and a gold box follows them to the stage |
| **2** | Speech-to-Image | Someone speaks a prompt; Whisper transcribes it; Flux 2 Klein paints it fullscreen |

Built for a ~250-person room: fullscreen, large type, low-latency models (`yolov8n`, Whisper `base`, Flux 2 Klein).

This repo is meant to be cloned onto **any** show laptop. Cloud hosts (Vercel, GitHub Pages, Hugging Face compute Spaces) cannot run the live webcam / mic / YOLO / Whisper loop. Install locally, then run `python main.py`.

---

## 1. Install from GitHub (another computer)

Do this on the machine that will drive the TV. Needs internet once for `git clone`, `pip`, YOLO, Whisper, and (Demo B) OpenRouter.

### What you need on that machine

- **Git**
- **Python 3.10, 3.11, or 3.12** (not 3.13 / 3.14 — several pinned wheels stop there). Prefer **3.12**.
- USB webcam + USB mic (or the built-in ones for a rehearsal)
- An [OpenRouter](https://openrouter.ai) API key with a little credit (Demo B only)

Check Python before you continue:

```bash
python3.12 --version
# if that fails: python3 --version
# Windows: py -3.12 --version
```

If you only have 3.13+, install 3.12 ([python.org](https://www.python.org/downloads/) or `brew install python@3.12` on macOS).

### Clone

```bash
git clone https://github.com/couder-04/fun_demo.git
cd fun_demo
```

SSH:

```bash
git clone git@github.com:couder-04/fun_demo.git
cd fun_demo
```

### Virtualenv and packages

**macOS / Linux**

```bash
python3.12 -m venv .venv
# or: python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks the activate script:  
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

Every new terminal: `cd` into `live-event-demo` and activate `.venv` again before running anything.

### API key (Demo B)

1. [https://openrouter.ai](https://openrouter.ai) → account → [create a key](https://openrouter.ai/settings/keys)
2. Add credits (a **402** in the terminal means the wallet is empty)
3. On the new laptop, either export the key in that terminal, or copy `.env.example` to `.env` and paste the key (`.env` is gitignored; never commit it):

```bash
cp .env.example .env
# edit .env → OPENROUTER_API_KEY=sk-or-v1-...
```

```bash
export OPENROUTER_API_KEY="sk-or-v1-your-key-here"
```

Windows PowerShell:

```powershell
Copy-Item .env.example .env
# then edit .env
$env:OPENROUTER_API_KEY = "sk-or-v1-your-key-here"
```

`web_app.py` and `demo_b_speech_to_image.py` (used by `main.py`) both read `.env` if present. You can still `export` / `$env:` instead. Never commit `.env`.

### First-run downloads (do this before doors open)

```bash
python main.py
```

Press **1**, wait until the crowd is on screen (downloads `yolov8n.pt`, ~6 MB). **ESC**. Press **2**, spacebar, say a short prompt (downloads Whisper `base`, ~140 MB, then calls OpenRouter). **ESC** to quit.

After that, Demo A can run offline. Demo B still needs internet for image generation.

### Permissions on a machine that is not yours

- **macOS:** System Settings → Privacy & Security → **Camera** and **Microphone** → allow **Terminal** (or iTerm) and **Python**. The first webcam/mic open often shows a prompt — accept it, then restart the demo.
- **Windows:** Settings → Privacy → Camera / Microphone → allow desktop apps.
- Quit Zoom / Meet / Photo Booth / Discord; they lock the camera and mic.

### Run on show day

From `live-event-demo` with `.venv` active and (for Demo B) the key set:

```bash
python main.py
```

| Key | Action |
|-----|--------|
| **1** | Lucky Student Selector |
| **2** | Speech-to-Image |
| **ESC** | Back to the menu, or quit from the menu |

Plug HDMI in **before** `python main.py` so fullscreen lands on the TV. Mirror the display (or make the TV the main screen).

---

## 2. Hardware (venue)

- Laptop with a decent CPU (Apple Silicon or a recent Intel/NVIDIA box is ideal)
- HDMI (or USB-C) to the venue TV / projector — set the TV as the **primary** display or mirror, not a tiny extended desktop
- USB webcam pointed at the crowd (higher than head height if you can)
- USB microphone or headset at the podium

---

## 3. Run (after install)

With `.venv` active, from the project folder:

```bash
python main.py
```

- Press **1** for the selector, **2** for speech-to-image, **ESC** to quit.
- Each demo’s **ESC** returns to this menu.

### Test each demo standalone (recommended before doors open)

```bash
python demo_a_selector.py
python demo_b_speech_to_image.py
```

### Demo A keys (window must be focused)

| Key | Action |
|-----|--------|
| `s` | Start scanning |
| `r` | Reset and immediately pick a new winner |
| `ESC` | Back to menu |

Blue boxes on everyone; the locked winner turns gold and ByteTrack follows. The first 5 seconds of the KBC “aap yahan aa jaaye” sting play on lock (`assets/winner_sting.wav`).

### Demo B keys

| Key | Action |
|-----|--------|
| `Space` | Start recording; skip the rest of the live render; reset after the image |
| `T` | Open / close the phrase × image table |
| `E` | Empty the table (from the table view) |
| `ESC` | Close the table, or back to menu |

Each generated image is saved under `history/images/` with its phrase in `history/table.json`. Open `history/gallery.html` later in a browser.

### Optional: browser UI on this laptop

Chrome talks to the camera and mic (often easier on a borrowed machine):

```bash
python web_app.py
```

Open **http://127.0.0.1:8000** on **that same laptop**. Allow camera + microphone when Chrome asks. Press **F** for fullscreen.

Use `http://127.0.0.1:8000`, not a LAN IP — browsers block camera and mic on plain `http://192.168.x.x`.

---

## 4. Show-day checklist

1. Plug HDMI in **before** launching Python so fullscreen lands on the TV.
2. Close Zoom / Meet / Photo Booth / Discord (they steal the camera and mic).
3. `python main.py` → **1** → confirm you see the crowd and a live `PEOPLE` count.
4. Press `s` once as a dry run; press `r` to prove reset works.
5. ESC → **2** → spacebar, say a short prompt (“a golden robot on a concert stage”), confirm an image appears.
6. Leave the launcher up. Don’t alt-tab if you can avoid it.

---

## 5. Knobs you may need to twist live

All of these sit in a **config block at the top** of each file.

### `demo_a_selector.py`

| Setting | Default | When to change it |
|---------|---------|-------------------|
| `CAMERA_INDEX` | `0` | Built-in laptop cam instead of USB → try `1` or `2` |
| `MIRROR_FRAME` | `True` | Crowd looks backwards on the TV |
| `FULLSCREEN` | `True` | Set `False` while debugging on the laptop screen |
| `YOLO_CONFIDENCE` | `0.35` | Raise if random chairs are “people”; lower if back rows are missed |
| `YOLO_IMGSZ` | `640` | `960` if distant people are missed (slower) |
| `SCAN_DURATION_SEC` | `3.5` | Longer scan = more drama |
| `SHOW_OTHER_BOXES` | `True` | `False` for a cleaner TV (winner only) |
| `YOLO_DEVICE` | `None` | `"cpu"` if MPS/CUDA misbehave |

### `demo_b_speech_to_image.py`

| Setting | Default | When to change it |
|---------|---------|-------------------|
| `RECORD_DURATION_SEC` | `6.0` | Shorter if people ramble |
| `WHISPER_MODEL_SIZE` | `"base"` | `"small"` if the room is loud and you can wait ~1s extra |
| `MIC_DEVICE` | `None` | Integer from `python -m sounddevice` |
| `API_TIMEOUT_SEC` | `15.0` | Venue Wi-Fi is slow → 20; still falls back after that |
| `OPENROUTER_MODEL` | `black-forest-labs/flux.2-klein-4b` | Quality over speed → `black-forest-labs/flux.2-pro` |
| `REVEAL_DURATION_SEC` | `3.2` | How long this image's unique point-walk takes once a frame arrives |
| `STREAM_PARTIALS` | `True` | Tries live SSE previews; Flux Klein cannot stream, so it reveals from the final frame |
| `FULLSCREEN` | `True` | `False` for a rehearsal window |

To use another provider instead of OpenRouter, replace only `generate_image()` in `demo_b_speech_to_image.py`. The rest of the UI does not care which API produced the bytes.

True **realtime** partials (the photo forming while the model still runs) need a streaming image model, e.g. `openai/gpt-image-1-mini`, and a longer `API_TIMEOUT_SEC`. Flux Klein is faster but only sends the finished frame; Demo B then walks *that* image's edges and colors so every prompt still looks different.

---

## 6. Troubleshooting

### Webcam (Demo A)

**Black window / `Could not open webcam`**

- Unplug and replug the USB cam.
- Change `CAMERA_INDEX` (`0`, `1`, `2`).
- Quit anything else using the camera.
- **macOS:** System Settings → Privacy & Security → **Camera** → allow **Chrome** (web UI) and/or Terminal / Python (desktop apps). The first `cv2.VideoCapture` often triggers a permission prompt — accept it, then restart the demo.
- **Windows:** Settings → Privacy → Camera → allow desktop apps. Try the `CAP_DSHOW` path (already used automatically on Windows). If an antivirus sandbox is blocking it, run the terminal “as Administrator” once.

**People not detected / count stuck at 0**

- Lights up, camera pointed at torsos not the ceiling.
- Lower `YOLO_CONFIDENCE` to `0.25`.
- Raise `YOLO_IMGSZ` to `960`.
- Confirm `yolov8n.pt` downloaded (it should sit in the working directory after the first run).

**Box lags behind the winner**

- USB 2.0 hub can add delay; plug the cam into the laptop directly.
- Close other GPU/CPU hogs. `SHOW_FPS = True` in the config if you want a number.

**Winner box lost when they walk**

- That’s ByteTrack dropping the ID. The demo shows **still tracking...** after 2 seconds and keeps the last box. Press `r` if they are gone for good.
- Avoid a camera pan mid-walk; pan with them if you can.

### Microphone (Demo B)

**`Could not open the microphone`**

- Set the USB mic as the **system default input**.
- `python -m sounddevice` lists devices; put the index in `MIC_DEVICE`.
- **macOS:** Privacy & Security → **Microphone** → allow Terminal / Python / Cursor. Speak once in Voice Memos first if the OS is being stubborn.
- **Windows:** Settings → Privacy → Microphone → allow desktop apps. Disable “exclusive mode” on the playback/recording device (Sound control panel → device → Properties → Advanced).

**Transcript is empty or garbage**

- Hold the mic closer; 6 seconds is plenty for one sentence.
- Room noise: switch `WHISPER_MODEL_SIZE` to `"small"`.
- Confirm you are not recording the TV speakers (feedback).

**Image is the fallback art**

- Check `echo $OPENROUTER_API_KEY` (or `$env:OPENROUTER_API_KEY`).
- Check laptop internet (OpenRouter is cloud-side).
- Look at the terminal traceback — 401 = bad key, 402 = no credits, timeout = venue Wi-Fi.

### Fullscreen / HDMI

- Plug the TV in first, then start Python.
- macOS: displays should **mirror**, or the TV should be the main display. Fullscreen on the laptop panel with the TV as extended desktop is the usual failure mode.
- Set `FULLSCREEN = False` in both demo configs (and `main.py`) if you need to see the laptop UI while the operator sits off to the side.

### Install / import errors

```bash
pip install -r requirements.txt
```

If `faster-whisper` fails to install (common on some Windows setups), the demo will try `openai-whisper` next:

```bash
pip install openai-whisper
```

That fallback is slower. Prefer `faster-whisper` on show day.

Apple Silicon note: stay on **CPU + int8** for Whisper (already the default). It is fast enough for a 6-second clip and avoids MPS quirks.

---

## 7. Project layout

```
live-event-demo/
├── web_app.py                  # localhost UI — python web_app.py
├── web/static/                 # browser menu + both demos
├── main.py                     # pygame/OpenCV launcher (1 / 2 / ESC)
├── demo_a_selector.py          # YOLOv8n + ByteTrack
├── demo_b_speech_to_image.py   # mic → Whisper → OpenRouter
├── requirements.txt
├── .env.example                # copy to .env for OPENROUTER_API_KEY
├── README.md
└── assets/
    ├── fallback.png            # shown if image gen fails
    └── winner_sting.wav        # 5s KBC sting when Demo A locks
```

No extra services, no GPU required. A recent laptop CPU is enough; an NVIDIA GPU or Apple Silicon will just make Demo A snappier.
