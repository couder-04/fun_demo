(() => {
  const video = document.getElementById("a-video");
  const canvas = document.getElementById("a-canvas");
  const ctx = canvas.getContext("2d");
  const countEl = document.getElementById("a-count");
  const bannerEl = document.getElementById("a-banner");
  const lostEl = document.getElementById("a-lost");
  const errorEl = document.getElementById("a-error");
  const cameraSel = document.getElementById("a-camera");

  const SEND_W = 640;
  const sendCanvas = document.createElement("canvas");
  sendCanvas.width = SEND_W;
  sendCanvas.height = 360;
  const sendCtx = sendCanvas.getContext("2d", { willReadFrequently: true });

  let stream = null;
  let ws = null;
  let running = false;
  let inFlight = false;
  let timer = 0;
  let state = { people: [], count: 0, state: "idle" };
  let flashUntil = 0;
  let scanDots = 0;

  function showError(msg) {
    errorEl.hidden = false;
    errorEl.classList.remove("hidden");
    errorEl.textContent = msg;
  }

  function clearError() {
    errorEl.classList.add("hidden");
    errorEl.textContent = "";
  }

  function mirrorBox(box) {
    return [1 - box[2], box[1], 1 - box[0], box[3]];
  }

  function drawGlow(x1, y1, x2, y2, color, width) {
    ctx.strokeStyle = color;
    const layers = [
      { w: width + 14, a: 0.25 },
      { w: width + 8, a: 0.5 },
      { w: width, a: 1 },
    ];
    for (const layer of layers) {
      ctx.globalAlpha = layer.a;
      ctx.lineWidth = layer.w;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    }
    ctx.globalAlpha = 1;
  }

  function draw() {
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const people = state.people || [];
    const st = state.state || "idle";
    const winner = state.winner_id;
    const highlight = state.highlight_id;

    for (const person of people) {
      if (st === "locked" && person.id === winner) continue;
      if (st === "scanning" && person.id === highlight) continue;
      const [x1, y1, x2, y2] = mirrorBox(person.box);
      ctx.strokeStyle = "#464646";
      ctx.lineWidth = 1;
      ctx.strokeRect(x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h);
    }

    if (st === "scanning" && highlight != null) {
      const person = people.find((p) => p.id === highlight);
      if (person) {
        const [x1, y1, x2, y2] = mirrorBox(person.box);
        drawGlow(x1 * w, y1 * h, x2 * w, y2 * h, "#ffdc3c", 5);
      }
    }

    if (st === "locked" && winner != null) {
      const person = people.find((p) => p.id === winner);
      const box = person ? person.box : state.lost ? state.last_winner_box : null;
      if (box) {
        const [x1, y1, x2, y2] = mirrorBox(box);
        const px1 = x1 * w;
        const py1 = y1 * h;
        const px2 = x2 * w;
        drawGlow(px1, py1, px2, y2 * h, "#f5c518", 7);
        ctx.fillStyle = "#f5c518";
        ctx.font = `800 ${Math.max(22, Math.round(h * 0.045))}px Arial`;
        ctx.textAlign = "center";
        ctx.fillText("WINNER!", (px1 + px2) / 2, Math.max(36, py1 - 14));
      }
    }

    if (Date.now() < flashUntil) {
      ctx.fillStyle = "rgba(255, 180, 0, 0.16)";
      ctx.fillRect(0, 0, w, h);
    }
  }

  function applyState(payload) {
    if (payload.error) {
      showError(payload.error);
      return;
    }
    state = payload;
    countEl.innerHTML = `PEOPLE&nbsp;&nbsp;${payload.count}`;
    lostEl.hidden = !payload.lost;
    if (payload.flash) flashUntil = Date.now() + 280;

    bannerEl.className = "banner";
    if (payload.status === "loading") {
      bannerEl.textContent = "LOADING YOLO…";
      bannerEl.classList.add("gold");
      return;
    }
    if (payload.state === "scanning") {
      scanDots = (scanDots + 1) % 4;
      bannerEl.textContent = "SCANNING" + ".".repeat(scanDots);
      bannerEl.classList.add("scan");
    } else if (payload.state === "idle") {
      if (payload.count === 0) {
        bannerEl.textContent = "NO ONE DETECTED";
        bannerEl.classList.add("warn");
      } else {
        bannerEl.textContent = "PRESS  S  TO SCAN";
        bannerEl.classList.add("gold");
      }
    } else {
      bannerEl.textContent = "";
    }
    draw();
  }

  function sendFrame() {
    if (!running || !ws || ws.readyState !== WebSocket.OPEN || inFlight) return;
    if (video.readyState < 2) return;
    const vw = video.videoWidth || 1280;
    const vh = video.videoHeight || 720;
    sendCanvas.height = Math.round(SEND_W * (vh / vw));
    sendCtx.drawImage(video, 0, 0, sendCanvas.width, sendCanvas.height);
    inFlight = true;
    sendCanvas.toBlob(
      (blob) => {
        if (blob && ws && ws.readyState === WebSocket.OPEN) ws.send(blob);
        else inFlight = false;
      },
      "image/jpeg",
      0.7
    );
  }

  function fitCanvas() {
    canvas.width = video.videoWidth || canvas.clientWidth || 1280;
    canvas.height = video.videoHeight || canvas.clientHeight || 720;
    draw();
  }

  async function listCameras() {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter((d) => d.kind === "videoinput");
    const current = cameraSel.value;
    cameraSel.innerHTML = "";
    cams.forEach((d, i) => {
      const opt = document.createElement("option");
      opt.value = d.deviceId;
      opt.textContent = d.label || `Camera ${i + 1}`;
      cameraSel.appendChild(opt);
    });
    if (current) cameraSel.value = current;
  }

  async function openCamera(deviceId) {
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    const constraints = {
      audio: false,
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        deviceId: deviceId ? { exact: deviceId } : undefined,
      },
    };
    stream = await navigator.mediaDevices.getUserMedia(constraints);
    video.srcObject = stream;
    video.addEventListener("loadedmetadata", fitCanvas, { once: true });
    await video.play();
    video.style.transform = "scaleX(-1)";
    fitCanvas();
    await listCameras();
  }

  function connect() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws/selector`);
    ws.onmessage = (ev) => {
      inFlight = false;
      try {
        applyState(JSON.parse(ev.data));
      } catch {
        /* ignore */
      }
    };
    ws.onclose = () => {
      inFlight = false;
      if (running) setTimeout(connect, 600);
    };
    ws.onerror = () => {};
  }

  function cmd(name) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ cmd: name }));
    }
  }

  async function start() {
    if (running) return;
    running = true;
    clearError();
    fitCanvas();
    window.addEventListener("resize", fitCanvas);
    try {
      await openCamera(cameraSel.value || undefined);
    } catch (err) {
      showError(
        "Could not open the camera.\n\nAllow camera access for this site in Chrome.\nClose Zoom / Meet / Photo Booth.\nThen press 1 again.\n\n" +
          err
      );
      running = false;
      return;
    }
    connect();
    timer = setInterval(sendFrame, 90);
  }

  function stop() {
    running = false;
    clearInterval(timer);
    window.removeEventListener("resize", fitCanvas);
    if (ws) {
      ws.onclose = null;
      ws.close();
      ws = null;
    }
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    video.srcObject = null;
  }

  function onKey(event) {
    if (event.key === "s" || event.key === "S") cmd("scan");
    if (event.key === "r" || event.key === "R") cmd("reset");
  }

  document.getElementById("a-scan").addEventListener("click", () => cmd("scan"));
  document.getElementById("a-reset").addEventListener("click", () => cmd("reset"));
  cameraSel.addEventListener("change", () => {
    if (running) openCamera(cameraSel.value).catch((err) => showError(String(err)));
  });

  window.DemoA = { start, stop, onKey };
})();
