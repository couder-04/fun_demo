(() => {
  const panels = {
    wait: document.getElementById("b-wait"),
    recording: document.getElementById("b-recording"),
    transcribing: document.getElementById("b-transcribing"),
    text: document.getElementById("b-text"),
    generating: document.getElementById("b-generating"),
    image: document.getElementById("b-image"),
  };
  const errorEl = document.getElementById("b-error");
  const micSel = document.getElementById("b-mic");
  const countEl = document.getElementById("b-count");
  const wave = document.getElementById("b-wave");
  const waveCtx = wave.getContext("2d");
  const reveal = document.getElementById("b-reveal");
  const revealCtx = reveal.getContext("2d");
  const resultImg = document.getElementById("b-result");
  const transcriptEl = document.getElementById("b-transcript");
  const captionEl = document.getElementById("b-caption");
  const genPromptEl = document.getElementById("b-gen-prompt");
  const skipEl = document.getElementById("b-skip");
  const fallbackMsg = document.getElementById("b-fallback-msg");

  let running = false;
  let phase = "wait";
  let stream = null;
  let audioCtx = null;
  let processor = null;
  let analyser = null;
  let chunks = [];
  let recTimer = 0;
  let recStarted = 0;
  let waveTimer = 0;
  let sampleRate = 48000;
  let transcript = "";
  let revealAnim = null;
  let latestImageUrl = "";
  let busy = false;

  function showError(msg) {
    errorEl.classList.remove("hidden");
    errorEl.textContent = msg;
  }

  function clearError() {
    errorEl.classList.add("hidden");
    errorEl.textContent = "";
  }

  function setPhase(name) {
    phase = name;
    Object.entries(panels).forEach(([key, el]) => {
      el.classList.toggle("hidden", key !== name);
    });
  }

  async function listMics() {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const mics = devices.filter((d) => d.kind === "audioinput");
    const current = micSel.value;
    micSel.innerHTML = "";
    mics.forEach((d, i) => {
      const opt = document.createElement("option");
      opt.value = d.deviceId;
      opt.textContent = d.label || `Microphone ${i + 1}`;
      micSel.appendChild(opt);
    });
    if (current) micSel.value = current;
  }

  async function openMic() {
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
    }
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        deviceId: micSel.value ? { exact: micSel.value } : undefined,
        echoCancellation: true,
        noiseSuppression: true,
      },
      video: false,
    });
    await listMics();
  }

  function resample(input, fromRate, toRate) {
    if (fromRate === toRate) return input;
    const ratio = fromRate / toRate;
    const outLen = Math.max(1, Math.round(input.length / ratio));
    const out = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const x = i * ratio;
      const i0 = Math.floor(x);
      const i1 = Math.min(i0 + 1, input.length - 1);
      const f = x - i0;
      out[i] = input[i0] * (1 - f) + input[i1] * f;
    }
    return out;
  }

  function encodeWav(float32, rate) {
    const n = float32.length;
    const buffer = new ArrayBuffer(44 + n * 2);
    const view = new DataView(buffer);
    const write = (off, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
    };
    write(0, "RIFF");
    view.setUint32(4, 36 + n * 2, true);
    write(8, "WAVE");
    write(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, rate, true);
    view.setUint32(28, rate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    write(36, "data");
    view.setUint32(40, n * 2, true);
    let off = 44;
    for (let i = 0; i < n; i++) {
      const s = Math.max(-1, Math.min(1, float32[i]));
      view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      off += 2;
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  function drawWave() {
    const w = (wave.width = wave.clientWidth || 640);
    const h = (wave.height = wave.clientHeight || 120);
    waveCtx.fillStyle = "#101626";
    waveCtx.fillRect(0, 0, w, h);
    if (!analyser) return;
    const bins = new Uint8Array(analyser.fftSize);
    analyser.getByteTimeDomainData(bins);
    const n = 64;
    const gap = 4;
    const barW = Math.max(4, (w - gap * (n - 1)) / n);
    waveCtx.fillStyle = "#f5c518";
    for (let i = 0; i < n; i++) {
      const idx = Math.floor((i / n) * bins.length);
      const amp = Math.abs(bins[idx] - 128) / 128;
      const bh = Math.max(6, amp * h * 1.6);
      const x = i * (barW + gap);
      waveCtx.fillRect(x, h - bh, barW, bh);
    }
  }

  function sizeReveal() {
    const maxW = Math.min(window.innerWidth * 0.96, window.innerHeight * 0.78 * 16 / 9);
    const maxH = window.innerHeight * 0.78;
    reveal.width = Math.round(maxW);
    reveal.height = Math.round(Math.min(maxH, maxW * 9 / 16));
    revealCtx.fillStyle = "#060810";
    revealCtx.fillRect(0, 0, reveal.width, reveal.height);
  }

  function loadImage(b64) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = reject;
      const mime = b64.startsWith("/9j/") ? "image/jpeg" : "image/png";
      img.src = `data:${mime};base64,` + b64;
    });
  }

  function startReveal(img, onDone) {
    if (revealAnim) cancelAnimationFrame(revealAnim);
    const w = reveal.width;
    const h = reveal.height;
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const octx = off.getContext("2d");
    octx.drawImage(img, 0, 0, w, h);
    const src = octx.getImageData(0, 0, w, h);
    const dst = revealCtx.createImageData(w, h);
    const sw = 320;
    const sh = Math.max(8, Math.round(320 * (h / w)));
    const small = document.createElement("canvas");
    small.width = sw;
    small.height = sh;
    const sctx = small.getContext("2d");
    sctx.drawImage(img, 0, 0, sw, sh);
    const sd = sctx.getImageData(0, 0, sw, sh).data;
    const n = sw * sh;
    const score = new Float32Array(n);
    for (let y = 1; y < sh - 1; y++) {
      for (let x = 1; x < sw - 1; x++) {
        const i = y * sw + x;
        const p = i * 4;
        const lum = (sd[p] + sd[p + 1] + sd[p + 2]) / 3;
        const right = (sd[p + 4] + sd[p + 5] + sd[p + 6]) / 3;
        const down = (sd[p + sw * 4] + sd[p + sw * 4 + 1] + sd[p + sw * 4 + 2]) / 3;
        score[i] = Math.hypot(right - lum, down - lum) * 2.4 + lum * 0.35 + Math.random() * 0.12;
      }
    }
    const order = Int32Array.from({ length: n }, (_, i) => i);
    order.sort((a, b) => score[b] - score[a]);
    const duration = ((window.health && window.health.reveal_sec) || 3.2) * 1000;
    const t0 = performance.now();
    const sx = w / sw;
    const sy = h / sh;
    let finished = false;

    function stamp(count) {
      const end = Math.min(n, count);
      for (let k = 0; k < end; k++) {
        const i = order[k];
        const x = i % sw;
        const y = (i - x) / sw;
        const dx = Math.floor(x * sx);
        const dy = Math.floor(y * sy);
        const dw = Math.ceil(sx) + 1;
        const dh = Math.ceil(sy) + 1;
        for (let yy = dy; yy < dy + dh && yy < h; yy++) {
          for (let xx = dx; xx < dx + dw && xx < w; xx++) {
            const p = (yy * w + xx) * 4;
            dst.data[p] = src.data[p];
            dst.data[p + 1] = src.data[p + 1];
            dst.data[p + 2] = src.data[p + 2];
            dst.data[p + 3] = 255;
          }
        }
      }
      revealCtx.putImageData(dst, 0, 0);
    }

    function tick(now) {
      if (finished) return;
      const t = Math.min(1, (now - t0) / duration);
      stamp(Math.floor(n * t));
      if (t >= 1) {
        revealCtx.drawImage(img, 0, 0, w, h);
        finished = true;
        onDone();
        return;
      }
      revealAnim = requestAnimationFrame(tick);
    }

    skipEl.hidden = false;
    window.DemoB.skipReveal = () => {
      if (finished) return;
      finished = true;
      cancelAnimationFrame(revealAnim);
      revealCtx.drawImage(img, 0, 0, w, h);
      onDone();
    };
    revealAnim = requestAnimationFrame(tick);
  }

  async function readNdjson(response, onEvent) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        onEvent(JSON.parse(line));
      }
    }
    if (buf.trim()) onEvent(JSON.parse(buf));
  }

  async function generate(prompt) {
    sizeReveal();
    genPromptEl.textContent = prompt;
    skipEl.hidden = true;
    setPhase("generating");
    const res = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: res.statusText }));
      throw new Error(err.error || "Image generation failed");
    }
    let lastImg = null;
    let usedFallback = false;
    let fallbackText = "";
    await readNdjson(res, async (msg) => {
      if (msg.type === "error") throw new Error(msg.error);
      const img = await loadImage(msg.image);
      lastImg = img;
      usedFallback = Boolean(msg.fallback);
      fallbackText = msg.message || "";
      if (msg.type === "partial") {
        revealCtx.drawImage(img, 0, 0, reveal.width, reveal.height);
        skipEl.hidden = false;
      }
      if (msg.type === "done") {
        await new Promise((resolve) => startReveal(img, resolve));
      }
    });
    if (!lastImg) throw new Error("No image returned");
    if (latestImageUrl) URL.revokeObjectURL(latestImageUrl);
    const blob = await fetch(lastImg.src).then((r) => r.blob());
    latestImageUrl = URL.createObjectURL(blob);
    resultImg.src = latestImageUrl;
    captionEl.textContent = prompt;
    fallbackMsg.hidden = !usedFallback;
    fallbackMsg.textContent = fallbackText;
    setPhase("image");
  }

  async function transcribeAndPaint(blob) {
    setPhase("transcribing");
    const form = new FormData();
    form.append("file", blob, "speech.wav");
    const res = await fetch("/api/transcribe", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Transcription failed");
    transcript = (data.text || "").trim();
    if (!transcript) {
      transcript = "(didn't catch that — try speaking a little louder)";
      transcriptEl.textContent = `“${transcript}”`;
      setPhase("text");
      await sleep(((window.health && window.health.show_text_sec) || 2) * 1000);
      setPhase("wait");
      return;
    }
    transcriptEl.textContent = `“${transcript}”`;
    setPhase("text");
    await sleep(((window.health && window.health.show_text_sec) || 2) * 1000);
    await generate(transcript);
  }

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function stopCapture() {
    clearInterval(recTimer);
    cancelAnimationFrame(waveTimer);
    if (processor) {
      processor.onaudioprocess = null;
      processor.disconnect();
      processor = null;
    }
    if (analyser) {
      analyser.disconnect();
      analyser = null;
    }
    if (audioCtx) {
      audioCtx.close().catch(() => {});
      audioCtx = null;
    }
  }

  async function finishRecording() {
    stopCapture();
    const merged = flatten(chunks);
    chunks = [];
    const pcm = resample(merged, sampleRate, 16000);
    const wav = encodeWav(pcm, 16000);
    await transcribeAndPaint(wav);
  }

  function flatten(parts) {
    let len = 0;
    for (const p of parts) len += p.length;
    const out = new Float32Array(len);
    let off = 0;
    for (const p of parts) {
      out.set(p, off);
      off += p.length;
    }
    return out;
  }

  async function startRecording() {
    if (busy || phase !== "wait") return;
    busy = true;
    clearError();
    try {
      await openMic();
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      sampleRate = audioCtx.sampleRate;
      const src = audioCtx.createMediaStreamSource(stream);
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 256;
      processor = audioCtx.createScriptProcessor(4096, 1, 1);
      chunks = [];
      processor.onaudioprocess = (ev) => {
        chunks.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
      };
      const mute = audioCtx.createGain();
      mute.gain.value = 0;
      src.connect(analyser);
      src.connect(processor);
      processor.connect(mute);
      mute.connect(audioCtx.destination);
      recStarted = performance.now();
      const dur = ((window.health && window.health.record_sec) || 6) * 1000;
      setPhase("recording");
      const tick = () => {
        const left = Math.max(0, dur - (performance.now() - recStarted));
        countEl.textContent = String(Math.max(1, Math.ceil(left / 1000)));
        drawWave();
        if (phase === "recording") waveTimer = requestAnimationFrame(tick);
      };
      tick();
      recTimer = setTimeout(async () => {
        try {
          await finishRecording();
        } catch (err) {
          showError(String(err.message || err));
          setPhase("wait");
        } finally {
          busy = false;
        }
      }, dur);
    } catch (err) {
      busy = false;
      showError(
        "Could not open the microphone.\n\nAllow microphone access for this site in Chrome.\nClose Zoom / Meet / Discord.\nThen press Space again.\n\n" +
          err
      );
    }
  }

  function goAgain() {
    if (phase === "image") setPhase("wait");
  }

  function onKey(event) {
    if (event.code !== "Space" && event.key !== " ") return;
    event.preventDefault();
    if (phase === "wait") startRecording();
    else if (phase === "generating" && window.DemoB.skipReveal) window.DemoB.skipReveal();
    else if (phase === "image") goAgain();
  }

  async function start() {
    if (running) return;
    running = true;
    busy = false;
    clearError();
    setPhase("wait");
    try {
      await openMic();
      stream.getTracks().forEach((t) => {
        t.enabled = false;
      });
    } catch (err) {
      showError(
        "Could not open the microphone.\n\nAllow microphone access for this site in Chrome.\n\n" + err
      );
    }
  }

  function stop() {
    running = false;
    busy = false;
    stopCapture();
    clearTimeout(recTimer);
    if (revealAnim) cancelAnimationFrame(revealAnim);
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    setPhase("wait");
  }

  document.getElementById("b-speak").addEventListener("click", () => {
    if (phase === "wait") startRecording();
    else if (phase === "image") goAgain();
  });
  micSel.addEventListener("change", () => {
    if (running) openMic().catch((err) => showError(String(err)));
  });

  window.DemoB = { start, stop, onKey, skipReveal: null };
})();
