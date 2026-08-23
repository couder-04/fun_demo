const screens = {
  menu: document.getElementById("screen-menu"),
  a: document.getElementById("screen-a"),
  b: document.getElementById("screen-b"),
};

const health = {
  yolo: false,
  whisper: false,
  api_key: false,
  record_sec: 6,
  show_text_sec: 2,
  reveal_sec: 3.2,
};
window.health = health;

let current = "menu";

function show(name) {
  current = name;
  Object.entries(screens).forEach(([key, el]) => {
    el.classList.toggle("hidden", key !== name);
  });
  if (name === "a") window.DemoA && window.DemoA.start();
  else window.DemoA && window.DemoA.stop();
  if (name === "b") window.DemoB && window.DemoB.start();
  else window.DemoB && window.DemoB.stop();
}

function toggleFullscreen() {
  if (!document.fullscreenElement) {
    document.documentElement.requestFullscreen().catch(() => {});
  } else {
    document.exitFullscreen().catch(() => {});
  }
}

async function pollHealth() {
  const el = document.getElementById("menu-status");
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    Object.assign(health, data);
    const bits = [];
    bits.push(data.yolo ? "YOLO ready" : data.yolo_error ? `YOLO: ${data.yolo_error}` : "YOLO loading…");
    bits.push(data.whisper ? `Whisper ready (${data.whisper_backend})` : data.whisper_error ? `Whisper: ${data.whisper_error}` : "Whisper loading…");
    bits.push(data.api_key ? "API key set" : "No API key — Demo B uses fallback art");
    el.textContent = bits.join("   ·   ");
    el.className = "menu-status" + (data.yolo_error || data.whisper_error ? " bad" : data.yolo && data.whisper ? " ok" : "");
    const sub = document.getElementById("b-wait-sub");
    if (sub) {
      sub.textContent = `We'll record ${Math.round(data.record_sec)} seconds  ·  then paint what you said`;
    }
    return data;
  } catch (err) {
    el.textContent = "Can't reach the local server. Is python web_app.py still running?";
    el.className = "menu-status bad";
    return null;
  }
}

document.querySelectorAll("[data-go]").forEach((btn) => {
  btn.addEventListener("click", () => show(btn.dataset.go));
});
document.querySelectorAll("[data-back]").forEach((btn) => {
  btn.addEventListener("click", () => show("menu"));
});
document.querySelectorAll("[data-full]").forEach((btn) => {
  btn.addEventListener("click", toggleFullscreen);
});

window.addEventListener("keydown", (event) => {
  if (event.repeat) return;
  const key = event.key;
  if (key === "f" || key === "F") {
    event.preventDefault();
    toggleFullscreen();
    return;
  }
  if (current === "menu") {
    if (key === "1") show("a");
    if (key === "2") show("b");
    return;
  }
  if (key === "Escape") {
    event.preventDefault();
    show("menu");
    return;
  }
  if (current === "a") window.DemoA.onKey(event);
  if (current === "b") window.DemoB.onKey(event);
});

setInterval(pollHealth, 2000);
pollHealth();
show("menu");
