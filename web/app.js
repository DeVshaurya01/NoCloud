// app.js -- chat UI orchestration. Spins up the worker, renders the conversation as
// message bubbles, streams assistant tokens, and updates the header stats. No inference
// here; the worker + WASM/WebGPU engine do all the math.
//
// Note: SmolLM2-135M is a *base* model (text completion, not instruction-tuned), so the
// "assistant" continues the running text rather than answering as a chatbot. The chat
// surface is a familiar skin over honest next-token completion.
import { CONFIG } from "./config.js";

const $ = (id) => document.getElementById(id);
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });

let ready = false;
let running = false;
let genStart = 0, genCount = 0, netRequests = 0;
let contextText = "";          // the running document the base model continues
let curBubbleText = null;      // text node of the streaming assistant bubble
let curCursor = null;

$("model").textContent = `${CONFIG.modelName} · ${CONFIG.scheme === 2 ? "INT4" : "INT8"}`;
$("backend").value = CONFIG.backend;

function initBackend(backend) {
  ready = false;
  $("overlay").style.display = "flex";
  $("installbar").style.width = "0%";
  $("installhint").textContent = `Initializing ${backend === "webgpu" ? "WebGPU" : "WASM-SIMD"} engine…`;
  worker.postMessage({
    type: "init",
    weightsUrl: CONFIG.weightsUrl, manifestUrl: CONFIG.manifestUrl,
    tokenizerDir: CONFIG.tokenizerDir, scheme: CONFIG.scheme, backend,
  });
}
initBackend(CONFIG.backend);

worker.onmessage = (e) => {
  const m = e.data;
  switch (m.type) {
    case "progress": {
      if (m.label !== "weights") return;
      const pct = m.total ? Math.round((m.received / m.total) * 100) : 0;
      $("installbar").style.width = pct + "%";
      const mb = (m.received / 1e6).toFixed(1);
      $("installhint").textContent = m.fromCache
        ? `Loading cached weights… ${mb} MB`
        : `Downloading weights (one-time)… ${mb} MB${m.total ? " · " + pct + "%" : ""}`;
      break;
    }
    case "ready":
      ready = true;
      $("installbar").style.width = "100%";
      $("overlay").style.display = "none";
      $("prompt").focus();
      break;
    case "token":
      streamToken(m.text);
      break;
    case "done":
      finishRun(m.stats);
      break;
    case "error":
      $("installhint").textContent = "Error: " + m.message;
      if (curBubbleText) streamToken(`\n[error] ${m.message}`);
      finishRun(null);
      break;
  }
};

// --- chat rendering ---
function addMessage(role, text) {
  $("empty")?.remove();
  const msg = document.createElement("div");
  msg.className = "msg " + role;
  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = role === "user" ? "You"[0] : "N";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  const who = document.createElement("div");
  who.className = "who";
  who.textContent = role === "user" ? "You" : "NoCloud";
  const t = document.createElement("div");
  t.className = "text";
  t.textContent = text || "";
  bubble.append(who, t);
  msg.append(avatar, bubble);
  $("threadInner").appendChild(msg);
  scrollDown();
  return t;
}
function scrollDown() { const th = $("thread"); th.scrollTop = th.scrollHeight; }

function streamToken(text) {
  if (!curBubbleText) return;
  curBubbleText.textContent += text;
  if (curCursor) curBubbleText.parentElement.appendChild(curCursor); // keep cursor at end
  genCount++;
  const secs = (performance.now() - genStart) / 1000;
  if (secs > 0) $("tps").textContent = (genCount / secs).toFixed(1);
  scrollDown();
}

// --- run lifecycle ---
function send() {
  if (!ready || running) return;
  const text = $("prompt").value.trim();
  if (!text) return;
  $("prompt").value = "";
  autosize();

  addMessage("user", text);
  contextText += (contextText ? "\n" : "") + text;

  // assistant bubble + blinking cursor
  curBubbleText = addMessage("assistant", "");
  curCursor = document.createElement("span");
  curCursor.className = "cursor";
  curBubbleText.parentElement.appendChild(curCursor);

  running = true;
  $("send").disabled = true;
  genStart = performance.now(); genCount = 0; netRequests = 0;
  $("tps").textContent = "0.0"; $("net").textContent = "0";

  worker.postMessage({
    type: "generate",
    prompt: contextText,
    maxTokens: +$("max").value,
    temperature: +$("temp").value,
    topK: +$("topk").value,
    topP: +$("topp").value,
    seed: (Math.random() * 1e9) | 0,
  });
}

function finishRun(stats) {
  running = false;
  $("send").disabled = false;
  if (curCursor) { curCursor.remove(); curCursor = null; }
  if (curBubbleText) contextText += "\n" + curBubbleText.textContent;
  curBubbleText = null;
  if (stats) {
    $("ttft").textContent = stats.ttftMs.toFixed(0);
    $("tps").textContent = stats.decodeTokPerSec.toFixed(1);
  }
  $("net").textContent = String(netRequests);
  $("prompt").focus();
}

// --- composer ---
const ta = $("prompt");
function autosize() { ta.style.height = "auto"; ta.style.height = Math.min(ta.scrollHeight, 200) + "px"; }
ta.addEventListener("input", autosize);
ta.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
});
$("send").addEventListener("click", send);

// suggestions
$("suggestions")?.addEventListener("click", (e) => {
  const sg = e.target.closest(".sg");
  if (!sg) return;
  ta.value = sg.dataset.p; autosize(); send();
});

// new chat
$("newchat").addEventListener("click", () => {
  if (running) worker.postMessage({ type: "stop" });
  contextText = "";
  $("threadInner").innerHTML = "";
  const empty = document.createElement("div");
  empty.className = "empty";
  empty.innerHTML = `<h2>New chat</h2><p>The conversation context has been cleared.</p>`;
  $("threadInner").appendChild(empty);
  $("ttft").textContent = "—"; $("tps").textContent = "—";
});

// settings popover
$("gear").addEventListener("click", () => $("settings").classList.toggle("open"));
document.addEventListener("click", (e) => {
  if (!$("settings").contains(e.target) && e.target !== $("gear")) $("settings").classList.remove("open");
});
for (const [r, v] of [["temp", "tempv"], ["topk", "topkv"], ["topp", "toppv"], ["max", "maxv"]]) {
  $(r).addEventListener("input", () => { $(v).textContent = $(r).value; });
}

// backend switch -> re-init engine
$("backend").addEventListener("change", (e) => {
  CONFIG.backend = e.target.value;
  initBackend(e.target.value);
});

// thesis made visible: count network requests while a run is active (must stay 0)
if (window.PerformanceObserver) {
  new PerformanceObserver((list) => {
    if (!running) return;
    netRequests += list.getEntries().length;
    $("net").textContent = String(netRequests);
  }).observe({ entryTypes: ["resource"] });
}
