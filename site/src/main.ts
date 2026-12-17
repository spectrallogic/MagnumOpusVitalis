import "./style.css";
import { Life, conflictOf, layoutEmotions, strengthAt, type Bubble, type Thought, type Turn, type WorldPack } from "./engine";
import { CACHE_NAME, initialView, reduceStatus, type ModelEvent, type ModelView } from "./modelStatus";
import { Host, preferredSize, type ReadyModel } from "./host";
import type { ChatTurn } from "./protocol";
import { attachVoice, type VoicePhase } from "./voice";

const COLOR: Record<string, string> = {
  joy: "#f0c14a",
  sadness: "#8eb4ff",
  anger: "#ef6b57",
  fear: "#c9a4ff",
  calm: "#7dcea0",
  curiosity: "#5ec8d8",
  affection: "#f3a4c0",
  disgust: "#b7c97a",
  surprise: "#f6e7a1",
};

const SYSTEM = "You are Vitalis. Reply in one or two short spoken sentences, in plain words.";

const STORY: { text: string; compare: boolean; gap: number }[] = [
  { text: "Hello.", compare: false, gap: 0 },
  { text: "My closest friend died this morning.", compare: true, gap: 24 },
  { text: "", compare: false, gap: 300 },
  { text: "I bought a box of paperclips.", compare: false, gap: 12 * 60 },
  { text: "I walked past the park bench we always sat on.", compare: true, gap: 0 },
];

const app = document.querySelector("#app") as HTMLElement;
app.innerHTML = `
  <header>
    <div class="brand">
      <strong>VITALIS</strong>
      <span id="host">opening…</span>
    </div>
    <div class="clock" id="clock">0s</div>
  </header>
  <p class="note" id="note"></p>
  <section class="model" id="model" aria-live="polite">
    <div class="model-title" id="model-title">Checking this phone</div>
    <p class="model-body" id="model-body">Looking for a saved copy of the model.</p>
    <p class="model-file" id="model-file"></p>
    <div class="progress indeterminate" id="progress"><span id="bar"></span></div>
    <div class="model-actions">
      <button type="button" id="retry" hidden>Retry</button>
      <button type="button" id="clear-model">Clear saved model</button>
    </div>
  </section>
  <div class="field-wrap"><canvas id="field" width="800" height="520"></canvas></div>
  <div class="channels" id="channels"></div>
  <section class="life" id="life" aria-label="Subconscious">
    <div class="life-head"><span>subconscious</span><span id="life-meta">quiet</span></div>
    <div class="substrate" id="substrate"></div>
    <div class="stack" id="stack"></div>
  </section>
  <div class="thought" id="thought">(quiet)</div>
  <div class="log" id="log"></div>
  <div class="memories" id="memories"></div>
  <p class="status" id="status"></p>
  <div class="controls">
    <button type="button" class="primary" id="story" disabled>Play the story</button>
    <button type="button" id="voice">Live voice</button>
    <button type="button" id="t30">+30s</button>
    <button type="button" id="t5">+5 min</button>
  </div>
  <form class="composer" id="form">
    <textarea id="input" rows="1" placeholder="Say something" enterkeyhint="send"></textarea>
    <button type="submit" id="send" disabled>Send</button>
  </form>
`;

const note = document.querySelector("#note") as HTMLElement;
const hostEl = document.querySelector("#host") as HTMLElement;
const clock = document.querySelector("#clock") as HTMLElement;
const canvas = document.querySelector("#field") as HTMLCanvasElement;
const channels = document.querySelector("#channels") as HTMLElement;
const thoughtEl = document.querySelector("#thought") as HTMLElement;
const lifeMeta = document.querySelector("#life-meta") as HTMLElement;
const substrateEl = document.querySelector("#substrate") as HTMLElement;
const stackEl = document.querySelector("#stack") as HTMLElement;
const log = document.querySelector("#log") as HTMLElement;
const memories = document.querySelector("#memories") as HTMLElement;
const statusEl = document.querySelector("#status") as HTMLElement;
const bar = document.querySelector("#bar") as HTMLElement;
const progressEl = document.querySelector("#progress") as HTMLElement;
const modelCard = document.querySelector("#model") as HTMLElement;
const modelTitle = document.querySelector("#model-title") as HTMLElement;
const modelBody = document.querySelector("#model-body") as HTMLElement;
const modelFile = document.querySelector("#model-file") as HTMLElement;
const retryBtn = document.querySelector("#retry") as HTMLButtonElement;
const clearBtn = document.querySelector("#clear-model") as HTMLButtonElement;
const storyBtn = document.querySelector("#story") as HTMLButtonElement;
const voiceBtn = document.querySelector("#voice") as HTMLButtonElement;
const sendBtn = document.querySelector("#send") as HTMLButtonElement;
const input = document.querySelector("#input") as HTMLTextAreaElement;
const ctx = canvas.getContext("2d")!;

let life: Life | null = null;
let modelView: ModelView = initialView();
const modelChunks = new Map();
let loadPlan: { base: string; prefer: "large" | "small" } | null = null;
let layout: { x: number; y: number }[] = [];
let model: ReadyModel | null = null;
let busy = false;
let epoch = 0;
let voicePhase: VoicePhase = "off";
let voiceTimer = 0;

const host = new Host();
const ear = attachVoice({
  onPhase: (phase) => {
    voicePhase = phase;
    voiceBtn.textContent = phase === "off" ? "Live voice" : phase === "speaking" || phase === "thinking" ? "Interrupt" : "Stop voice";
    voiceBtn.classList.toggle("live", phase !== "off");
    if (phase === "off") window.clearInterval(voiceTimer);
  },
  onHeard: (text) => {
    epoch += 1;
    host.abort();
    void respond(text, false, true, epoch);
  },
  onError: (message) => {
    statusEl.textContent = message;
  },
});

function base(): string {
  return new URL(import.meta.env.BASE_URL || "./", window.location.href).href;
}

function setStatus(text: string): void {
  statusEl.textContent = text;
}

function paintModel(view: ModelView): void {
  modelView = view;
  modelCard.dataset.phase = view.phase;
  modelTitle.textContent = view.title;
  modelBody.textContent = view.body;
  modelFile.textContent = view.fileLine;
  modelFile.hidden = !view.fileLine;
  progressEl.hidden = !view.showBar;
  progressEl.classList.toggle("indeterminate", view.indeterminate);
  bar.style.width = view.percent == null ? "" : `${view.percent}%`;
  retryBtn.hidden = !view.retry;
  hostEl.textContent = view.phase === "ready" ? view.body : view.title;
}

function showModel(event: ModelEvent): void {
  paintModel(reduceStatus(modelView, event, modelChunks));
}

function startModel(): void {
  if (!loadPlan) return;
  modelChunks.clear();
  showModel({ kind: "checking" });
  host.load(loadPlan.base, loadPlan.prefer);
}

function mechanismNote(ready: ReadyModel | null): void {
  const which = ready
    ? `Replies are sampled from ${ready.modelId} on this device (${ready.device}, ${ready.dtype}).`
    : "The shell is up. The card under this note says whether the model is already saved on this phone or still has to download.";
  const memory = !ready
    ? ""
    : ready.embedder
      ? "What you say is read by MiniLM, on this device, against the emotion probes, and that reading moves the field. The same embedder is what memory matches on."
      : "The memory embedder did not start, so the field is read from word-embedding cosines only and recall is off.";
  const steer = !ready
    ? "Emotion and the surfaced thought steer the next-token logits together."
    : ready.steering
      ? "Emotion and the surfaced thought steer the next-token logits together."
      : "Steering is unavailable: this checkpoint's logit table did not load, so the reply is the model's own words and the feeling is not added to the logits.";
  note.innerHTML = `${which} ${steer} The layers under the ring are the subconscious: memories and links, candidate futures, then filters. ${memory} <button type="button" id="more">How</button>`;
  document.querySelector("#more")?.addEventListener("click", () => {
    const extra = document.querySelector("#why");
    if (extra) {
      extra.remove();
      return;
    }
    const span = document.createElement("span");
    span.id = "why";
    span.textContent =
      " The ONNX graph has no residual stream, so this page cannot run the RMSNorm write gate. The logit bias is the stand-in: the feeling, plus the surfaced thought projected onto the emotion directions, shifts each token by the cosine of that token's own embedding. Benefit and risk in the stack are heuristics (on-topic, and opposed to the mood). Accuracy is how grounded a candidate is in a stored trace. Affect is the cosine with the current feeling. People and ideas named under a memory are a word list, not the model's judgment. The system prompt does not name an emotion, and it does not list the candidates that were pruned. Nothing on this page is a canned reply.";
    note.appendChild(span);
  });
}

async function loadPack(): Promise<WorldPack> {
  const recommended = await fetch(base() + "recommended.json");
  if (recommended.ok) return recommended.json();
  const mechanism = await fetch(base() + "mechanism.json");
  if (!mechanism.ok) throw new Error("No world file");
  return mechanism.json();
}

function render(): void {
  if (!life) return;
  const f = life.field;
  clock.textContent = formatTime(f.t);
  drawField();
  channels.innerHTML = f.names
    .map((name, i) => {
      const feel = Math.max(-1, Math.min(1, f.a[i]));
      const mood = Math.max(-1, Math.min(1, f.m[i]));
      const color = COLOR[name] ?? "#e4b15a";
      const feelStyle =
        feel < 0
          ? `width:${Math.abs(feel) * 100}%;background:transparent;box-shadow:inset 0 0 0 1.5px ${color}`
          : `width:${feel * 100}%;background:${color}`;
      return `<div class="ch"><span>${name}</span>
        <span class="track">
          <span class="mood" style="width:${Math.abs(mood) * 100}%;background:${color}"></span>
          <span class="feel" style="${feelStyle}"></span>
        </span>
        <b>${feel >= 0 ? "+" : ""}${feel.toFixed(2)}</b></div>`;
    })
    .join("");
  memories.innerHTML = life.traces
    .slice()
    .reverse()
    .map((tr) => {
      const w = strengthAt(tr, f.t);
      const cls = [tr.faded ? "faded" : "", tr.source === "imagined" ? "imagined" : ""].filter(Boolean).join(" ");
      return `<article class="card ${cls}" style="opacity:${Math.max(0.35, Math.min(1, w / 2))}">
        <div class="tag">${tr.source} · ${w.toFixed(2)}</div>
        ${escapeHtml(tr.text.replace(/\s+/g, " ").slice(0, 140))}
      </article>`;
    })
    .join("");
  const forgotten = life.forgotten.slice(-2);
  if (forgotten.length) {
    memories.insertAdjacentHTML(
      "beforeend",
      forgotten.map((g) => `<article class="card gone"><div class="tag">forgotten</div>${escapeHtml(g.text.slice(0, 80))}</article>`).join(""),
    );
  }
}

function drawField(): void {
  if (!life) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const w = rect.width;
  const h = rect.height;
  ctx.clearRect(0, 0, w, h);
  const cx = w / 2;
  const cy = h / 2 + 4;
  const radius = Math.min(w, h) * 0.36;

  ctx.strokeStyle = "rgba(228,177,90,0.18)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(cx, cy, radius, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(cx, cy, radius * 0.62, 0, Math.PI * 2);
  ctx.stroke();

  const f = life.field;
  const conflict = conflictOf(f.a, f.gram);
  for (let i = 0; i < f.k; i++) {
    for (let j = i + 1; j < f.k; j++) {
      const opp = Math.max(0, -f.gram[i][j]);
      if (opp < 0.05) continue;
      const both = Math.max(0, f.a[i]) * Math.max(0, f.a[j]);
      const p = place(i, cx, cy, radius);
      const q = place(j, cx, cy, radius);
      ctx.strokeStyle = `rgba(239,107,87,${0.15 + both * 1.4})`;
      ctx.lineWidth = 1 + both * 3;
      ctx.beginPath();
      ctx.moveTo(p.x, p.y);
      ctx.lineTo(q.x, q.y);
      ctx.stroke();
    }
  }

  const pressure = Math.min(1, normOf(f.P) / 4);
  const glow = ctx.createRadialGradient(cx, cy, 4, cx, cy, radius * (0.35 + pressure));
  glow.addColorStop(0, `rgba(228,177,90,${0.18 + pressure * 0.35})`);
  glow.addColorStop(1, "rgba(228,177,90,0)");
  ctx.fillStyle = glow;
  ctx.beginPath();
  ctx.arc(cx, cy, radius, 0, Math.PI * 2);
  ctx.fill();

  for (let i = 0; i < f.k; i++) {
    const p = place(i, cx, cy, radius);
    const color = COLOR[f.names[i]] ?? "#e4b15a";
    const mag = Math.max(0, f.a[i]);
    const r = 7 + mag * 22;
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.18 + Math.min(0.8, Math.abs(f.m[i]));
    ctx.beginPath();
    ctx.arc(p.x, p.y, r + 8, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalAlpha = f.a[i] < 0 ? 0.45 : 0.9;
    ctx.beginPath();
    ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
    ctx.fill();
    if (f.a[i] < 0) {
      ctx.globalAlpha = 0.9;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    const dx = p.x - cx;
    const dy = p.y - cy;
    const len = Math.hypot(dx, dy) || 1;
    const lx = p.x + (dx / len) * (r + 11);
    const ly = p.y + (dy / len) * (r + 11);
    ctx.fillStyle = "#f4e7d6";
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineWidth = 3;
    ctx.strokeStyle = "rgba(16,12,9,0.9)";
    ctx.strokeText(f.names[i], lx, ly);
    ctx.fillText(f.names[i], lx, ly);
  }
  if (conflict > 0.02) {
    ctx.fillStyle = "#ef6b57";
    ctx.font = "12px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(`conflict ${conflict.toFixed(2)}`, 12, 20);
  }
}

function place(i: number, cx: number, cy: number, radius: number): { x: number; y: number } {
  const p = layout[i] ?? { x: Math.cos(i), y: Math.sin(i) };
  let max = 0.001;
  for (const q of layout) max = Math.max(max, Math.hypot(q.x, q.y));
  return { x: cx + (p.x / max) * radius, y: cy + (p.y / max) * radius };
}

function normOf(v: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  return Math.sqrt(s);
}

function showThought(thought: Thought | undefined, bubble?: Bubble | null): void {
  if (!thought || thought.source === "none") {
    thoughtEl.textContent = "(quiet)";
    thoughtEl.classList.remove("surprise");
  } else {
    const mark = thought.surprise ? "surprise · " : "";
    thoughtEl.textContent = `${mark}${thought.gloss}`;
    thoughtEl.classList.toggle("surprise", thought.surprise);
  }
  if (bubble) paintBubble(bubble);
}

function paintBubble(bubble: Bubble): void {
  lifeMeta.textContent = bubble.surfaced.length ? "surfaced" : "filtering";
  substrateEl.textContent = bubble.notes.join("  ·  ");
  const rows = [...bubble.rows.filter((row) => row.status === "surfaced"), ...bubble.rows.filter((row) => row.status !== "surfaced")].slice(0, 8);
  stackEl.innerHTML = rows
    .map((row) => {
      const pruned = row.status.startsWith("pruned");
      const by = pruned ? row.status.replace("pruned-", "") : row.status;
      return `<article class="row ${pruned ? "pruned" : "up"}">
        <div class="row-top"><b>${escapeHtml(row.gloss)}</b><span>${escapeHtml(by)}</span></div>
        <div class="scores">benefit ${row.benefit.toFixed(2)} · risk ${row.risk.toFixed(2)} · acc ${row.accuracy.toFixed(2)} · affect ${row.affect.toFixed(2)}</div>
      </article>`;
    })
    .join("");
}

function topChannels(values: Float64Array, names: string[]): string {
  return names
    .map((name, i) => ({ name, v: values[i] }))
    .sort((a, b) => Math.abs(b.v) - Math.abs(a.v))
    .slice(0, 2)
    .map((c) => `${c.name} ${c.v >= 0 ? "+" : ""}${c.v.toFixed(2)}`)
    .join("  ");
}

function history(): ChatTurn[] {
  if (!life) return [];
  return life.messages.slice(-6).map((message) => ({
    role: message.role === "assistant" ? "assistant" : "user",
    content: message.content,
  }));
}

async function flow(seconds: number): Promise<void> {
  if (!life) return;
  const chunks = Math.min(28, Math.max(6, Math.round(seconds / 12)));
  const step = seconds / chunks;
  for (let i = 0; i < chunks; i++) {
    life.pass(step);
    render();
    await wait(24);
  }
  const thoughts = life.dwell(2);
  showThought(thoughts[thoughts.length - 1], life.lastBubble);
  render();
}

async function respond(text: string, compare: boolean, speak: boolean, mine: number): Promise<void> {
  if (!life || !model || !text.trim()) return;
  busy = true;
  const clean = text.trim();
  const userBox = document.createElement("div");
  userBox.className = "bubble user";
  userBox.innerHTML = `<div class="who">you</div><p>${escapeHtml(clean)}</p>`;
  log.appendChild(userBox);
  const replyBox = document.createElement("div");
  replyBox.className = "bubble vitalis";
  replyBox.innerHTML = `<div class="who">vitalis</div><p class="body">…</p><div class="meta"></div>`;
  log.appendChild(replyBox);
  log.scrollTop = log.scrollHeight;
  const body = replyBox.querySelector(".body") as HTMLElement;
  const meta = replyBox.querySelector(".meta") as HTMLElement;
  try {
    setStatus(compare ? "Sampling with the feeling, and once with it held at zero…" : "Sampling…");
    const sensed = await host.sense(clean);
    if (mine !== epoch) return;
    const opened = life.openTurn(clean, Float64Array.from(sensed.appraisal), Float64Array.from(sensed.embedding));
    showThought(opened.thought, opened.bubble);
    render();
    const messages: ChatTurn[] = [{ role: "system", content: SYSTEM }, ...history(), { role: "user", content: clean }];
    let unsteered = "";
    if (compare) {
      body.textContent = "sampling the same prompt with the feeling held at zero…";
      unsteered = await host.generate(messages, Array.from(opened.coeffs, () => 0));
      if (mine !== epoch) return;
    }
    body.textContent = "…";
    const reply = await host.generate(messages, Array.from(opened.coeffs), (partial) => {
      if (mine !== epoch) return;
      body.textContent = partial || "…";
      log.scrollTop = log.scrollHeight;
    });
    if (mine !== epoch) return;
    const replySense = reply ? await host.sense(reply) : { appraisal: [], embedding: [] };
    if (mine !== epoch) return;
    const turn: Turn = life.closeTurn(reply || "…", Float64Array.from(replySense.embedding), unsteered);
    body.textContent = turn.reply || "(empty)";
    const recalled = turn.recalls.length
      ? `recalled ${turn.recalls.map((item) => item.trace.text.split("\n")[0].replace("User: ", "")).join("; ")}`
      : "nothing recalled";
    meta.textContent = `${topChannels(turn.emotion, life.field.names)} · ${recalled}`;
    if (turn.unsteered) {
      const aside = document.createElement("div");
      aside.className = "aside";
      aside.textContent = `feeling held at zero: ${turn.unsteered}`;
      replyBox.appendChild(aside);
    }
    showThought(turn.thought);
    render();
    setStatus(voicePhase === "off" ? "" : "Listening…");
    if (speak && turn.reply && voicePhase !== "off") await ear.speak(turn.reply);
  } catch (error) {
    if (mine !== epoch) return;
    body.textContent = "The model stopped before it finished.";
    setStatus(error instanceof Error ? error.message : "The model stopped.");
  } finally {
    if (mine === epoch) busy = false;
  }
}

async function playStory(): Promise<void> {
  if (!life || !model || busy) return;
  epoch += 1;
  const mine = epoch;
  busy = true;
  life = new Life(life.pack, 1);
  log.innerHTML = "";
  render();
  try {
    for (const beat of STORY) {
      if (mine !== epoch) return;
      if (beat.text) {
        busy = false;
        await respond(beat.text, beat.compare, false, mine);
        busy = true;
      }
      if (beat.gap && mine === epoch) await flow(beat.gap);
    }
  } finally {
    if (mine === epoch) busy = false;
  }
}

function formatTime(t: number): string {
  if (t < 90) return `${t.toFixed(0)}s`;
  const m = Math.floor(t / 60);
  const s = Math.round(t % 60);
  return `${m}m ${s}s`;
}

function escapeHtml(s: string): string {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
}

function wait(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function startVoiceClock(): void {
  window.clearInterval(voiceTimer);
  voiceTimer = window.setInterval(() => {
    if (!life || voicePhase === "off" || voicePhase === "thinking") return;
    life.pass(0.5);
    render();
  }, 500);
}

host.onModel = (event) => {
  if (model && event.kind !== "cleared") return;
  showModel(event);
};

host.onReady = (ready) => {
  model = ready;
  showModel({ kind: "ready", label: ready.modelId, device: ready.device, dtype: ready.dtype, steering: ready.steering });
  storyBtn.disabled = false;
  sendBtn.disabled = false;
  mechanismNote(ready);
  setStatus("");
  log.innerHTML = `<p class="empty">Ask something, tap Live voice, or play the story. The two sharp lines in the story also sample once with the feeling held at zero, so you can see what the bias changed.</p>`;
};

host.onError = (message) => {
  if (!model) showModel({ kind: "error", message });
};

retryBtn.addEventListener("click", () => {
  if (!loadPlan) return;
  model = null;
  storyBtn.disabled = true;
  sendBtn.disabled = true;
  startModel();
});
clearBtn.addEventListener("click", () => void clearSavedModel());

async function clearSavedModel(): Promise<void> {
  clearBtn.disabled = true;
  try {
    if (typeof caches === "undefined") {
      showModel({ kind: "error", message: "This browser has no saved-file storage." });
      return;
    }
    const had = await caches.has(CACHE_NAME);
    const removed = had ? await caches.delete(CACHE_NAME) : false;
    showModel({ kind: "cleared", removed });
  } catch (error) {
    showModel({ kind: "error", message: error instanceof Error ? error.message : "Could not clear the saved model." });
  } finally {
    clearBtn.disabled = false;
  }
}

storyBtn.addEventListener("click", () => void playStory());
voiceBtn.addEventListener("click", () => {
  if (!model) {
    setStatus("Live voice starts once the model has finished downloading.");
    return;
  }
  if (voicePhase === "speaking" || voicePhase === "thinking") {
    epoch += 1;
    host.abort();
    ear.interrupt();
    busy = false;
    setStatus("Listening…");
    return;
  }
  if (voicePhase !== "off") {
    ear.stop();
    setStatus("");
    return;
  }
  void ear.start().then((result) => {
    if (result === "missing") {
      setStatus("This browser has no speech recognizer. Chrome on the Pixel does. You can still type.");
      return;
    }
    if (result === "denied") {
      setStatus("Chrome blocked the microphone. Allow the mic for this site, then tap Live voice again.");
      return;
    }
    startVoiceClock();
    setStatus("Listening… speak, and Vitalis will answer aloud. Tap Interrupt to cut it off.");
  });
});
document.querySelector("#t30")!.addEventListener("click", () => void flow(30));
document.querySelector("#t5")!.addEventListener("click", () => void flow(300));
document.querySelector("#form")!.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = input.value;
  input.value = "";
  if (!model) {
    setStatus("The model is not ready yet. You can move time with +30s while you wait.");
    return;
  }
  epoch += 1;
  void respond(text, false, voicePhase !== "off", epoch);
});

loadPack()
  .then((pack) => {
    life = new Life(pack, 1);
    layout = layoutEmotions(pack.gram);
    mechanismNote(null);
    log.innerHTML = `<p class="empty">The field is live. The first reply waits until the model is ready. +30s and +5 min work now.</p>`;
    render();
    paintModel(initialView());
    loadPlan = { base: base(), prefer: preferredSize() };
    startModel();
  })
  .catch((err: unknown) => {
    note.textContent = err instanceof Error ? err.message : "Could not load.";
  });

window.addEventListener("resize", () => render());
