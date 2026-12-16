import "./style.css";
import { Life, conflictOf, layoutEmotions, strengthAt, type Thought, type Turn, type WorldPack } from "./engine";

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

const app = document.querySelector("#app") as HTMLElement;
app.innerHTML = `
  <header>
    <div class="brand">
      <strong>VITALIS</strong>
      <span id="host">loading the geometry…</span>
    </div>
    <div class="clock" id="clock">0s</div>
  </header>
  <p class="note" id="note"></p>
  <div class="field-wrap"><canvas id="field" width="800" height="520"></canvas></div>
  <div class="channels" id="channels"></div>
  <div class="thought" id="thought">(quiet)</div>
  <div class="log" id="log"></div>
  <div class="memories" id="memories"></div>
  <div class="controls">
    <button type="button" class="primary" id="story">Play the story</button>
    <button type="button" id="t30">+30s</button>
    <button type="button" id="t5">+5 min</button>
  </div>
  <form class="composer" id="form">
    <textarea id="input" rows="1" placeholder="Say something" enterkeyhint="send"></textarea>
    <button type="submit">Send</button>
  </form>
`;

const note = document.querySelector("#note") as HTMLElement;
const hostEl = document.querySelector("#host") as HTMLElement;
const clock = document.querySelector("#clock") as HTMLElement;
const canvas = document.querySelector("#field") as HTMLCanvasElement;
const channels = document.querySelector("#channels") as HTMLElement;
const thoughtEl = document.querySelector("#thought") as HTMLElement;
const log = document.querySelector("#log") as HTMLElement;
const memories = document.querySelector("#memories") as HTMLElement;
const input = document.querySelector("#input") as HTMLTextAreaElement;
const ctx = canvas.getContext("2d")!;

let life: Life | null = null;
let layout: { x: number; y: number }[] = [];
let busy = false;
let revealed = false;

function base(): string {
  return import.meta.env.BASE_URL || "./";
}

async function loadPack(): Promise<{ pack: WorldPack; which: "recommended" | "mechanism" }> {
  const recommended = await fetch(base() + "recommended.json");
  if (recommended.ok) return { pack: await recommended.json(), which: "recommended" };
  const mechanism = await fetch(base() + "mechanism.json");
  if (!mechanism.ok) throw new Error("No world file");
  return { pack: await mechanism.json(), which: "mechanism" };
}

function setNote(which: "recommended" | "mechanism", pack: WorldPack): void {
  const aligned =
    typeof pack.min_off_diagonal === "number" && pack.min_off_diagonal >= 0
      ? " On this checkpoint every pair of directions is positively aligned, so the red conflict lines stay dark."
      : "";
  const geometry =
    which === "recommended"
      ? `Emotion directions extracted from ${pack.model_id}, layer ${pack.layer}.${aligned}`
      : "Emotion geometry is a planted orthonormal basis, the fast demo.";
  note.innerHTML = `${geometry} The voice is a stand-in: replies are chosen by the steering vector, not sampled from the language model. A phone cannot add a vector inside the model’s residual stream. <button type="button" id="more">Why</button>`;
  document.querySelector("#more")?.addEventListener("click", () => {
    revealed = !revealed;
    const extra = document.querySelector("#why");
    if (extra) {
      extra.remove();
      return;
    }
    const p = document.createElement("span");
    p.id = "why";
    p.textContent =
      " Transformers.js and WebGPU can run a small model, but they do not expose the residual stream, so activation steering — the thing that makes the feeling change the next token — cannot run in the page. The pressure, forgetting, and subconscious here are the same math as the Python overlay. To steer a real model, run python -m vitalis chat on a computer.";
    note.appendChild(p);
  });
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

function showThought(thought: Thought | undefined): void {
  if (!thought || thought.source === "none") {
    thoughtEl.textContent = "(quiet)";
    thoughtEl.classList.remove("surprise");
    return;
  }
  const mark = thought.surprise ? "surprise · " : "";
  thoughtEl.textContent = `${mark}${thought.gloss}`;
  thoughtEl.classList.toggle("surprise", thought.surprise);
}

function pushTurn(turn: Turn): void {
  const box = document.createElement("div");
  box.className = "bubble user";
  box.innerHTML = `<div class="who">you</div><p>${escapeHtml(turn.user)}</p>`;
  log.appendChild(box);
  const reply = document.createElement("div");
  reply.className = "bubble vitalis";
  const top = topChannels(turn.emotion, life!.field.names);
  const recalled = turn.recalls.length
    ? `recalled ${turn.recalls.map((r) => r.trace.text.split("\n")[0].replace("User: ", "")).join("; ")}`
    : "nothing recalled";
  reply.innerHTML = `<div class="who">vitalis</div><p>${escapeHtml(turn.reply)}</p>
    <div class="meta">${top} · ${recalled}</div>
    ${turn.unsteered ? `<div class="aside">unsteered: ${escapeHtml(turn.unsteered)}</div>` : ""}`;
  log.appendChild(reply);
  log.scrollTop = log.scrollHeight;
  showThought(turn.thought);
}

function topChannels(values: Float64Array, names: string[]): string {
  return names
    .map((name, i) => ({ name, v: values[i] }))
    .sort((a, b) => Math.abs(b.v) - Math.abs(a.v))
    .slice(0, 2)
    .map((c) => `${c.name} ${c.v >= 0 ? "+" : ""}${c.v.toFixed(2)}`)
    .join("  ");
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
  showThought(thoughts[thoughts.length - 1]);
  render();
}

async function say(text: string, compare = false): Promise<void> {
  if (!life) return;
  const turn = life.respond(text, compare);
  pushTurn(turn);
  render();
}

async function playStory(): Promise<void> {
  if (!life || busy) return;
  busy = true;
  life = new Life(life.pack, 1);
  log.innerHTML = "";
  render();
  await say("Hello.");
  await say("My closest friend died this morning.", true);
  await flow(24);
  await flow(300);
  await say("I bought a box of paperclips.");
  await flow(12 * 60);
  await say("I walked past the park bench we always sat on.", true);
  busy = false;
}

async function send(text: string): Promise<void> {
  if (!life || busy || !text.trim()) return;
  busy = true;
  await say(text.trim(), true);
  busy = false;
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

document.querySelector("#story")!.addEventListener("click", () => void playStory());
document.querySelector("#t30")!.addEventListener("click", () => void flow(30));
document.querySelector("#t5")!.addEventListener("click", () => void flow(300));
document.querySelector("#form")!.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = input.value;
  input.value = "";
  void send(text);
});

loadPack()
  .then(({ pack, which }) => {
    life = new Life(pack, 1);
    layout = layoutEmotions(pack.gram);
    hostEl.textContent = which === "recommended" ? pack.model_id : "mechanism demo";
    setNote(which, pack);
    log.innerHTML = `<p class="empty">Nothing has happened yet. Play the story, or type. Time only moves when you ask it to — try +30s after something sharp.</p>`;
    render();
  })
  .catch((err: unknown) => {
    note.textContent = err instanceof Error ? err.message : "Could not load.";
  });

window.addEventListener("resize", () => render());
