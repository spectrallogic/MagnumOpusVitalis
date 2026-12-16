/**
 * Hands-free turn taking for the phone.
 *
 * Chrome on Android exposes the Web Speech API: recognition is Google's
 * recognizer (it leaves the device), and speechSynthesis speaks with a
 * voice already on the phone. Neither is a neural model we ship. If the
 * recognizer is missing, the page says so and keeps the keyboard.
 */

export type VoicePhase = "off" | "listening" | "thinking" | "speaking";
export type VoiceEvent = "start" | "heard" | "reply" | "done" | "barge" | "stop" | "denied";

export function stepVoice(phase: VoicePhase, event: VoiceEvent): VoicePhase {
  switch (event) {
    case "start":
      return phase === "off" ? "listening" : phase;
    case "heard":
      return phase === "listening" || phase === "speaking" ? "thinking" : phase;
    case "reply":
      return phase === "thinking" ? "speaking" : phase;
    case "done":
      return phase === "speaking" || phase === "thinking" ? "listening" : phase;
    case "barge":
      return phase === "speaking" || phase === "thinking" ? "listening" : phase;
    case "stop":
    case "denied":
      return "off";
    default:
      return phase;
  }
}

/** True when the mic almost certainly heard the speaker, not a new turn. */
export function looksLikeEcho(heard: string, spoken: string): boolean {
  const clean = (s: string) =>
    s
      .toLowerCase()
      .replace(/[^a-z0-9 ]/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  const h = clean(heard);
  const s = clean(spoken);
  if (h.length < 8 || s.length < 8) return false;
  if (s.includes(h) || h.includes(s)) return true;
  const hw = h.split(" ").filter((w) => w.length > 3);
  const sw = new Set(s.split(" ").filter((w) => w.length > 3));
  if (!hw.length || !sw.size) return false;
  let hit = 0;
  for (const w of hw) if (sw.has(w)) hit += 1;
  return hit / hw.length >= 0.6;
}

interface SpeechResultLike {
  readonly isFinal: boolean;
  readonly length: number;
  [index: number]: { transcript: string };
}

interface SpeechEventLike extends Event {
  resultIndex: number;
  results: ArrayLike<SpeechResultLike> & { length: number };
}

interface Rec extends EventTarget {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  start(): void;
  stop(): void;
  abort(): void;
  onresult: ((ev: SpeechEventLike) => void) | null;
  onerror: ((ev: Event & { error?: string }) => void) | null;
  onend: (() => void) | null;
}

type RecCtor = new () => Rec;

export function recognitionConstructor(): RecCtor | null {
  const w = window as unknown as { SpeechRecognition?: RecCtor; webkitSpeechRecognition?: RecCtor };
  return w.SpeechRecognition ?? w.webkitSpeechRecognition ?? null;
}

export interface LiveEar {
  start(): Promise<"ok" | "denied" | "missing">;
  stop(): void;
  /** Cancel anything being spoken and keep the session in listening. */
  interrupt(): void;
  speak(text: string): Promise<void>;
  readonly phase: VoicePhase;
}

export function attachVoice(handlers: {
  onPhase: (phase: VoicePhase) => void;
  onHeard: (text: string) => void;
  onError: (message: string) => void;
}): LiveEar {
  const Ctor = recognitionConstructor();
  let phase: VoicePhase = "off";
  let wanted = false;
  let rec: Rec | null = null;
  let lastSpoken = "";
  let speaking = false;

  function setPhase(next: VoicePhase): void {
    phase = next;
    handlers.onPhase(phase);
  }

  function ensureRec(): Rec | null {
    if (!Ctor) return null;
    if (rec) return rec;
    rec = new Ctor();
    rec.continuous = true;
    rec.interimResults = true;
    rec.lang = "en-US";
    rec.onresult = (ev) => {
      let finalText = "";
      for (let i = ev.resultIndex; i < ev.results.length; i++) {
        if (ev.results[i].isFinal) finalText += ev.results[i][0]?.transcript ?? "";
      }
      const heard = finalText.trim();
      if (!heard) return;
      if (speaking && looksLikeEcho(heard, lastSpoken)) return;
      if (speaking) {
        window.speechSynthesis?.cancel();
        speaking = false;
        setPhase(stepVoice(phase, "barge"));
      }
      setPhase(stepVoice(phase, "heard"));
      handlers.onHeard(heard);
    };
    rec.onerror = (ev) => {
      const code = ev.error ?? "unknown";
      if (code === "aborted" || code === "no-speech") return;
      if (code === "not-allowed" || code === "service-not-allowed") {
        wanted = false;
        setPhase(stepVoice(phase, "denied"));
        handlers.onError("Chrome blocked the microphone. Allow the mic for this site, then tap Live voice again.");
        return;
      }
      handlers.onError(`Microphone error: ${code}. You can keep typing.`);
    };
    rec.onend = () => {
      if (!wanted || speaking || phase === "off" || phase === "thinking") return;
      window.setTimeout(() => {
        try {
          rec?.start();
        } catch {
          /* start() throws if the recognizer is already running. */
        }
      }, 300);
    };
    return rec;
  }

  return {
    get phase() {
      return phase;
    },
    async start() {
      if (!Ctor) return "missing";
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        stream.getTracks().forEach((track) => track.stop());
      } catch {
        setPhase(stepVoice(phase, "denied"));
        return "denied";
      }
      const ear = ensureRec();
      if (!ear) return "missing";
      wanted = true;
      setPhase(stepVoice("off", "start"));
      try {
        ear.start();
      } catch {
        /* already started */
      }
      return "ok";
    },
    stop() {
      wanted = false;
      window.speechSynthesis?.cancel();
      speaking = false;
      try {
        rec?.abort();
      } catch {
        /* already stopped */
      }
      setPhase(stepVoice(phase, "stop"));
    },
    interrupt() {
      window.speechSynthesis?.cancel();
      speaking = false;
      setPhase(stepVoice(phase, "barge"));
      if (wanted) {
        try {
          rec?.start();
        } catch {
          /* already listening */
        }
      }
    },
    speak(text: string) {
      lastSpoken = text;
      if (!window.speechSynthesis) {
        setPhase(stepVoice(phase, "reply"));
        setPhase(stepVoice(phase, "done"));
        return Promise.resolve();
      }
      return new Promise((resolve) => {
        const utter = new SpeechSynthesisUtterance(text);
        utter.lang = "en-US";
        utter.rate = 1;
        const voices = window.speechSynthesis.getVoices();
        const voice =
          voices.find((item) => /en[-_]US/i.test(item.lang) && /google|natural|samantha|english/i.test(item.name)) ??
          voices.find((item) => /^en/i.test(item.lang));
        if (voice) utter.voice = voice;
        utter.onstart = () => {
          speaking = true;
        };
        utter.onend = () => {
          speaking = false;
          setPhase(stepVoice(phase, "done"));
          resolve();
        };
        utter.onerror = () => {
          speaking = false;
          setPhase(stepVoice(phase, "done"));
          resolve();
        };
        setPhase(stepVoice(phase, "reply"));
        window.speechSynthesis.cancel();
        window.speechSynthesis.speak(utter);
      });
    },
  };
}
