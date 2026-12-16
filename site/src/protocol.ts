export interface ChatTurn {
  role: "system" | "user" | "assistant";
  content: string;
}

export type HostIn =
  | { type: "load"; base: string; prefer: "large" | "small" }
  | { type: "sense"; id: number; text: string }
  | { type: "generate"; id: number; messages: ChatTurn[]; coeffs: number[]; maxNewTokens: number }
  | { type: "abort" };

export type HostOut =
  | { type: "progress"; label: string; ratio: number }
  | { type: "ready"; modelId: string; device: string; dtype: string; slug: string; embedder: boolean }
  | { type: "sense"; id: number; appraisal: number[]; embedding: number[] }
  | { type: "token"; id: number; text: string }
  | { type: "done"; id: number; text: string }
  | { type: "error"; message: string };
