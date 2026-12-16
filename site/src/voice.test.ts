import assert from "node:assert/strict";
import test from "node:test";
import { looksLikeEcho, stepVoice } from "./voice.ts";

test("a live turn listens, thinks, speaks, then listens again", () => {
  let phase = stepVoice("off", "start");
  assert.equal(phase, "listening");
  phase = stepVoice(phase, "heard");
  assert.equal(phase, "thinking");
  phase = stepVoice(phase, "reply");
  assert.equal(phase, "speaking");
  phase = stepVoice(phase, "done");
  assert.equal(phase, "listening");
});

test("barge-in cuts speaking and a denied mic turns the session off", () => {
  assert.equal(stepVoice("speaking", "barge"), "listening");
  assert.equal(stepVoice("speaking", "heard"), "thinking");
  assert.equal(stepVoice("listening", "denied"), "off");
  assert.equal(stepVoice("speaking", "stop"), "off");
});

test("the speaker's own sentence is treated as echo", () => {
  assert.equal(looksLikeEcho("I am sorry you are hurting", "I am sorry you are hurting today."), true);
  assert.equal(looksLikeEcho("my friend died this morning", "I am sorry you are hurting today."), false);
});
