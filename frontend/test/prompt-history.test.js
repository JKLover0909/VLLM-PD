import assert from "node:assert/strict";
import test from "node:test";

import { IDLE, MAX_RECALLED_PROMPTS, collectPrompts, step, wantsRecall } from "../src/chat/prompt-history.js";

const threads = [
  { messages: [
    { role: "user", content: " một ", createdAt: 1 },
    { role: "assistant", content: "trả lời", createdAt: 2 },
    { role: "user", content: "hai", createdAt: 3 },
  ] },
  { messages: [
    { role: "user", content: "hai", createdAt: 4 },
    { role: "user", content: "   ", createdAt: 5 },
    { role: "user", content: "ba", createdAt: 6 },
  ] },
];

test("collects user prompts oldest-first, trimmed, without blanks or repeats", () => {
  assert.deepEqual(collectPrompts(threads), ["một", "hai", "ba"]);
  assert.deepEqual(collectPrompts(null), []);
  assert.deepEqual(collectPrompts([{ messages: null }, null]), []);
});

test("history is capped to the newest prompts", () => {
  const many = [{ messages: Array.from({ length: 150 }, (_, i) => ({ role: "user", content: `q${i}`, createdAt: i + 1 })) }];
  const prompts = collectPrompts(many);
  assert.equal(prompts.length, MAX_RECALLED_PROMPTS);
  assert.equal(prompts.at(-1), "q149");
});

test("Up walks back, stops at the oldest, Down walks forward and restores the draft", () => {
  const prompts = ["một", "hai", "ba"];
  let r = step(prompts, IDLE, "up", "đang gõ dở");
  assert.equal(r.value, "ba");
  r = step(prompts, r.state, "up", r.value);
  assert.equal(r.value, "hai");
  r = step(prompts, r.state, "up", r.value);
  assert.equal(r.value, "một");
  r = step(prompts, r.state, "up", r.value);
  assert.equal(r.value, "một", "stays on the oldest");
  r = step(prompts, r.state, "down", r.value);
  assert.equal(r.value, "hai");
  r = step(prompts, r.state, "down", r.value);
  r = step(prompts, r.state, "down", r.value);
  assert.equal(r.value, "đang gõ dở");
  assert.deepEqual(r.state, IDLE);
  assert.equal(step(prompts, r.state, "down", r.value), null);
});

test("nothing happens without history", () => {
  assert.equal(step([], IDLE, "up", "x"), null);
});

test("shrinking history never indexes out of range", () => {
  const r = step(["a"], { index: 7, saved: "s" }, "up", "x");
  assert.equal(r.value, "a");
});

test("Up starts only from an empty box or the very start; never hijacks text editing", () => {
  const base = { key: "ArrowUp", browsing: false, start: 0, end: 0 };
  assert.equal(wantsRecall({ ...base, value: "" }), true);
  assert.equal(wantsRecall({ ...base, value: "nháp" }), true, "caret at the start");
  assert.equal(wantsRecall({ ...base, value: "nháp", start: 4, end: 4 }), false, "caret at the end of a draft");
  assert.equal(wantsRecall({ ...base, value: "a\nb", start: 3, end: 3 }), false);
  assert.equal(wantsRecall({ ...base, value: "", shift: true }), false);
  assert.equal(wantsRecall({ ...base, value: "abc", start: 0, end: 2 }), false, "selection");
});

test("while browsing, Up/Down only act on the first/last line of a multi-line prompt", () => {
  const text = "dòng 1\ndòng 2";
  assert.equal(wantsRecall({ key: "ArrowUp", value: text, start: 3, end: 3, browsing: true }), true);
  assert.equal(wantsRecall({ key: "ArrowUp", value: text, start: 10, end: 10, browsing: true }), false);
  assert.equal(wantsRecall({ key: "ArrowDown", value: text, start: 10, end: 10, browsing: true }), true);
  assert.equal(wantsRecall({ key: "ArrowDown", value: text, start: 3, end: 3, browsing: true }), false);
  assert.equal(wantsRecall({ key: "ArrowDown", value: "x", start: 1, end: 1, browsing: false }), false);
  assert.equal(wantsRecall({ key: "Enter", value: "", start: 0, end: 0, browsing: true }), false);
});
