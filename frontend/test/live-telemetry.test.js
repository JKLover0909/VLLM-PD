import test from "node:test";
import assert from "node:assert/strict";
import {
  appendStatusStep,
  deriveLiveHeartbeat,
  formatResponseTime,
  typingEnergyLevel,
} from "../src/live-telemetry.js";

test("appendStatusStep records distinct real SSE stages in order and never invents steps", () => {
  assert.deepEqual(appendStatusStep([], ""), []);
  assert.deepEqual(appendStatusStep([], "   "), []);

  let steps = appendStatusStep([], "Đang xác định loại câu hỏi...");
  assert.deepEqual(steps, ["Đang xác định loại câu hỏi..."]);

  // Duplicate consecutive SSE status does not create a duplicate row.
  steps = appendStatusStep(steps, "Đang xác định loại câu hỏi...");
  assert.equal(steps.length, 1);

  steps = appendStatusStep(steps, "Đang tìm nguồn tài liệu phù hợp...");
  steps = appendStatusStep(steps, "Đang tổng hợp câu trả lời...");
  assert.deepEqual(steps, [
    "Đang xác định loại câu hỏi...",
    "Đang tìm nguồn tài liệu phù hợp...",
    "Đang tổng hợp câu trả lời...",
  ]);
});

test("appendStatusStep bounds history to maxSteps so rapid tool status updates never overflow the bubble", () => {
  let steps = [];
  for (let i = 1; i <= 8; i += 1) {
    steps = appendStatusStep(steps, `Bước ${i}`, 5);
  }
  assert.equal(steps.length, 5);
  assert.equal(steps[0], "Bước 4");
  assert.equal(steps[4], "Bước 8");
});

test("deriveLiveHeartbeat reflects real health, composing, working, answering and error states in VI and JA", () => {
  const checking = deriveLiveHeartbeat({ health: "checking", state: "ready", language: "vi" });
  assert.equal(checking.tone, "checking");
  assert.match(checking.label, /Kết nối/i);

  const offline = deriveLiveHeartbeat({ health: "offline", state: "ready", language: "ja" });
  assert.equal(offline.tone, "offline");
  assert.match(offline.label, /未接続|オフライン/);

  const readyVi = deriveLiveHeartbeat({ health: "online", state: "ready", language: "vi" });
  assert.equal(readyVi.tone, "online");
  assert.equal(readyVi.active, false);

  const composingJa = deriveLiveHeartbeat({ health: "online", state: "composing", language: "ja" });
  assert.equal(composingJa.tone, "composing");
  assert.equal(composingJa.active, true);

  const working = deriveLiveHeartbeat({
    health: "online",
    state: "working",
    detail: "Đang truy vấn dữ liệu MES...",
    language: "vi",
  });
  assert.equal(working.tone, "working");
  assert.equal(working.active, true);
  assert.equal(working.detail, "Đang truy vấn dữ liệu MES...");

  const answering = deriveLiveHeartbeat({ health: "online", state: "answering", language: "vi" });
  assert.equal(answering.tone, "answering");
  assert.equal(answering.active, true);

  const err = deriveLiveHeartbeat({ health: "online", state: "error", language: "vi" });
  assert.equal(err.tone, "error");
});

test("formatResponseTime formats real measured milliseconds concisely and ignores invalid values", () => {
  assert.equal(formatResponseTime(null), "");
  assert.equal(formatResponseTime(undefined), "");
  assert.equal(formatResponseTime(-100), "");
  assert.equal(formatResponseTime(0), "");
  assert.equal(formatResponseTime(420, "vi"), "0.4s");
  assert.equal(formatResponseTime(3912, "vi"), "3.9s");
  assert.equal(formatResponseTime(3912, "ja"), "3.9秒");
  assert.equal(formatResponseTime(65_400, "vi"), "1m 5s");
  assert.equal(formatResponseTime(65_400, "ja"), "1分5秒");
});

test("typingEnergyLevel scales bounded composer glow from real draft activity", () => {
  assert.equal(typingEnergyLevel(""), 0);
  assert.ok(typingEnergyLevel("Xin chào") > 0);
  assert.ok(typingEnergyLevel("x".repeat(500)) <= 1);
});
