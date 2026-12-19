import test from "node:test";
import assert from "node:assert/strict";
import { deriveLiveHeartbeat } from "../src/live-telemetry.js";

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
