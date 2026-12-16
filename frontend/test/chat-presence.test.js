import assert from "node:assert/strict";
import test from "node:test";
import { resolveChatPresence } from "../src/chat/chat-presence.js";

test("resolveChatPresence maps idle, composing, uploading and pending files", () => {
  assert.deepEqual(resolveChatPresence({}), { state: "ready", detail: "" });
  assert.deepEqual(resolveChatPresence({ draft: "  Xin chào  " }), { state: "composing", detail: "" });
  assert.deepEqual(
    resolveChatPresence({ pending: [{ status: "ready" }] }),
    { state: "composing", detail: "" },
  );
  assert.deepEqual(
    resolveChatPresence({ pending: [{ status: "uploading" }], uploadingLabel: "Đang tải lên…" }),
    { state: "working", detail: "Đang tải lên…" },
  );
});

test("resolveChatPresence tracks streaming working vs answering with real status text", () => {
  assert.deepEqual(
    resolveChatPresence({
      streaming: true,
      streamStatus: "Đang tìm web…",
      lastAssistant: { status: "streaming", content: "" },
    }),
    { state: "working", detail: "Đang tìm web…" },
  );
  assert.deepEqual(
    resolveChatPresence({
      streaming: true,
      streamStatus: "Đang tìm web…",
      lastAssistant: { status: "streaming", content: "Kết quả" },
    }),
    { state: "answering", detail: "" },
  );
});

test("resolveChatPresence maps errors and stopped turns without hiding typing recovery", () => {
  assert.deepEqual(
    resolveChatPresence({ error: "Mất kết nối", streaming: true }),
    { state: "error", detail: "" },
  );
  assert.deepEqual(
    resolveChatPresence({ lastAssistant: { status: "error", content: "" } }),
    { state: "error", detail: "" },
  );
  assert.deepEqual(
    resolveChatPresence({ lastAssistant: { status: "stopped", content: "Một phần" } }),
    { state: "stopped", detail: "" },
  );
  // Typing a new draft moves presence from stopped/error of an old turn to composing.
  assert.deepEqual(
    resolveChatPresence({
      draft: "Thử lại câu mới",
      lastAssistant: { status: "stopped", content: "Một phần" },
    }),
    { state: "composing", detail: "" },
  );
  assert.deepEqual(
    resolveChatPresence({
      draft: "Thử lại câu mới",
      lastAssistant: { status: "error", content: "" },
    }),
    { state: "composing", detail: "" },
  );
  // Pending attachment error still shows error.
  assert.deepEqual(
    resolveChatPresence({ pending: [{ status: "error", error: "Quá lớn" }] }),
    { state: "error", detail: "" },
  );
});
