import assert from "node:assert/strict";
import test from "node:test";

import {
  CHAT_ENDPOINT,
  buildChatHistory,
  buildChatPayload,
  buildWorkPayload,
  formatChatError,
  streamChat,
  streamWork,
} from "../src/chat/chat-stream.js";

test("history keeps only finished user/assistant turns of this thread, newest 8", () => {
  const messages = [];
  for (let i = 0; i < 12; i += 1) {
    messages.push({ role: "user", content: `q${i}` });
    messages.push({ role: "assistant", content: `a${i}`, status: "done" });
  }
  messages.push({ role: "assistant", content: "", status: "error" });
  messages.push({ role: "assistant", content: "half", status: "interrupted" });
  messages.push({ role: "system", content: "ignore" });
  const history = buildChatHistory(messages);
  assert.equal(history.length, 8);
  assert.deepEqual(history.at(-1), { role: "assistant", content: "a11" });
  assert.ok(history.every((turn) => ["user", "assistant"].includes(turn.role)));
  assert.ok(!history.some((turn) => turn.content === "half"));
});

test("history entries are trimmed to the server limit", () => {
  const history = buildChatHistory([{ role: "user", content: "x".repeat(5000) }]);
  assert.equal(history[0].content.length, 4000);
});

test("payload adds attachments and web search only when asked", () => {
  const base = buildChatPayload({ question: "q", employeeId: "1", language: "vi" });
  assert.equal("attachment_ids" in base, false);
  assert.equal("web_search" in base, false);
  const full = buildChatPayload({
    question: "q", employeeId: "1", language: "vi", attachmentIds: ["a", "b"], webSearch: true,
  });
  assert.deepEqual(full.attachment_ids, ["a", "b"]);
  assert.equal(full.web_search, true);
});

test("new error codes are translated", () => {
  assert.match(formatChatError({ status: 410, code: "CHAT_ATTACHMENT_EXPIRED" }, "vi"), /hết hạn|đính kèm lại/i);
  assert.match(formatChatError({ status: 503, code: "CHAT_WEB_DISABLED" }, "vi"), /web/i);
  assert.match(formatChatError({ code: "CHAT_VISION_UNSUPPORTED", message: "x" }, "ja"), /画像/);
});

test("Work payload forwards any model id from the server catalog and omits an empty one", () => {
  const withModel = buildWorkPayload({ question: "q", employeeId: "1", language: "vi", modelId: "hingon" });
  assert.equal(withModel.model_id, "hingon");
  const noModel = buildWorkPayload({ question: "q", employeeId: "1", language: "vi", modelId: "" });
  assert.equal("model_id" in noModel, false);
  // No client-side allowlist: the server validates the id against its catalog.
  assert.equal(buildWorkPayload({ question: "q", employeeId: "1", language: "vi", modelId: "future-model" }).model_id, "future-model");
});

test("payload carries only chat fields", () => {
  const payload = buildChatPayload({
    question: "  Dịch câu này  ",
    history: [{ role: "user", content: "a" }],
    employeeId: "000000",
    language: "ja",
  });
  assert.deepEqual(payload, {
    question: "Dịch câu này",
    history: [{ role: "user", content: "a" }],
    employee_id: "000000",
    ui_language: "ja",
  });
  assert.equal(buildChatPayload({ question: "q", employeeId: "1", language: "en" }).ui_language, "vi");
});

function sseResponse(text) {
  const bytes = new TextEncoder().encode(text);
  return {
    ok: true,
    status: 200,
    body: new ReadableStream({
      start(controller) {
        controller.enqueue(bytes);
        controller.close();
      },
    }),
  };
}

test("streams from the chat endpoint and requires a terminal event", async () => {
  const seen = [];
  const events = [];
  await streamChat({ question: "q" }, (event) => events.push(event), undefined, async (url, options) => {
    seen.push({ url, body: JSON.parse(options.body) });
    return sseResponse('data: {"type":"token","content":"Xin chào"}\n\ndata: {"type":"done"}\n\n');
  });
  assert.equal(CHAT_ENDPOINT, "/chat/stream");
  assert.equal(seen[0].url, "/chat/stream");
  assert.deepEqual(events.map((event) => event.type), ["token", "done"]);

  await assert.rejects(
    streamChat({ question: "q" }, () => {}, undefined, async () => sseResponse('data: {"type":"token","content":"x"}\n\n')),
    /CHAT_INCOMPLETE_STREAM/,
  );
});

test("Work beta uses its own route and forwards tool events", async () => {
  const events = [];
  await streamWork({ question: "q" }, e => events.push(e.type), undefined, async url => {
    assert.equal(url, "/work/stream");
    return sseResponse('data: {"type":"tool","name":"mes_data"}\n\ndata: {"type":"done"}\n\n');
  });
  assert.deepEqual(events, ["tool", "done"]);
});

test("errors are translated into clear messages", () => {
  assert.match(formatChatError({ status: 429, message: "Bạn đang gửi câu hỏi quá nhanh." }, "vi"), /quá nhanh/);
  assert.match(formatChatError({ status: 503, code: "CHAT_DISABLED" }, "vi"), /chưa bật/);
  assert.match(formatChatError({ status: 503, code: "CHAT_DISABLED" }, "ja"), /無効/);
  assert.match(formatChatError({ status: 403, code: "INVALID_EMPLOYEE_ID" }, "vi"), /đăng nhập lại/i);
  assert.match(formatChatError({ message: "CHAT_INCOMPLETE_STREAM" }, "vi"), /gián đoạn/);
  assert.equal(formatChatError({ code: "CHAT_MODEL_UNAVAILABLE", message: "Model chat hiện không phản hồi." }, "vi"), "Model chat hiện không phản hồi.");
  assert.match(formatChatError(new TypeError("Failed to fetch"), "vi"), /kết nối/);
});

test("large SSE bursts reach history intact without artificial token splitting", async () => {
  const content = "日本語 và tiếng Việt 🚀".repeat(40);
  const token = { type: "token", content };
  const events = [];
  await streamChat({}, event => events.push(event), undefined, async () =>
    sseResponse(`data: ${JSON.stringify(token)}\n\ndata: {"type":"done"}\n\n`));
  assert.equal(events.length, 2);
  assert.deepEqual(events[0], token);
});
