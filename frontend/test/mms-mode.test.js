import test from "node:test";
import assert from "node:assert/strict";
import {
  MMS_ENDPOINTS,
  buildMmsPayload,
  canSubmitMmsQuestion,
  formatMmsErrorMessage,
  initialMmsState,
  reduceMmsEvent,
  resolveMmsPresence,
  stopMmsQuery,
  streamMmsQuery,
} from "../src/mms-mode.js";

test("buildMmsPayload trims question and includes employee_id when provided", () => {
  assert.deepEqual(
    buildMmsPayload({ sessionId: "s-1", question: "  Lịch bảo trì tuần này?  ", employeeId: "123456" }),
    { session_id: "s-1", question: "Lịch bảo trì tuần này?", employee_id: "123456" },
  );
  assert.deepEqual(
    buildMmsPayload({ sessionId: "s-2", question: "Tồn kho vật tư", employeeId: "" }),
    { session_id: "s-2", question: "Tồn kho vật tư" },
  );
});

test("canSubmitMmsQuestion requires both non-empty question and employeeId", () => {
  assert.equal(canSubmitMmsQuestion({ question: "Kiểm tra", employeeId: "000000" }), true);
  assert.equal(canSubmitMmsQuestion({ question: "   ", employeeId: "000000" }), false);
  assert.equal(canSubmitMmsQuestion({ question: "Kiểm tra", employeeId: "" }), false);
});

test("reduceMmsEvent handles token, meta, done, stopped, and error events", () => {
  let state = initialMmsState();
  state = reduceMmsEvent(state, { type: "meta", label: "Đang tra cứu MMS" });
  assert.equal(state.meta, "Đang tra cứu MMS");

  state = reduceMmsEvent(state, { type: "token", content: "Có 3 lệnh " });
  state = reduceMmsEvent(state, { type: "token", content: "bảo trì sắp đến hạn." });
  assert.equal(state.answer, "Có 3 lệnh bảo trì sắp đến hạn.");

  state = reduceMmsEvent(state, { type: "done", result: { pills: ["Xem chi tiết lệnh 1"] } });
  assert.equal(state.done, true);
  assert.deepEqual(state.pills, ["Xem chi tiết lệnh 1"]);

  const stopped = reduceMmsEvent(initialMmsState(), { type: "stopped" });
  assert.equal(stopped.done, true);
  assert.equal(stopped.stopped, true);

  const errored = reduceMmsEvent(initialMmsState(), { type: "error", code: "MMS_NOT_CONFIGURED", message: "Chưa cấu hình" });
  assert.equal(errored.done, true);
  assert.deepEqual(errored.error, { code: "MMS_NOT_CONFIGURED", message: "Chưa cấu hình" });
});

test("formatMmsErrorMessage maps 404/503/network errors to clear Vietnamese/Japanese copy", () => {
  const notReadyVi = formatMmsErrorMessage({ status: 404, message: "Not Found" }, "vi");
  assert.match(notReadyVi, /chưa được cấu hình|chưa sẵn sàng/i);
  const notReadyJa = formatMmsErrorMessage({ status: 404, message: "Not Found" }, "ja");
  assert.match(notReadyJa, /未設定|準備中/);

  const custom = formatMmsErrorMessage({ status: 500, code: "CUSTOM", message: "Lỗi riêng từ backend" }, "vi");
  assert.equal(custom, "Lỗi riêng từ backend");
});

test("streamMmsQuery posts to /mms/query/stream and forwards SSE events", async () => {
  let seenUrl = "";
  let seenBody = null;
  const encoder = new TextEncoder();
  const fakeFetch = async (url, init) => {
    seenUrl = url;
    seenBody = JSON.parse(init.body);
    const stream = new ReadableStream({
      start(controller) {
        controller.enqueue(encoder.encode('data: {"type":"token","content":"OK"}\n\ndata: {"type":"done","result":{"answer":"OK"}}\n\n'));
        controller.close();
      },
    });
    return new Response(stream, { status: 200, headers: { "content-type": "text/event-stream" } });
  };
  const events = [];
  await streamMmsQuery({ session_id: "s1", question: "test", employee_id: "000000" }, (e) => events.push(e), undefined, fakeFetch);
  assert.equal(seenUrl, MMS_ENDPOINTS.stream);
  assert.equal(seenBody.question, "test");
  assert.equal(events.length, 2);
});

test("stopMmsQuery posts to /mms/query/stop and swallows network errors", async () => {
  let seen = null;
  const ok = await stopMmsQuery({ sessionId: "s1", employeeId: "000000" }, async (url, init) => {
    seen = { url, body: JSON.parse(init.body) };
    return { ok: true };
  });
  assert.equal(ok, true);
  assert.equal(seen.url, MMS_ENDPOINTS.stop);
  assert.equal(await stopMmsQuery({ sessionId: "", employeeId: "000000" }), false);
  assert.equal(await stopMmsQuery({ sessionId: "s1", employeeId: "000000" }, async () => { throw new Error("down"); }), false);
});

test("resolveMmsPresence maps streaming, answering, and error states", () => {
  assert.equal(resolveMmsPresence({ state: "ready", detail: "" }, { streaming: true }).state, "working");
  assert.equal(resolveMmsPresence({ state: "ready", detail: "" }, { streaming: true, answering: true }).state, "answering");
  assert.equal(resolveMmsPresence({ state: "ready", detail: "" }, { error: true }).state, "error");
});
