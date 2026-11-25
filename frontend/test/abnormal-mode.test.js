import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

import {
  buildAbnormalPayload,
  canSubmitAbnormalQuestion,
  initialAbnormalState,
  reduceAbnormalEvent,
  resolveAbnormalPresence,
  shouldApplyAbnormalEvent,
  stopAbnormalQuery,
} from "../src/abnormal-mode.js";
import { shouldApplyStreamEvent } from "../src/query-stream.js";

test("rejects Abnormal questions without an employee for every entry path", () => {
  assert.equal(canSubmitAbnormalQuestion({ question: "starter", employeeId: "" }), false);
  assert.equal(canSubmitAbnormalQuestion({ question: "free input", employeeId: undefined }), false);
  assert.equal(canSubmitAbnormalQuestion({ question: "valid", employeeId: "E1" }), true);
});

test("builds authenticated Abnormal payload without undefined employee IDs", () => {
  assert.deepEqual(
    buildAbnormalPayload({ sessionId: "s1", question: "  phiếu tồn đọng  ", employeeId: "E1" }),
    { session_id: "s1", question: "phiếu tồn đọng", employee_id: "E1" },
  );
  assert.equal("employee_id" in buildAbnormalPayload({ sessionId: "s1", question: "q" }), false);
});

test("applies stream events only to their active turn and controller", () => {
  const controller = new AbortController();
  const otherController = new AbortController();
  assert.equal(shouldApplyAbnormalEvent({ turnId: "t2", activeTurnId: "t2", controller, activeController: controller }), true);
  assert.equal(shouldApplyAbnormalEvent({ turnId: "t1", activeTurnId: "t2", controller, activeController: controller }), false);
  assert.equal(shouldApplyAbnormalEvent({ turnId: "t2", activeTurnId: "t2", controller, activeController: otherController }), false);
});

test("reduces terminal Abnormal events and preserves backend error codes", () => {
  let state = reduceAbnormalEvent(initialAbnormalState(), { type: "error", code: "LLM_BUSY", message: "Busy" });
  assert.deepEqual(state.error, { code: "LLM_BUSY", message: "Busy" });
  state = reduceAbnormalEvent(state, { type: "done", result: { answer: "done" } });
  assert.equal(state.done, true);
  assert.equal(state.answer, "done");
});

test("done stores pills from the agent result", () => {
  const next = reduceAbnormalEvent(initialAbnormalState(), {
    type: "done",
    result: { answer: "x", pills: ["Xem chi tiết phiếu đầu tiên"] },
  });
  assert.deepEqual(next.pills, ["Xem chi tiết phiếu đầu tiên"]);
  assert.deepEqual(initialAbnormalState().pills, []);
});

test("stopped and error do not invent pills", () => {
  assert.deepEqual(reduceAbnormalEvent(initialAbnormalState(), { type: "stopped" }).pills, []);
  assert.deepEqual(reduceAbnormalEvent(initialAbnormalState(), { type: "error", code: "X" }).pills, []);
});

test("posts Abnormal stop with session and employee without blocking UI", async () => {
  const seen = [];
  const result = await stopAbnormalQuery(
    { sessionId: "s1", employeeId: "E1" },
    async (url, options) => {
      seen.push({ url, body: JSON.parse(options.body), method: options.method });
      return { ok: true };
    },
  );
  assert.equal(result, true);
  assert.deepEqual(seen, [{
    url: "/abnormal/query/stop",
    body: { session_id: "s1", employee_id: "E1" },
    method: "POST",
  }]);
});

test("reduceAbnormalEvent stopped keeps the partial answer and terminal fields", () => {
  const state = { ...initialAbnormalState(), answer: "partial", pills: ["p"], error: { code: "X", message: "m" } };
  assert.deepEqual(reduceAbnormalEvent(state, { type: "stopped" }), { ...state, done: true, stopped: true });
  assert.equal(initialAbnormalState().stopped, false);
});

test("shouldApplyAbnormalEvent is the shared stream guard", () => {
  assert.equal(shouldApplyAbnormalEvent, shouldApplyStreamEvent);
});

test("maps Abnormal stream state to robot presence", () => {
  assert.equal(resolveAbnormalPresence({ state: "ready" }, { streaming: true }).state, "working");
  assert.equal(resolveAbnormalPresence({ state: "ready" }, { streaming: true, answering: true }).state, "answering");
  assert.equal(resolveAbnormalPresence({ state: "ready" }, { error: true }).state, "error");
});

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "../src");
const componentPath = join(ROOT, "components/AbnormalMode.jsx");
const mainPath = join(ROOT, "main.jsx");

test("AbnormalMode offers exactly four plain-text starter cards", () => {
  const source = readFileSync(componentPath, "utf8");
  for (const card of [
    "Danh sách báo cáo bất thường mới nhất",
    "Báo cáo bất thường đang tồn đọng",
    "Hướng dẫn quy trình 7 bước xử lý bất thường",
    "Tra cứu danh mục công đoạn phát sinh",
  ]) {
    assert.ok(source.includes(`question: "${card}"`), `missing starter card: ${card}`);
  }
  const starterBlock = source.slice(source.indexOf("STARTER_PROMPTS"), source.indexOf("];", source.indexOf("STARTER_PROMPTS")));
  assert.doesNotMatch(starterBlock, /[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/u, "starter cards must not contain emoji");
});

test("AbnormalMode cleanup is unmount-only and reports stream end", () => {
  const source = readFileSync(componentPath, "utf8");
  const start = source.indexOf("useEffect(() => () => {");
  assert.notEqual(start, -1, "Abnormal cleanup effect must exist");
  const end = source.indexOf("}, []);", start);
  assert.notEqual(end, -1, "Abnormal cleanup effect must depend on [] only");
  const cleanup = source.slice(start, end + "}, []);".length);
  assert.match(cleanup, /employeeRef\.current/);
  assert.match(cleanup, /controller\.abort\(\);/);
  assert.match(cleanup, /void stopAbnormalQuery\(\{/);
  assert.match(cleanup, /onStreamingChange\?\.\(false\);/);
  assert.match(cleanup, /onAnsweringChange\?\.\(false\);/);
});

test("AbnormalMode stop marks the turn before clearing identity and aborting", () => {
  const source = readFileSync(componentPath, "utf8");
  const dispatch = source.indexOf('{ type: "stopped" }');
  const abort = source.indexOf("controller.abort();");
  assert.ok(dispatch > -1, "stop must dispatch a stopped event");
  assert.ok(abort > -1, "stop must abort the active stream");
  assert.ok(dispatch < abort, "stopped must be dispatched before the abort");
  assert.match(source, /void stopAbnormalQuery\(\{ sessionId: sessionIdRef\.current, employeeId \}\)/);
});

test("AbnormalMode reports answering only for the first non-empty token", () => {
  const source = readFileSync(componentPath, "utf8");
  assert.match(
    source,
    /event\?\.type === "token" && event\.content && !previousAnswer\) onAnsweringChange\?\.\(true\);/,
  );
});

test("AbnormalMode renders answers as markdown and projects stopped into the turn", () => {
  const source = readFileSync(componentPath, "utf8");
  assert.match(source, /ReactMarkdown \{\.\.\.ABNORMAL_MARKDOWN_OPTIONS\}/);
  assert.match(source, /getMessageMarkdownOptions\(\{ qa: true \}\)/);
  assert.match(source, /stopped: next\.stopped/);
  assert.match(source, /turn\.stopped \? \(/);
});

test("mode-tabs protects Abnormal behind the employee check", () => {
  const source = readFileSync(join(ROOT, "mode-tabs.js"), "utf8");
  assert.match(source, /"fivem1e", "abnormal"\]\)/);
  assert.match(source, /keys\.push\("msm", "fivem1e", "abnormal"\)/);
});

test("main tracks Abnormal answering through the shared resolver and resets it", () => {
  const source = readFileSync(mainPath, "utf8");
  assert.match(source, /const \[abnormalAnswering, setAbnormalAnswering\] = useState\(false\);/);
  assert.match(
    source,
    /resolveAbnormalPresence\(agentPresence, \{\s*streaming: abnormalStreaming,\s*answering: abnormalAnswering,\s*error: Boolean\(abnormalError\),?\s*\}\)/,
  );
  assert.match(source, /onAnsweringChange=\{setAbnormalAnswering\}/);
  const clear = source.slice(
    source.indexOf("function clearConversation()"),
    source.indexOf("function sourcePreviewUrl"),
  );
  assert.match(clear, /setAbnormalAnswering\(false\)/);
});

test("main blocks mode switch and clear while Abnormal streams", () => {
  const source = readFileSync(mainPath, "utf8");
  assert.match(source, /msmStreaming \|\| fivem1eStreaming \|\| abnormalStreaming/);
});

test("Abnormal workspace renders without the employee-login gate, like MSM", () => {
  const source = readFileSync(mainPath, "utf8");
  const start = source.indexOf('mode === "abnormal" ? (');
  assert.ok(start > -1, "Abnormal mode branch must exist");
  const block = source.slice(start, source.indexOf("</section>", start));
  assert.match(block, /<AbnormalMode/);
  assert.doesNotMatch(block, /EmployeeLogin/);
  assert.doesNotMatch(block, /mkacAuthorized/);
});

test("main exposes Abnormal in mode options with a label for both languages", () => {
  const source = readFileSync(mainPath, "utf8");
  assert.match(source, /abnormal: \{\s*icon: AlertCircle,\s*\}/);
  assert.match(source, /label: "Báo cáo bất thường"/);
  assert.match(source, /label: "異常レポート"/);
});
