import { resolveStreamingModePresence } from "./agent-presence.js";
import { shouldApplyStreamEvent, streamQuery } from "./query-stream.js";

export const MMS_ENDPOINTS = Object.freeze({
  stream: "/mms/query/stream",
  stop: "/mms/query/stop",
});

export function buildMmsPayload({ sessionId, question, employeeId }) {
  const payload = { session_id: sessionId, question: String(question || "").trim() };
  if (employeeId) payload.employee_id = employeeId;
  return payload;
}

export function resolveMmsPresence(basePresence, { streaming = false, answering = false, error = false } = {}) {
  return resolveStreamingModePresence(basePresence, { streaming, answering, error });
}

export function canSubmitMmsQuestion({ question, employeeId }) {
  return Boolean(String(question || "").trim() && employeeId);
}

export { shouldApplyStreamEvent as shouldApplyMmsEvent };

export async function stopMmsQuery({ sessionId, employeeId }, fetchImpl = fetch) {
  if (!sessionId || !employeeId) return false;
  try {
    const response = await fetchImpl(MMS_ENDPOINTS.stop, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, employee_id: employeeId }),
    });
    return Boolean(response?.ok);
  } catch {
    return false;
  }
}

export function initialMmsState() {
  return { answer: "", meta: "", pills: [], error: null, done: false, stopped: false };
}

export function reduceMmsEvent(state, event) {
  switch (event?.type) {
    case "token":
      return { ...state, answer: state.answer + (event.content || "") };
    case "meta":
      return { ...state, meta: event.label || "" };
    case "stopped":
      return { ...state, done: true, stopped: true };
    case "done": {
      const result = event.result || {};
      return {
        ...state,
        answer: state.answer || result.answer || "",
        pills: Array.isArray(result.pills) ? result.pills : [],
        done: true,
      };
    }
    case "error":
      return { ...state, error: { code: event.code || "", message: event.message || "" }, done: true };
    default:
      return state;
  }
}

/**
 * Translate backend HTTP / transport errors into clear UI messages.
 * Before the MMS backend is deployed, /mms/query/stream returns 404 or 503;
 * surface that explicitly instead of showing a raw "Not Found" error.
 */
export function formatMmsErrorMessage(err, language = "vi") {
  const status = Number(err?.status || 0);
  const code = String(err?.code || "");
  if (status === 404 || status === 501 || status === 503 || code === "MMS_NOT_CONFIGURED") {
    return language === "ja"
      ? "MMSバックエンドは未設定または準備中です。API（/mms/query/stream）が接続されると回答できるようになります。"
      : "Backend MMS chưa được cấu hình hoặc chưa sẵn sàng. Khi API (/mms/query/stream) được kết nối, bạn có thể hỏi đáp tại đây.";
  }
  const msg = String(err?.message || "").trim();
  if (msg) return msg;
  return language === "ja"
    ? "サーバーに接続できませんでした。もう一度お試しください。"
    : "Không kết nối được máy chủ MMS. Vui lòng thử lại sau.";
}

export async function streamMmsQuery(payload, onEvent, signal, fetchImpl = fetch) {
  return streamQuery(payload, onEvent, signal, fetchImpl, MMS_ENDPOINTS.stream, {
    requireTerminal: true,
    incompleteCode: "MMS_INCOMPLETE_STREAM",
  });
}
