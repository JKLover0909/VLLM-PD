import { resolveStreamingModePresence } from "./agent-presence.js";
import { shouldApplyStreamEvent, streamQuery } from "./query-stream.js";

export function buildAbnormalPayload({ sessionId, question, employeeId }) {
  const payload = { session_id: sessionId, question: String(question || "").trim() };
  if (employeeId) payload.employee_id = employeeId;
  return payload;
}

export function resolveAbnormalPresence(basePresence, { streaming = false, answering = false, error = false } = {}) {
  return resolveStreamingModePresence(basePresence, { streaming, answering, error });
}

export function canSubmitAbnormalQuestion({ question, employeeId }) {
  return Boolean(String(question || "").trim() && employeeId);
}

export { shouldApplyStreamEvent as shouldApplyAbnormalEvent };

export async function stopAbnormalQuery({ sessionId, employeeId }, fetchImpl = fetch) {
  if (!sessionId || !employeeId) return false;
  try {
    const response = await fetchImpl("/abnormal/query/stop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, employee_id: employeeId }),
    });
    return Boolean(response?.ok);
  } catch {
    return false;
  }
}

export function initialAbnormalState() {
  return { answer: "", meta: "", pills: [], error: null, done: false, stopped: false };
}

export function reduceAbnormalEvent(state, event) {
  switch (event?.type) {
    case "token": return { ...state, answer: state.answer + (event.content || "") };
    case "meta": return { ...state, meta: event.label || "" };
    case "stopped": return { ...state, done: true, stopped: true };
    case "done": {
      const result = event.result || {};
      return { ...state, answer: state.answer || result.answer || "", pills: Array.isArray(result.pills) ? result.pills : [], done: true };
    }
    case "error": return { ...state, error: { code: event.code || "", message: event.message || "" }, done: true };
    default: return state;
  }
}

export async function streamAbnormalQuery(payload, onEvent, signal, fetchImpl = fetch) {
  return streamQuery(payload, onEvent, signal, fetchImpl, "/abnormal/query/stream", { requireTerminal: true, incompleteCode: "ABNORMAL_INCOMPLETE_STREAM" });
}
