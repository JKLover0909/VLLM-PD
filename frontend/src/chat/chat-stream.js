import { streamQuery } from "../query-stream.js";

export const CHAT_ENDPOINT = "/chat/stream";
export const WORK_ENDPOINT = "/work/stream";
const HISTORY_TURNS = 8;
const MAX_TURN_CHARS = 4000;

// Only finished turns of the current Chat thread are sent. Work history is
// never part of a Chat request.
export function buildChatHistory(messages, maxTurns = HISTORY_TURNS) {
  return (messages || [])
    .filter((message) => {
      if (message?.role !== "user" && message?.role !== "assistant") return false;
      if (!String(message.content || "").trim()) return false;
      if (message.role === "assistant" && message.status && message.status !== "done") return false;
      return true;
    })
    .slice(-maxTurns)
    .map((message) => ({
      role: message.role,
      content: message.role === "assistant" && message.truncated
        ? String(message.content).trim().slice(-800)
        : String(message.content).trim().slice(0, MAX_TURN_CHARS),
    }));
}

export function buildChatPayload({ question, history = [], employeeId, language, attachmentIds = [], webSearch = false, modelId = "" }) {
  const payload = {
    question: String(question || "").trim(),
    history,
    employee_id: employeeId,
    ui_language: language === "ja" ? "ja" : "vi",
  };
  if (attachmentIds.length) payload.attachment_ids = attachmentIds;
  if (webSearch) payload.web_search = true;
  if (modelId) payload.model_id = modelId;
  return payload;
}

export function streamChat(payload, onEvent, signal, fetchImpl = fetch) {
  return streamQuery(payload, onEvent, signal, fetchImpl, CHAT_ENDPOINT, {
    requireTerminal: true,
    incompleteCode: "CHAT_INCOMPLETE_STREAM",
  });
}

export function buildWorkPayload({
  question, history = [], employeeId, language, attachmentIds = [],
  webSearch = false, modelId = "", researchScopes, researchTopic,
}) {
  const payload = {
    question: String(question || "").trim(),
    history,
    employee_id: employeeId,
    ui_language: language === "ja" ? "ja" : "vi",
    attachment_ids: attachmentIds.slice(-5),
    web_search: Boolean(webSearch),
  };
  // Only a non-empty id from the server's Work catalog is sent; the server
  // validates it against its own allowlist and applies its default otherwise.
  if (modelId) payload.model_id = modelId;
  if (researchScopes) payload.research_scopes = researchScopes;
  if (researchTopic) payload.research_topic = researchTopic;
  return payload;
}

export function streamWork(payload, onEvent, signal, fetchImpl = fetch) {
  return streamQuery(payload, onEvent, signal, fetchImpl, WORK_ENDPOINT, {
    requireTerminal: true,
    incompleteCode: "CHAT_INCOMPLETE_STREAM",
  });
}

const COPY = {
  vi: {
    disabled: "Chat chưa bật trên máy chủ này. Vui lòng dùng chế độ Work.",
    auth: "Phiên đăng nhập không còn hợp lệ. Vui lòng đăng nhập lại.",
    busy: "Bạn đang gửi câu hỏi quá nhanh. Vui lòng thử lại sau ít giây.",
    interrupted: "Câu trả lời bị gián đoạn. Bấm “Tạo lại” để thử lại.",
    network: "Không kết nối được máy chủ Meibook. Vui lòng thử lại.",
    expired: "Tệp đính kèm đã hết hạn hoặc không còn trên máy chủ. Vui lòng đính kèm lại.",
    webDisabled: "Tìm web chưa được bật trên máy chủ này.",
    filesDisabled: "Đính kèm tệp chưa được bật trên máy chủ này.",
    vision: "Model hiện tại chưa đọc được hình ảnh. Hãy gỡ ảnh và thử lại.",
  },
  ja: {
    disabled: "このサーバーではチャットが無効です。Work モードをご利用ください。",
    auth: "セッションが無効です。もう一度ログインしてください。",
    busy: "送信が速すぎます。少し待ってから再度お試しください。",
    interrupted: "回答が中断されました。「再生成」で再試行してください。",
    network: "Meibook サーバーに接続できません。再度お試しください。",
    expired: "添付ファイルの有効期限が切れました。もう一度添付してください。",
    webDisabled: "このサーバーではウェブ検索が無効です。",
    filesDisabled: "このサーバーでは添付が無効です。",
    vision: "現在のモデルは画像を読み取れません。画像を外して再度お試しください。",
  },
};

export function formatChatError(error, language = "vi") {
  const copy = COPY[language] || COPY.vi;
  const status = Number(error?.status || 0);
  const code = String(error?.code || "");
  const message = String(error?.message || "").trim();
  if (code === "CHAT_DISABLED") return copy.disabled;
  if (code === "CHAT_ATTACHMENT_EXPIRED") return copy.expired;
  if (code === "CHAT_WEB_DISABLED") return copy.webDisabled;
  if (code === "CHAT_FILES_DISABLED") return copy.filesDisabled;
  if (code === "CHAT_VISION_UNSUPPORTED" || code === "CHAT_VISION_DISABLED") return copy.vision;
  if (status === 401 || code === "AUTH_REQUIRED" || code === "INVALID_EMPLOYEE_ID") return copy.auth;
  if (status === 429) return message && !message.startsWith("HTTP ") ? message : copy.busy;
  if (message === "CHAT_INCOMPLETE_STREAM") return copy.interrupted;
  if (code === "CHAT_MODEL_UNAVAILABLE" && message) return message;
  if (error instanceof TypeError || !message || message.startsWith("HTTP ")) return copy.network;
  return message;
}
