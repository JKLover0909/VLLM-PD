// Pure, testable helpers for real-event live workspace telemetry.
// Every output derives strictly from genuine server/client state — never
// invented steps, fake percentages or synthetic reasoning traces.

const HEARTBEAT_COPY = {
  vi: {
    checking: "Đang kết nối",
    offline: "Mất kết nối",
    online: "Trực tuyến",
    composing: "Đang lắng nghe",
    asking: "Chờ bạn chọn",
    working: "Đang xử lý",
    answering: "Đang trả lời",
    stopped: "Đã dừng",
    error: "Cần kiểm tra",
  },
  ja: {
    checking: "接続確認中",
    offline: "未接続",
    online: "オンライン",
    composing: "入力待機中",
    asking: "入力待ち",
    working: "処理中",
    answering: "回答生成中",
    stopped: "停止済み",
    error: "要確認",
  },
};

export function deriveLiveHeartbeat({
  health = "checking",
  state = "ready",
  detail = "",
  language = "vi",
} = {}) {
  const copy = HEARTBEAT_COPY[language] || HEARTBEAT_COPY.vi;
  const cleanDetail = String(detail || "").trim();

  if (health === "offline") {
    return { tone: "offline", label: copy.offline, detail: "", active: false };
  }
  if (health === "checking" && state === "ready") {
    return { tone: "checking", label: copy.checking, detail: "", active: true };
  }
  if (state === "error") {
    return { tone: "error", label: copy.error, detail: cleanDetail, active: false };
  }
  if (state === "answering") {
    return { tone: "answering", label: copy.answering, detail: cleanDetail, active: true };
  }
  if (state === "working") {
    return { tone: "working", label: copy.working, detail: cleanDetail, active: true };
  }
  if (state === "composing") {
    return { tone: "composing", label: copy.composing, detail: "", active: true };
  }
  if (state === "asking") {
    return { tone: "asking", label: copy.asking, detail: cleanDetail, active: false };
  }
  if (state === "stopped") {
    return { tone: "stopped", label: copy.stopped, detail: "", active: false };
  }
  return { tone: "online", label: copy.online, detail: "", active: false };
}
