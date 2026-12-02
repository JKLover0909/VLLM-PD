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

export function appendStatusStep(steps = [], nextStatus = "", maxSteps = 5) {
  const safeSteps = Array.isArray(steps) ? steps : [];
  const clean = String(nextStatus || "").trim();
  if (!clean) return safeSteps;
  if (safeSteps[safeSteps.length - 1] === clean) return safeSteps;
  const limit = Math.max(1, Number(maxSteps) || 5);
  return [...safeSteps, clean].slice(-limit);
}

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

export function formatResponseTime(ms, language = "vi") {
  const value = Number(ms);
  if (!Number.isFinite(value) || value <= 0) return "";
  if (value < 60_000) {
    const tenths = Math.max(0.1, Math.round(value / 100) / 10).toFixed(1);
    return language === "ja" ? `${tenths}秒` : `${tenths}s`;
  }
  const totalSeconds = Math.round(value / 1000);
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return language === "ja" ? `${minutes}分${seconds}秒` : `${minutes}m ${seconds}s`;
}

export function typingEnergyLevel(text = "") {
  const len = String(text || "").trim().length;
  if (len === 0) return 0;
  return Math.min(1, Math.round((Math.log2(len + 1) / 7) * 100) / 100);
}
