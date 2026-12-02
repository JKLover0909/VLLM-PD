// "Wake-up" intro shown when the app opens: pure, testable decisions.
//
// Product decision (2026-11-18): play on every page load, reloads included,
// so users always see the mascot wake up. Nothing is remembered in storage.
// It stays short, skippable (any key/click/tap/wheel) and never blocks the
// app; reduced-motion users get the short variant. "?intro=0" turns it off
// for a single load (kiosk screens, demos, automated tests).

export const INTRO_DURATION_MS = 2600;
export const INTRO_REDUCED_MS = 600;

export function shouldPlayIntro({ search = "" } = {}) {
  try {
    return new URLSearchParams(search).get("intro") !== "0";
  } catch {
    return true;
  }
}

// Full 3D scene only when the device can afford it. Missing signals are
// "unknown", not "weak" (deviceMemory/saveData are Chromium-only).
export function introVariant({ reduced = false, cores, saveData = false } = {}) {
  if (reduced) return "reduced";
  if (saveData) return "lite";
  if (Number.isFinite(cores) && cores > 0 && cores <= 2) return "lite";
  return "full";
}

export function introDuration(variant) {
  return variant === "reduced" ? INTRO_REDUCED_MS : INTRO_DURATION_MS;
}

// "?intro=1" kept for old demo links; the intro already plays on every load.
export function introForced(search = "") {
  try {
    return new URLSearchParams(search).get("intro") === "1";
  } catch {
    return false;
  }
}

// Exit handoff: translate/scale that moves the intro robot's box onto the live
// robot's box, so the same mascot visibly "walks into" the workspace.
export function handoffTransform(from, to) {
  const valid = (box) => box && box.width > 0 && box.height > 0;
  if (!valid(from) || !valid(to)) return null;
  const center = (box) => [box.left + box.width / 2, box.top + box.height / 2];
  const [fx, fy] = center(from);
  const [tx, ty] = center(to);
  const scale = Math.min(2, Math.max(0.2, to.width / from.width));
  return { x: Math.round(tx - fx), y: Math.round(ty - fy), scale: Math.round(scale * 100) / 100 };
}

// Waiting bubble copy. The label is the real backend SSE status when one has
// arrived; otherwise a neutral "working" line. No rotating fake steps such as
// "checking sources" that may not be happening. After 10 s (NN/g attention
// limit) a hint says it can take longer and points to the Stop button.
const WAITING_COPY = {
  vi: { working: "Đang xử lý yêu cầu...", long: "Có thể mất thêm thời gian. Bấm Dừng nếu không muốn chờ." },
  ja: { working: "リクエストを処理しています...", long: "時間がかかる場合があります。待たない場合は停止を押してください。" },
};
export const LONG_WAIT_MS = 10_000;

export function waitingCopy({ status = "", elapsedMs = 0, language = "vi" } = {}) {
  const copy = WAITING_COPY[language] || WAITING_COPY.vi;
  return {
    label: String(status || "").trim() || copy.working,
    hint: (Number(elapsedMs) || 0) >= LONG_WAIT_MS ? copy.long : "",
  };
}

// Elapsed wait shown while the model works: honest wall-clock time only.
export function formatElapsed(ms, language = "vi") {
  const seconds = Math.max(0, Math.floor((Number(ms) || 0) / 1000));
  const minutes = Math.floor(seconds / 60);
  const rest = seconds % 60;
  if (language === "ja") return minutes ? `${minutes}分${rest}秒` : `${seconds}秒`;
  return minutes ? `${minutes} phút ${rest} giây` : `${seconds} giây`;
}

const MAX_INTRO_TILT_DEG = 8;

// Interactive 3D parallax for the opening 8-second stage: bounded tilt +
// normalized pointer coordinates, active only in the full 3D variant.
export function introStageTilt(viewport, clientX, clientY, variant = "full") {
  if (variant !== "full") return null;
  if (!viewport || !(viewport.width > 0) || !(viewport.height > 0)) return null;
  const clamp = (v) => Math.max(-1, Math.min(1, v));
  const round = (v) => Math.round(v * 100) / 100 || 0;
  const px = clamp(((Number(clientX) || 0) / viewport.width) * 2 - 1);
  const py = clamp(((Number(clientY) || 0) / viewport.height) * 2 - 1);
  return {
    rx: round(-py * MAX_INTRO_TILT_DEG),
    ry: round(px * MAX_INTRO_TILT_DEG),
    px: round(px),
    py: round(py),
  };
}