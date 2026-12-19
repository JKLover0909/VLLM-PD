// "Wake-up" intro shown when the app opens: pure, testable decisions.
//
// Product decision (2026-11-18): play on every page load, reloads included,
// so users always see the mascot wake up. Nothing is remembered in storage.
// It stays short, skippable (any key/click/tap/wheel) and never blocks the
// app; reduced-motion users get the short variant. "?intro=0" turns it off
// for a single load (kiosk screens, demos, automated tests).

export const INTRO_DURATION_MS = 1150;
export const INTRO_REDUCED_MS = 300;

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