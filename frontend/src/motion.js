// Small, testable helpers for UI motion. Every effect must degrade to an
// immediate state change when motion is off, reduced or unsupported.

export function canAnimate({ motion = true, reduced = false } = {}) {
  return Boolean(motion) && !reduced;
}

export function prefersReducedMotion() {
  try {
    return globalThis.matchMedia?.("(prefers-reduced-motion: reduce)").matches === true;
  } catch {
    return false;
  }
}
