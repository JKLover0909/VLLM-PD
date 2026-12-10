// Pure helpers for sticky auto-scroll and layout-safe robot observation.

export const SCROLL_BOTTOM_THRESHOLD_PX = 80;

/** True when a scroll container is already at (or close to) its bottom edge. */
export function isNearBottom(metrics, threshold = SCROLL_BOTTOM_THRESHOLD_PX) {
  if (!metrics) return true;
  const { scrollTop = 0, clientHeight = 0, scrollHeight = 0 } = metrics;
  if (scrollHeight <= clientHeight) return true;
  return scrollHeight - scrollTop - clientHeight <= threshold;
}

/**
 * Pause the subtree MutationObserver in RoamingRobot while tokens are actively
 * streaming into an existing conversation. The robot is already parked beside
 * the latest message avatar (or in the corner), and ResizeObserver + scroll
 * still track real geometry changes without firing getBoundingClientRect on
 * every text token mutation.
 */
export function shouldObserveRobotMutations({ state = "ready", hasConversation = false } = {}) {
  return !(hasConversation && state === "answering");
}
