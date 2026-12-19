// Pure helpers for sticky auto-scroll and layout-safe robot observation.

const SCROLL_BOTTOM_THRESHOLD_PX = 80;

/** True when a scroll container is already at (or close to) its bottom edge. */
export function isNearBottom(metrics, threshold = SCROLL_BOTTOM_THRESHOLD_PX) {
  if (!metrics) return true;
  const { scrollTop = 0, clientHeight = 0, scrollHeight = 0 } = metrics;
  if (scrollHeight <= clientHeight) return true;
  return scrollHeight - scrollTop - clientHeight <= threshold;
}

/**
 * Next scrollTop while a new answer streams: follow the growing bottom, but
 * never past the point where the user's prompt reaches the top edge. So the
 * prompt drifts up and stops at the top; the rest of the answer grows below.
 * Returns null when no further scroll is needed (content fits, already there).
 */
export function anchorFollowTop({
  scrollTop = 0,
  clientHeight = 0,
  scrollHeight = 0,
  promptTop = 0,
  viewportTop = 0,
  margin = 12,
  epsilon = 0.5,
} = {}) {
  const inView = promptTop - viewportTop;
  if (inView <= margin) return null;
  const bottom = Math.max(0, scrollHeight - clientHeight);
  const maxAllowed = scrollTop + inView - margin;
  const target = Math.min(bottom, maxAllowed);
  return target > scrollTop + epsilon ? target : null;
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
