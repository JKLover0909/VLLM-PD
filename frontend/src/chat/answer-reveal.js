// Pace visual height, not Markdown tokens: tables and code remain intact.
export function shouldReveal({ current, status, motion, reduced }) {
  return current && motion && !reduced && (status === 'streaming' || status === 'done');
}

export function revealHeight(shown, target, elapsed, running = false) {
  const remaining = target - shown;
  // Small replies and normal incremental token streams need no artificial lag.
  if (remaining <= (running ? 1 : 128)) return target;
  const seconds = Math.min(elapsed, 48) / 1000;
  // About 15 lines/s, accelerating for unusually large tables and long bursts.
  const speed = Math.max(410, remaining * 1.05);
  return Math.min(target, Math.max(52, shown + seconds * speed));
}
