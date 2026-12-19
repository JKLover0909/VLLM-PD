// Pace visual height, not Markdown tokens: tables and code remain intact.
export function shouldReveal({ current, status, motion, reduced }) {
  return current && motion && !reduced && (status === 'streaming' || status === 'done');
}

export function revealHeight(shown, target, elapsed, running = false) {
  const remaining = target - shown;
  // Small replies and normal incremental token streams need no artificial lag.
  if (remaining <= (running ? 1 : 128)) return target;
  const seconds = Math.min(elapsed, 48) / 1000;
  // Readable pace scaled to the answer size: a normal answer takes ~5 s, a
  // giant table ~8 s (capped), instead of snapping in as soon as SSE delivers.
  const speed = Math.max(200, Math.min(target / 5, 1800));
  return Math.min(target, shown + Math.max(1, seconds * speed));
}
