export function gazePosition(x, y) {
  const clamp = (value) => Number.isFinite(value) ? Math.max(-1, Math.min(1, value)) : 0;
  return { x: clamp(x), y: clamp(y) };
}
