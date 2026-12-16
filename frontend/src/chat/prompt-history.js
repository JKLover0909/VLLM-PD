// Shell-style recall of earlier prompts in the composer (ArrowUp / ArrowDown).
export const MAX_RECALLED_PROMPTS = 100;

// Oldest -> newest user prompts from every chat of this tab; consecutive repeats dropped.
export function collectPrompts(threads) {
  const items = [];
  for (const thread of Array.isArray(threads) ? threads : []) {
    for (const message of Array.isArray(thread?.messages) ? thread.messages : []) {
      if (message?.role !== "user" || typeof message.content !== "string") continue;
      const text = message.content.trim();
      if (text) items.push({ text, at: Number(message.createdAt) || 0 });
    }
  }
  items.sort((a, b) => a.at - b.at);
  const prompts = [];
  for (const { text } of items) {
    if (prompts[prompts.length - 1] !== text) prompts.push(text);
  }
  return prompts.slice(-MAX_RECALLED_PROMPTS);
}

export const IDLE = Object.freeze({ index: -1, saved: "" });

// Decide whether this key press should be handled as history navigation.
export function wantsRecall({ key, value, start, end, browsing, shift = false, alt = false, ctrl = false, meta = false }) {
  if (shift || alt || ctrl || meta || start !== end) return false;
  if (key === "ArrowUp") {
    if (browsing) return !value.slice(0, start).includes("\n");
    return value === "" || start === 0;
  }
  if (key === "ArrowDown") return browsing && !value.slice(end).includes("\n");
  return false;
}

// One navigation step. Returns { state, value } or null when nothing should change.
export function step(prompts, state, direction, current) {
  if (!prompts.length) return null;
  const last = prompts.length - 1;
  if (direction === "up") {
    if (state.index === -1) return { state: { index: last, saved: current }, value: prompts[last] };
    const index = Math.max(0, Math.min(state.index, last) - 1);
    return { state: { ...state, index }, value: prompts[index] };
  }
  if (state.index === -1) return null;
  if (state.index >= last) return { state: IDLE, value: state.saved };
  const index = state.index + 1;
  return { state: { ...state, index }, value: prompts[index] };
}
