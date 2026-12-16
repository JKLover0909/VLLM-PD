// Work history helpers: tab-only (sessionStorage) history namespaced per employee,
// plus the pure split between folded tool steps and visible warnings.
import { emptyStore } from "./chat-store.js";

export const WORK_KEY_PREFIX = "meibook-work-v2:";
// Pre-namespace builds stored one shared "work-beta" blob; it is always discarded.
export const WORK_LEGACY_KEY = "meibook-work-beta-v1";
export const WORK_MODEL_KEY = "meibook-work-beta-model";
const MAX_THREADS = 30;
const MAX_MESSAGES = 40;

export function workStoreKey(owner) {
  const id = String(owner || "").trim();
  return id ? `${WORK_KEY_PREFIX}${id}` : "";
}

function sanitizeThread(thread) {
  if (!thread || typeof thread !== "object" || typeof thread.id !== "string") return null;
  const messages = Array.isArray(thread.messages) ? thread.messages : [];
  return {
    id: thread.id,
    title: String(thread.title || ""),
    createdAt: Number(thread.createdAt) || 0,
    updatedAt: Number(thread.updatedAt) || 0,
    messages: messages
      .filter((message) => message && (message.role === "user" || message.role === "assistant"))
      .slice(-MAX_MESSAGES)
      .map((message) => ({
        ...message,
        content: String(message.content || ""),
        // A reload in the middle of a stream can never resume it.
        status: message.status === "streaming" ? "interrupted" : message.status,
      })),
  };
}

export function clearWorkStore(storage, owner) {
  try {
    const key = workStoreKey(owner);
    if (key) storage?.removeItem(key);
    storage?.removeItem(WORK_LEGACY_KEY);
  } catch {
    // Blocked storage: nothing persisted anyway.
  }
}

export function readWorkStore(storage, owner) {
  const fresh = emptyStore(owner);
  const key = workStoreKey(owner);
  if (!storage || !key) return fresh;
  try {
    const raw = storage.getItem(key);
    if (!raw) return fresh;
    const parsed = JSON.parse(raw);
    if (!parsed || parsed.version !== 1 || parsed.owner !== String(owner) || !Array.isArray(parsed.threads)) {
      storage.removeItem(key);
      return fresh;
    }
    const threads = parsed.threads.map(sanitizeThread).filter(Boolean).slice(0, MAX_THREADS);
    const activeId = threads.some((thread) => thread.id === parsed.activeId) ? parsed.activeId : "";
    return { ...fresh, threads, activeId };
  } catch {
    clearWorkStore(storage, owner);
    return fresh;
  }
}

export function writeWorkStore(storage, owner, store) {
  const key = workStoreKey(owner);
  if (!storage || !key) return;
  try {
    storage.setItem(key, JSON.stringify({ ...store, version: 1, owner: String(owner) }));
  } catch {
    // Quota or blocked storage: history then lives in memory only.
  }
}

// Completed (VERIFIED) steps fold away; everything else is a warning that stays visible.
export function splitToolSteps(items) {
  const done = [];
  const warnings = [];
  for (const item of Array.isArray(items) ? items : []) {
    if (item?.status === "VERIFIED") done.push(item);
    else if (item) warnings.push(item);
  }
  return { done, warnings };
}
