// Tab-only Chat history (sessionStorage). Survives F5, never leaves the
// browser, and is wiped when the signed-in employee/guest changes or logs out.
export const CHAT_STORE_KEY = "meibook-chat-v1";
export const MAX_THREADS = 30;
export const MAX_MESSAGES_PER_THREAD = 40;
const TITLE_CHARS = 40;
const DAY_MS = 24 * 60 * 60 * 1000;

export function newId(prefix = "c") {
  try {
    if (globalThis.crypto?.randomUUID) return `${prefix}-${globalThis.crypto.randomUUID()}`;
  } catch {
    // Fall through to the non-crypto id.
  }
  return `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export function emptyStore(owner = "") {
  return { version: 1, owner: String(owner || ""), threads: [], activeId: "" };
}

export function createThread(now = Date.now()) {
  return { id: newId("t"), title: "", createdAt: now, updatedAt: now, messages: [] };
}

export function titleFromQuestion(question) {
  const clean = String(question || "").replace(/\s+/g, " ").trim();
  if (clean.length <= TITLE_CHARS) return clean;
  return `${clean.slice(0, TITLE_CHARS)}…`;
}

export function upsertThread(store, thread) {
  const others = store.threads.filter((item) => item.id !== thread.id);
  const threads = [thread, ...others]
    .sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0))
    .slice(0, MAX_THREADS);
  const activeId = threads.some((item) => item.id === store.activeId) ? store.activeId : "";
  return { ...store, threads, activeId };
}

export function appendMessages(thread, messages, now = Date.now()) {
  return {
    ...thread,
    messages: [...thread.messages, ...messages].slice(-MAX_MESSAGES_PER_THREAD),
    updatedAt: now,
  };
}

export function updateMessage(thread, messageId, patch) {
  return {
    ...thread,
    messages: thread.messages.map((message) =>
      message.id === messageId ? { ...message, ...(typeof patch === "function" ? patch(message) : patch) } : message,
    ),
  };
}

export function renameThread(store, id, title) {
  const clean = titleFromQuestion(title);
  if (!clean) return store;
  return {
    ...store,
    threads: store.threads.map((thread) => (thread.id === id ? { ...thread, title: clean } : thread)),
  };
}

export function deleteThread(store, id) {
  return {
    ...store,
    threads: store.threads.filter((thread) => thread.id !== id),
    activeId: store.activeId === id ? "" : store.activeId,
  };
}

function startOfDay(time) {
  const date = new Date(time);
  date.setHours(0, 0, 0, 0);
  return date.getTime();
}

export function groupThreads(threads, now = Date.now()) {
  const today = startOfDay(now);
  const buckets = { today: [], week: [], month: [], older: [] };
  for (const thread of threads) {
    const time = thread.updatedAt || 0;
    if (time >= today) buckets.today.push(thread);
    else if (time >= today - 7 * DAY_MS) buckets.week.push(thread);
    else if (time >= today - 30 * DAY_MS) buckets.month.push(thread);
    else buckets.older.push(thread);
  }
  return ["today", "week", "month", "older"]
    .filter((key) => buckets[key].length)
    .map((key) => ({ key, threads: buckets[key] }));
}

export function searchThreads(threads, query) {
  const needle = String(query || "").trim().toLowerCase();
  if (!needle) return threads;
  return threads.filter((thread) => {
    if (String(thread.title || "").toLowerCase().includes(needle)) return true;
    return (thread.messages || []).some((message) =>
      String(message.content || "").toLowerCase().includes(needle),
    );
  });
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
      .slice(-MAX_MESSAGES_PER_THREAD)
      .map((message) => ({
        ...message,
        content: String(message.content || ""),
        // A reload in the middle of a stream can never resume it.
        status: message.status === "streaming" ? "interrupted" : message.status,
      })),
  };
}

export function loadChatStore(storage, owner) {
  const fresh = emptyStore(owner);
  if (!storage || !owner) return fresh;
  let parsed;
  try {
    const raw = storage.getItem(CHAT_STORE_KEY);
    if (!raw) return fresh;
    parsed = JSON.parse(raw);
  } catch {
    clearChatStore(storage);
    return fresh;
  }
  if (!parsed || parsed.version !== 1 || parsed.owner !== String(owner)) {
    clearChatStore(storage);
    return fresh;
  }
  const threads = (Array.isArray(parsed.threads) ? parsed.threads : [])
    .map(sanitizeThread)
    .filter(Boolean)
    .slice(0, MAX_THREADS);
  const activeId = threads.some((thread) => thread.id === parsed.activeId) ? parsed.activeId : "";
  return { ...fresh, threads, activeId };
}

function isQuotaError(error) {
  return error?.name === "QuotaExceededError" || error?.code === 22 || error?.code === 1014;
}

export function saveChatStore(storage, store) {
  if (!storage) return false;
  let candidate = store;
  for (;;) {
    try {
      storage.setItem(CHAT_STORE_KEY, JSON.stringify(candidate));
      return true;
    } catch (error) {
      if (!isQuotaError(error) || candidate.threads.length <= 1) return false;
      // Keep the newest half and retry instead of losing everything.
      candidate = { ...candidate, threads: candidate.threads.slice(0, Math.ceil(candidate.threads.length / 2)) };
    }
  }
}

export function clearChatStore(storage) {
  try {
    storage?.removeItem(CHAT_STORE_KEY);
  } catch {
    // Ignore blocked storage.
  }
}
