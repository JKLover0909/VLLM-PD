import assert from "node:assert/strict";
import test from "node:test";

import {
  CHAT_STORE_KEY,
  MAX_MESSAGES_PER_THREAD,
  MAX_THREADS,
  appendMessages,
  clearChatStore,
  createThread,
  deleteThread,
  emptyStore,
  groupThreads,
  loadChatStore,
  renameThread,
  saveChatStore,
  searchThreads,
  titleFromQuestion,
  upsertThread,
} from "../src/chat/chat-store.js";

function memoryStorage() {
  const data = new Map();
  return {
    data,
    getItem: (key) => (data.has(key) ? data.get(key) : null),
    setItem: (key, value) => data.set(key, String(value)),
    removeItem: (key) => data.delete(key),
  };
}

const DAY = 24 * 60 * 60 * 1000;
const NOW = new Date("2026-12-10T10:00:00+07:00").getTime();

test("titles come from the first question, trimmed to 40 characters", () => {
  assert.equal(titleFromQuestion("  Viết   email  "), "Viết email");
  const long = "a".repeat(60);
  assert.equal(titleFromQuestion(long), `${"a".repeat(40)}…`);
  assert.equal(titleFromQuestion(""), "");
});

test("upsert keeps newest first and caps the number of threads", () => {
  let store = emptyStore("E1");
  for (let i = 0; i < MAX_THREADS + 5; i += 1) {
    store = upsertThread(store, { ...createThread(NOW + i), id: `t${i}` });
  }
  assert.equal(store.threads.length, MAX_THREADS);
  assert.equal(store.threads[0].id, `t${MAX_THREADS + 4}`);
  assert.ok(!store.threads.some((thread) => thread.id === "t0"));
});

test("messages are capped per thread, keeping the latest", () => {
  let thread = createThread(NOW);
  for (let i = 0; i < MAX_MESSAGES_PER_THREAD + 6; i += 1) {
    thread = appendMessages(thread, [{ id: `m${i}`, role: "user", content: String(i) }], NOW + i);
  }
  assert.equal(thread.messages.length, MAX_MESSAGES_PER_THREAD);
  assert.equal(thread.messages.at(-1).id, `m${MAX_MESSAGES_PER_THREAD + 5}`);
  assert.equal(thread.updatedAt, NOW + MAX_MESSAGES_PER_THREAD + 5);
});

test("rename and delete threads", () => {
  let store = upsertThread(emptyStore("E1"), { ...createThread(NOW), id: "a", title: "Cũ" });
  store = renameThread(store, "a", "  Mới  ");
  assert.equal(store.threads[0].title, "Mới");
  store = { ...store, activeId: "a" };
  store = deleteThread(store, "a");
  assert.equal(store.threads.length, 0);
  assert.equal(store.activeId, "");
});

test("groups threads into today, 7 days, 30 days and older", () => {
  const threads = [
    { id: "today", updatedAt: NOW - 60 * 1000 },
    { id: "week", updatedAt: NOW - 3 * DAY },
    { id: "month", updatedAt: NOW - 20 * DAY },
    { id: "older", updatedAt: NOW - 90 * DAY },
  ];
  const groups = groupThreads(threads, NOW);
  assert.deepEqual(groups.map((group) => group.key), ["today", "week", "month", "older"]);
  assert.deepEqual(groups.map((group) => group.threads[0].id), ["today", "week", "month", "older"]);
  assert.deepEqual(groupThreads([], NOW), []);
});

test("search matches titles and message content, case-insensitively", () => {
  const threads = [
    { id: "a", title: "Email cảm ơn", messages: [] },
    { id: "b", title: "Khác", messages: [{ role: "user", content: "Công thức VLOOKUP" }] },
  ];
  assert.deepEqual(searchThreads(threads, "email").map((t) => t.id), ["a"]);
  assert.deepEqual(searchThreads(threads, "vlookup").map((t) => t.id), ["b"]);
  assert.equal(searchThreads(threads, "  ").length, 2);
});

test("persists in tab storage and survives reload for the same owner", () => {
  const storage = memoryStorage();
  const thread = appendMessages(createThread(NOW), [
    { id: "u", role: "user", content: "Xin chào" },
    { id: "a", role: "assistant", content: "Chào bạn", status: "done" },
  ], NOW);
  const store = { ...upsertThread(emptyStore("E1"), thread), activeId: thread.id };
  assert.equal(saveChatStore(storage, store), true);
  const loaded = loadChatStore(storage, "E1");
  assert.equal(loaded.threads.length, 1);
  assert.equal(loaded.activeId, thread.id);
  assert.equal(loaded.threads[0].messages[1].content, "Chào bạn");
});

test("a different owner never sees the previous history", () => {
  const storage = memoryStorage();
  saveChatStore(storage, upsertThread(emptyStore("E1"), createThread(NOW)));
  const loaded = loadChatStore(storage, "000000");
  assert.equal(loaded.owner, "000000");
  assert.equal(loaded.threads.length, 0);
  assert.equal(storage.getItem(CHAT_STORE_KEY), null);
});

test("an answer that was streaming at reload is marked interrupted", () => {
  const storage = memoryStorage();
  const thread = appendMessages(createThread(NOW), [
    { id: "u", role: "user", content: "q" },
    { id: "a", role: "assistant", content: "nửa câu", status: "streaming" },
  ], NOW);
  saveChatStore(storage, upsertThread(emptyStore("E1"), thread));
  const loaded = loadChatStore(storage, "E1");
  assert.equal(loaded.threads[0].messages[1].status, "interrupted");
});

test("corrupt storage and quota errors are handled without throwing", () => {
  const storage = memoryStorage();
  storage.setItem(CHAT_STORE_KEY, "{not json");
  assert.equal(loadChatStore(storage, "E1").threads.length, 0);

  let attempts = 0;
  const fullStorage = {
    getItem: () => null,
    removeItem: () => {},
    setItem: () => {
      attempts += 1;
      const error = new Error("full");
      error.name = "QuotaExceededError";
      throw error;
    },
  };
  let store = emptyStore("E1");
  for (let i = 0; i < 4; i += 1) store = upsertThread(store, { ...createThread(NOW + i), id: `t${i}` });
  assert.equal(saveChatStore(fullStorage, store), false);
  assert.ok(attempts > 1, "should retry with fewer threads before giving up");
  assert.equal(saveChatStore(null, store), false);
});

test("clear removes the tab history", () => {
  const storage = memoryStorage();
  saveChatStore(storage, emptyStore("E1"));
  clearChatStore(storage);
  assert.equal(storage.getItem(CHAT_STORE_KEY), null);
  clearChatStore(null);
});
