import assert from "node:assert/strict";
import test from "node:test";

import {
  MAX_ATTACHMENTS,
  acceptAttr,
  activeAttachmentIds,
  collectAttachmentIds,
  deleteChatAttachment,
  describeMeta,
  formatFileError,
  humanSize,
  markAttachmentsExpired,
  sourceHost,
  uploadChatAttachment,
  validateFile,
} from "../src/chat/chat-files.js";

const file = (name, size = 1000) => ({ name, size });

test("accepts office, pdf and text files; images only when vision is on", () => {
  for (const name of ["a.pdf", "a.DOCX", "a.xlsx", "a.pptx", "a.txt", "a.md", "a.csv"]) {
    assert.deepEqual(validateFile(file(name), { vision: false }), { ok: true, kind: "document" }, name);
  }
  assert.deepEqual(validateFile(file("p.png"), { vision: true }), { ok: true, kind: "image" });
  assert.equal(validateFile(file("p.png"), { vision: false }).code, "CHAT_VISION_DISABLED");
});

test("rejects unsupported, oversized and empty files before any upload", () => {
  assert.equal(validateFile(file("a.exe")).code, "CHAT_FILE_UNSUPPORTED");
  assert.equal(validateFile(file("a.doc")).code, "CHAT_FILE_UNSUPPORTED");
  assert.equal(validateFile(file("noext")).code, "CHAT_FILE_UNSUPPORTED");
  assert.equal(validateFile(file("a.pdf", 11 * 1024 * 1024), { maxMb: 10 }).code, "CHAT_FILE_TOO_LARGE");
  assert.equal(validateFile(file("a.pdf", 0)).code, "CHAT_FILE_EMPTY");
  assert.equal(validateFile(file("a.pdf"), { existing: MAX_ATTACHMENTS }).code, "CHAT_TOO_MANY_FILES");
});

test("accept attribute lists images only with vision", () => {
  assert.ok(acceptAttr({ vision: true }).includes(".png"));
  assert.ok(!acceptAttr({ vision: false }).includes(".png"));
  assert.ok(acceptAttr({ vision: false }).includes(".docx"));
});

test("upload posts multipart with the employee and returns metadata", async () => {
  const seen = [];
  const result = await uploadChatAttachment(
    new File(["hello"], "a.docx"),
    "123456",
    async (url, options) => {
      seen.push({ url, method: options.method, employee: options.body.get("employee_id"), file: options.body.get("file") });
      return { ok: true, status: 200, json: async () => ({ id: "abc", filename: "a.docx", kind: "document", chars: 5, chunks: 1, truncated: false }) };
    },
  );
  assert.equal(seen[0].url, "/chat/attachments");
  assert.equal(seen[0].method, "POST");
  assert.equal(seen[0].employee, "123456");
  assert.equal(result.id, "abc");
});

test("upload errors keep the server code and status", async () => {
  await assert.rejects(
    uploadChatAttachment(new File(["x"], "a.pdf"), "1", async () => ({
      ok: false,
      status: 422,
      json: async () => ({ detail: { code: "CHAT_FILE_NO_TEXT", message: "Không tìm thấy chữ" } }),
    })),
    (error) => error.status === 422 && error.code === "CHAT_FILE_NO_TEXT",
  );
});

test("delete is best effort and never throws", async () => {
  const urls = [];
  assert.equal(await deleteChatAttachment("id1", "E1", async (url, options) => {
    urls.push({ url, method: options.method });
    return { ok: true, status: 204 };
  }), true);
  assert.equal(urls[0].url, "/chat/attachments/id1?employee_id=E1");
  assert.equal(urls[0].method, "DELETE");
  assert.equal(await deleteChatAttachment("id1", "E1", async () => { throw new Error("offline"); }), false);
});

test("thread attachments are collected newest-last, unique, capped and skip expired", () => {
  const messages = [
    { role: "user", attachments: [{ id: "a", name: "a.pdf" }] },
    { role: "assistant", content: "x" },
    { role: "user", attachments: [{ id: "b", name: "b.pdf", expired: true }, { id: "c", name: "c.pdf" }] },
    { role: "user", attachments: [{ id: "a", name: "a.pdf" }] },
  ];
  assert.deepEqual(activeAttachmentIds(messages), ["c", "a"]);
  const many = Array.from({ length: 9 }, (_, i) => ({ role: "user", attachments: [{ id: `f${i}`, name: "x" }] }));
  assert.deepEqual(activeAttachmentIds(many), ["f4", "f5", "f6", "f7", "f8"]);
  assert.deepEqual(activeAttachmentIds([]), []);
});

test("collects every live attachment id of threads and pending files for cleanup", () => {
  const threads = [
    { messages: [{ role: "user", attachments: [{ id: "a" }, { id: "b", expired: true }] }] },
    { messages: [{ role: "user", attachments: [{ id: "a" }, { id: "c" }] }, { role: "assistant" }] },
  ];
  const pending = [{ status: "ready", id: "d" }, { status: "uploading" }, { status: "error", id: "e" }];
  assert.deepEqual(collectAttachmentIds(threads, pending).sort(), ["a", "c", "d"]);
  assert.deepEqual(collectAttachmentIds([], []), []);
  assert.deepEqual(collectAttachmentIds(undefined, undefined), []);
});

test("marking expired flags every attachment of the thread", () => {
  const messages = [{ role: "user", attachments: [{ id: "a", name: "a.pdf" }] }, { role: "assistant", content: "" }];
  const next = markAttachmentsExpired(messages);
  assert.equal(next[0].attachments[0].expired, true);
  assert.equal(next[1], messages[1]);
  assert.deepEqual(activeAttachmentIds(next), []);
});

test("file errors are explained in both languages", () => {
  assert.match(formatFileError({ code: "CHAT_FILE_UNSUPPORTED" }, "vi"), /định dạng/i);
  assert.match(formatFileError({ code: "CHAT_FILE_TOO_LARGE" }, "ja"), /大き|MB/);
  assert.match(formatFileError({ code: "CHAT_FILE_NO_TEXT" }, "vi"), /quét|chữ/);
  assert.match(formatFileError({ status: 429, message: "x" }, "vi"), /nhanh|bận/);
  assert.match(formatFileError(new TypeError("Failed to fetch"), "vi"), /kết nối/);
});

test("human readable sizes", () => {
  assert.equal(humanSize(500), "500 B");
  assert.equal(humanSize(2048), "2 KB");
  assert.equal(humanSize(5 * 1024 * 1024), "5.0 MB");
});

test("source hosts are shown without www and tolerate bad urls", () => {
  assert.equal(sourceHost("https://www.python.org/downloads/"), "python.org");
  assert.equal(sourceHost("not a url"), "");
});

test("meta description reports partial reading and web outcome", () => {
  const vi = describeMeta({ attachments: [{ name: "a.xlsx", used: 9, total: 298 }], web: { query: "giá vàng", results: 0 } }, "vi");
  assert.ok(vi.some((line) => line.includes("9/298") && line.includes("a.xlsx")));
  assert.ok(vi.some((line) => /không tìm được/i.test(line)));
  const ok = describeMeta({ attachments: [{ name: "a.pdf", used: 2, total: 2 }], web: { query: "giá vàng", results: 3 } }, "vi");
  assert.ok(!ok.some((line) => line.includes("2/2")), "complete reads are not noisy");
  assert.ok(ok.some((line) => line.includes("giá vàng")));
  assert.deepEqual(describeMeta({}, "vi"), []);
});

test("a skipped web search is explained, in both languages, and never reads as a failed search", () => {
  const vi = describeMeta({ web: { skipped: "attachments" } }, "vi");
  assert.equal(vi.length, 1);
  assert.match(vi[0], /bỏ qua tìm web/i);
  assert.ok(!/không tìm được/i.test(vi[0]));
  const ja = describeMeta({ web: { skipped: "attachments" } }, "ja");
  assert.match(ja[0], /ウェブ検索/);
  assert.ok(!/取得できませんでした/.test(ja[0]));
});
