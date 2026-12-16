import assert from "node:assert/strict";
import test from "node:test";

import {
  EXPORT_ENDPOINT,
  exportAnswer,
  formatExportError,
  hasMarkdownTable,
  parseFilename,
} from "../src/chat/chat-export.js";

const TABLE = "| a | b |\n|---|---|\n| 1 | 2 |";

test("detects a real markdown table, not a stray pipe", () => {
  assert.equal(hasMarkdownTable(`Kết quả:\n\n${TABLE}\n`), true);
  assert.equal(hasMarkdownTable("| chỉ một dòng |"), false);
  assert.equal(hasMarkdownTable("không có bảng\n- a\n- b"), false);
  assert.equal(hasMarkdownTable("a | b\n--- | ---\n1 | 2"), true);
  assert.equal(hasMarkdownTable(""), false);
  assert.equal(hasMarkdownTable(undefined), false);
});

test("filename comes from the RFC 5987 part, then the quoted one, then a fallback", () => {
  assert.equal(
    parseFilename("attachment; filename=\"Bao-cao.docx\"; filename*=UTF-8''B%C3%A1o-c%C3%A1o.docx", "docx"),
    "Báo-cáo.docx",
  );
  assert.equal(parseFilename('attachment; filename="plain.xlsx"', "xlsx"), "plain.xlsx");
  assert.equal(parseFilename("", "docx"), "meibook-chat.docx");
  assert.equal(parseFilename("attachment; filename*=UTF-8''%E0%A4%A", "xlsx"), "meibook-chat.xlsx");
  assert.ok(!parseFilename("attachment; filename=\"../../x.docx\"", "docx").includes("/"));
});

test("export posts the answer and returns a blob with the server filename", async () => {
  const seen = [];
  const result = await exportAnswer(
    { format: "xlsx", content: TABLE, title: "Báo cáo", employeeId: "123456" },
    async (url, options) => {
      seen.push({ url, method: options.method, body: JSON.parse(options.body), type: options.headers["Content-Type"] });
      return {
        ok: true,
        status: 200,
        headers: { get: (name) => (name.toLowerCase() === "content-disposition" ? "attachment; filename=\"a.xlsx\"" : null) },
        blob: async () => new Blob(["x"]),
      };
    },
  );
  assert.equal(EXPORT_ENDPOINT, "/chat/export");
  assert.deepEqual(seen[0], {
    url: "/chat/export",
    method: "POST",
    type: "application/json",
    body: { employee_id: "123456", format: "xlsx", content: TABLE, title: "Báo cáo" },
  });
  assert.equal(result.filename, "a.xlsx");
  assert.ok(result.blob instanceof Blob);
});

test("export errors keep the server code and status", async () => {
  await assert.rejects(
    exportAnswer({ format: "docx", content: "x", employeeId: "1" }, async () => ({
      ok: false,
      status: 429,
      headers: { get: () => null },
      json: async () => ({ detail: "Bạn đang gửi quá nhanh" }),
    })),
    (error) => error.status === 429,
  );
});

test("export errors are explained in both languages", () => {
  assert.match(formatExportError({ code: "CHAT_EXPORT_DISABLED" }, "vi"), /chưa được bật/i);
  assert.match(formatExportError({ status: 429 }, "vi"), /nhanh|bận/i);
  assert.match(formatExportError({ code: "CHAT_EXPORT_EMPTY" }, "ja"), /内容/);
  assert.match(formatExportError(new TypeError("Failed to fetch"), "vi"), /kết nối/i);
});
