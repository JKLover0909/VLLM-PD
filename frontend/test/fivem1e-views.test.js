import assert from "node:assert/strict";
import test from "node:test";
import { VIEW_MAX_ROWS, EXPORT_MAX_ROWS, normalizeViews, safeCsvCell, viewToCsv, csvFileName } from "../src/fivem1e-views.js";

const VIEW = { kind: "table", title: "Danh sách báo cáo", columns: ["Mã", "Nội dung"],
  rows: [["R1", "a"]], total: 2, truncated: false, note: null,
  export_rows: [["R1", "a"], ["R2", "b"]], export_note: null };

test("caps match agent backend", () => {
  assert.equal(VIEW_MAX_ROWS, 15);
  assert.equal(EXPORT_MAX_ROWS, 2000);
});

test("neutralises formula-leading cells", () => {
  for (const v of ["=1+1", "+1", "-1", "@SUM(A1)", "\t=1", "\r=1", "  =1+1", "\n=1+1", "\v@x", "\f-x"]) {
    assert.ok(safeCsvCell(v).replace(/^"/, "").startsWith("'"), JSON.stringify(v));
  }
  assert.equal(safeCsvCell("R1"), "R1");
  assert.equal(safeCsvCell(null), "");
  assert.equal(safeCsvCell(undefined), "");
});

test("quotes separators, quotes and newlines", () => {
  assert.equal(safeCsvCell('a,b'), '"a,b"');
  assert.equal(safeCsvCell('say "hi"'), '"say ""hi"""');
  assert.equal(safeCsvCell("l1\nl2"), '"l1\nl2"');
  assert.equal(safeCsvCell("=a,b"), "\"'=a,b\"");
});

test("viewToCsv uses export_rows, BOM and CRLF", () => {
  assert.equal(viewToCsv(VIEW), "﻿Mã,Nội dung\r\nR1,a\r\nR2,b");
});

test("viewToCsv falls back to shown rows when export_rows is null", () => {
  assert.equal(viewToCsv({ ...VIEW, export_rows: null }), "﻿Mã,Nội dung\r\nR1,a");
});

test("viewToCsv escapes header cells too", () => {
  assert.ok(viewToCsv({ ...VIEW, columns: ["=X"], rows: [], export_rows: [] }).startsWith("﻿'=X"));
});

test("normalizeViews filters and caps", () => {
  const many = Array.from({ length: 40 }, (_, i) => [String(i)]);
  const out = normalizeViews([
    { ...VIEW, rows: many, export_rows: Array.from({ length: 2500 }, () => ["x"]) },
    { kind: "stats" }, { kind: "table", columns: [] }, null,
    { kind: "table", columns: "not-an-array", rows: [] },
    { kind: "table", columns: ["a"], rows: "not-an-array" },
  ]);
  assert.equal(out.length, 1);
  assert.equal(out[0].rows.length, 15);
  assert.equal(out[0].export_rows.length, 2000);
  assert.deepEqual(normalizeViews(undefined), []);
  assert.deepEqual(normalizeViews("x"), []);
});

test("non-array export_rows becomes null and the view is kept", () => {
  const out = normalizeViews([{ kind: "table", columns: ["a"], rows: [], export_rows: "not-an-array" }]);
  assert.equal(out.length, 1);
  assert.equal(out[0].export_rows, null);
});

test("csvFileName is ascii slug", () => {
  assert.equal(csvFileName(VIEW), "5m1e-danh-sach-bao-cao.csv");
  assert.equal(csvFileName({ ...VIEW, title: "Đã duyệt" }), "5m1e-da-duyet.csv");
  assert.equal(csvFileName({ ...VIEW, title: "" }), "5m1e-bang.csv");
});
