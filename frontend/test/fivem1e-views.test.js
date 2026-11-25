import assert from "node:assert/strict";
import test from "node:test";
import { VIEW_MAX_ROWS, EXPORT_MAX_ROWS, normalizeViews, safeCsvCell, viewToCsv, csvFileName, isCondensedAnswer } from "../src/fivem1e-views.js";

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

test("neutralises formulas hidden behind unicode whitespace", () => {
  for (const v of [" =1+1", "﻿=1+1", "　@SUM(A1)"]) {
    assert.ok(safeCsvCell(v).replace(/^"/, "").startsWith("'"), JSON.stringify(v));
  }
});

test("normalizes hostile string fields to safe values", () => {
  const out = normalizeViews([{
    kind: "table", title: { evil: true }, note: ["n"], export_note: { x: 1 },
    columns: ["a"], rows: [["1"]], total: 1, truncated: false,
    export_rows: [["1"]],
  }]);
  assert.deepEqual(out, [{
    kind: "table", title: "", note: null, export_note: null,
    columns: ["a"], rows: [["1"]], total: 1, truncated: false,
    export_rows: [["1"]],
  }]);
});

test("normalizes benign string fields unchanged", () => {
  const view = { kind: "table", title: "T", note: "n", export_note: "e",
    columns: ["a"], rows: [], total: 0, truncated: false, export_rows: null };
  assert.deepEqual(normalizeViews([view])[0], view);
});

test("isCondensedAnswer matches the full agent condense head", () => {
  assert.equal(isCondensedAnswer("Tìm thấy 42 báo cáo, hiển thị 15 dòng đầu trong bảng bên dưới."), true);
  assert.equal(isCondensedAnswer("Tìm thấy 3 báo cáo trong bảng bên dưới."), true);
  assert.equal(isCondensedAnswer("Đã xong. Tìm thấy 42 báo cáo, hiển thị 15 dòng đầu trong bảng bên dưới."), true);
});

test("isCondensedAnswer rejects lookalike sentences", () => {
  assert.equal(isCondensedAnswer("Chi tiết được liệt kê trong bảng bên dưới."), false);
  assert.equal(isCondensedAnswer("Tìm thấy nhiều báo cáo trong bảng bên dưới."), false);
  assert.equal(isCondensedAnswer("Xin chào"), false);
  assert.equal(isCondensedAnswer(null), false);
  assert.equal(isCondensedAnswer(undefined), false);
});

const STATS = { kind: "stats", title: "Tổng quan 5M1E", total: 12, truncated: false, note: null,
  kpis: [{key:"total",label:"Tổng báo cáo",value:12},{key:"waiting",label:"Đang chờ",value:3},
         {key:"rank_a",label:"Hạng A",value:4},{key:"drbfm_yes",label:"DRBFM Có",value:2}],
  charts: [{id:"waiting-by-department",title:"Đang chờ theo bộ phận",label_key:"value",value_key:"count",
            rows: [{value:"Ép",count:3}]}],
  limitations: ["Dữ liệu chỉ có trạng thái bước (đang chờ), không có thời điểm bắt đầu chờ; không xác định được báo cáo nào bị kẹt hay đã chờ bao lâu."] };

test("stats views normalize and cap", () => {
  const manyRows = Array.from({ length: 30 }, (_, i) => ({ value: `B${i}`, count: i }));
  const out = normalizeViews([{ ...STATS, charts: [{ ...STATS.charts[0], rows: manyRows }],
    kpis: Array.from({ length: 12 }, (_, i) => ({ key: `k${i}`, label: "x", value: i })),
    limitations: Array(8).fill("x") }]);
  assert.equal(out.length, 1);
  assert.equal(out[0].kind, "stats");
  assert.equal(out[0].charts[0].rows.length, 10);
  assert.equal(out[0].kpis.length, 4);
  assert.equal(out[0].limitations.length, 1);
  assert.equal(out[0].title, "Tổng quan 5M1E");
});

test("hostile stats fields are coerced and capped", () => {
  const out = normalizeViews([{ kind: "stats", title: { evil: true }, total: "12",
    kpis: [{ key: "x", label: {}, value: "3" }],
    charts: [{ id: "c", title: 1, rows: [{ value: { evil: 1 }, count: "3" }] }],
    limitations: [] }]);
  assert.deepEqual(out, []);
  const partial = normalizeViews([{ ...STATS, charts: [{ ...STATS.charts[0],
    rows: [{ value: null, count: 3 }, { value: "x", count: -1 }] }] }]);
  assert.equal(partial.length, 1);
  assert.equal(partial[0].charts[0].rows[0].value, "");
  assert.equal(partial[0].charts[0].rows[1].count, 0);
  assert.equal(normalizeViews([{ ...STATS, kpis: [{ key: {}, label: {}, value: "3" }] }])[0].kpis[0].label, "");
  assert.equal(normalizeViews([{ ...STATS, charts: [{ ...STATS.charts[0], title: {} }] }]).length, 0);
});

test("stats note coerces like the table note", () => {
  assert.equal(normalizeViews([{ ...STATS, note: { evil: 1 } }])[0].note, null);
  assert.equal(normalizeViews([{ ...STATS, note: "Ghi chú" }])[0].note, "Ghi chú");
});

test("non-finite and fractional counts clamp to safe integers", () => {
  const rows = [
    { value: "a", count: "Infinity" },
    { value: "b", count: 1e400 },
    { value: "c", count: Number.NaN },
    { value: "d", count: -1 },
    { value: "e", count: 3.9 },
  ];
  const out = normalizeViews([{ ...STATS, charts: [{ ...STATS.charts[0], rows }] }]);
  assert.deepEqual(out[0].charts[0].rows.map((row) => row.count), [0, 0, 0, 0, 3]);
});
