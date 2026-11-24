// Pure helpers for the 5M1E table views the agent sends in done.result.views.
// No React, no DOM here; downloadCsv is the only browser-aware function.

// Keep in sync with the agent backend: domain/fivem1e/compact.py MAX_ROWS,
// domain/fivem1e/export.py EXPORT_MAX_ROWS. Verified by test, not inferred.
export const VIEW_MAX_ROWS = 15;
export const EXPORT_MAX_ROWS = 2000;

function isTableView(view) {
  return Boolean(view)
    && view.kind === "table"
    && Array.isArray(view.columns)
    && view.columns.length > 0
    && Array.isArray(view.rows);
}

const asString = (value) => (typeof value === "string" ? value : "");
const asStringOrNull = (value) => (typeof value === "string" ? value : null);

export function normalizeViews(raw) {
  if (!Array.isArray(raw)) return [];
  return raw.filter(isTableView).map((view) => ({
    ...view,
    // Only strings may reach React as text or the filename; anything else
    // would crash rendering or sneak an object into the DOM.
    title: asString(view.title),
    note: asStringOrNull(view.note),
    export_note: asStringOrNull(view.export_note),
    rows: view.rows.slice(0, VIEW_MAX_ROWS),
    export_rows: Array.isArray(view.export_rows)
      ? view.export_rows.slice(0, EXPORT_MAX_ROWS)
      : null,
  }));
}

export function safeCsvCell(value) {
  if (value === null || value === undefined) return "";
  // Strip all leading Unicode whitespace (tab, LF, VT, FF, CR, space, NBSP,
  // BOM, U+3000, ...) so a formula cannot hide behind any of them.
  const text = String(value).replace(/^\s+/u, "");
  const guarded = "=+-@".includes(text.charAt(0)) ? "'" + text : text;
  return /[",\r\n]/.test(guarded)
    ? '"' + guarded.replace(/"/g, '""') + '"'
    : guarded;
}

// True only for the exact condensed head the agent emits
// (domain/fivem1e/views.py CONDENSE_HEAD + CONDENSE_SHOWN), optionally after
// a preamble; a plain sentence mentioning "trong bảng bên dưới" must not match.
export function isCondensedAnswer(answer) {
  return typeof answer === "string"
    && /Tìm thấy \d+ báo cáo(?:, hiển thị \d+ dòng đầu)? trong bảng bên dưới\./.test(answer);
}

export function viewToCsv(view) {
  const columns = Array.isArray(view?.columns) ? view.columns : [];
  const body = Array.isArray(view?.export_rows)
    ? view.export_rows
    : Array.isArray(view?.rows) ? view.rows : [];
  const lines = [
    columns.map(safeCsvCell).join(","),
    ...body.map((row) => (Array.isArray(row) ? row.map(safeCsvCell).join(",") : "")),
  ];
  // BOM first so Excel reads Vietnamese correctly; RFC 4180 lines end with CRLF.
  return "﻿" + lines.join("\r\n");
}

function slugifyTitle(text) {
  return text
    .replace(/đ/g, "d")
    .replace(/Đ/g, "d")
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+/, "")
    .slice(0, 60)
    .replace(/-+$/, "");
}

export function csvFileName(view) {
  const title = typeof view?.title === "string" ? view.title : "";
  return `5m1e-${slugifyTitle(title) || "bang"}.csv`;
}

export function downloadCsv(view) {
  if (typeof document === "undefined") return;
  const url = URL.createObjectURL(new Blob([viewToCsv(view)], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = csvFileName(view);
  try {
    document.body.appendChild(link);
    link.click();
  } finally {
    link.remove();
    // Revoke on the next event-loop turn so the browser download starts first.
    setTimeout(() => URL.revokeObjectURL(url), 0);
  }
}
