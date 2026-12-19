import test from "node:test";
import assert from "node:assert/strict";
import { isExternalSource, previewParams } from "../src/source-preview.js";

test("preview url carries the source's own scope and session", () => {
  const url = previewParams({
    file: "bao-cao.pdf",
    page: 3,
    mode: "research",
    source_scope: "upload",
    session_id: "123e4567-e89b-12d3-a456-426614174000",
  }, { language: "ja" });
  const params = new URL(url, "http://localhost").searchParams;
  assert.equal(params.get("mode"), "research");
  assert.equal(params.get("language"), "ja");
  assert.equal(params.get("source_scope"), "upload");
  assert.equal(params.get("session_id"), "123e4567-e89b-12d3-a456-426614174000");
  assert.equal(params.get("file"), "bao-cao.pdf");
  assert.equal(params.get("page"), "3");
});

test("preview url falls back to topic scope and mode as session", () => {
  const params = new URL(previewParams({ file: "a.pdf", page: 1 }), "http://localhost").searchParams;
  assert.equal(params.get("mode"), "mkac");
  assert.equal(params.get("source_scope"), "topic");
  assert.equal(params.get("session_id"), "mkac");
  assert.equal(params.get("page"), "1");
});

test("only http(s) urls are treated as external sources", () => {
  assert.equal(isExternalSource({ url: "https://example.com/a" }), true);
  assert.equal(isExternalSource({ url: "javascript:alert(1)" }), false);
  assert.equal(isExternalSource(null), false);
});
