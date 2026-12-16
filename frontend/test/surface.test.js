import assert from "node:assert/strict";
import test from "node:test";

import { normalizeSurface, resolveInitialSurface, SURFACE_STORAGE_KEY } from "../src/surface.js";
import { resolveQaSurveyRoute } from "../src/qa-survey-route.js";

test("defaults to Chat when the backend enables it", () => {
  assert.equal(resolveInitialSurface({ chatEnabled: true }), "chat");
  assert.equal(resolveInitialSurface({ chatEnabled: true, stored: "chat" }), "chat");
});

test("remembers Work within the tab", () => {
  assert.equal(resolveInitialSurface({ chatEnabled: true, stored: "work" }), "work");
});

test("falls back to Work when Chat is disabled or unknown", () => {
  assert.equal(resolveInitialSurface({ chatEnabled: false, stored: "chat" }), "work");
  assert.equal(resolveInitialSurface({}), "work");
});

test("normalizes unexpected surface values", () => {
  assert.equal(normalizeSurface("chat"), "chat");
  assert.equal(normalizeSurface("work"), "work");
  assert.equal(normalizeSurface("cowork"), "");
  assert.equal(normalizeSurface(undefined), "");
  assert.equal(SURFACE_STORAGE_KEY, "meibook-surface");
});

test("QA survey routes still win before the Chat/Work shell", () => {
  assert.equal(resolveQaSurveyRoute("/qa-survey", ""), "survey");
  assert.equal(resolveQaSurveyRoute("/", "?survey=qa-results"), "results");
  assert.equal(resolveQaSurveyRoute("/", ""), null);
});
