import assert from "node:assert/strict";
import test from "node:test";

import { buildChatPayload } from "../src/chat/chat-stream.js";
import {
  MODEL_PREF_KEY, modelOptions, readModelPreference, resetModelPreference, resolveModelId, writeModelPreference,
} from "../src/chat/model-pref.js";

function memoryStorage() {
  const data = new Map();
  return {
    data,
    getItem: (key) => (data.has(key) ? data.get(key) : null),
    setItem: (key, value) => data.set(key, String(value)),
    removeItem: (key) => data.delete(key),
  };
}

const CAPS = { models: [
  { id: "vtea", label: "vtea-1.2" },
  { id: "hingon", label: "Hingon 0.1 Free" },
  { id: "old", label: "Old-Model" },
  { id: "fallback", label: "81-CuoiVoiDiHoc" },
  { id: "", label: "bad" }, { id: "x" }, null,
] };

test("modelOptions keeps only well-formed id/label pairs", () => {
  assert.deepEqual(modelOptions(CAPS).map((item) => item.id), [
    "vtea", "hingon", "old", "fallback",
  ]);
  assert.deepEqual(modelOptions({}), []);
  assert.deepEqual(modelOptions(null), []);
});

test("VTEA remains the default when Old-Model is available or selected", () => {
  const options = modelOptions(CAPS);
  assert.equal(readModelPreference(memoryStorage(), options), "vtea");
  assert.equal(resolveModelId(options, "azure-chat-fallback"), "vtea");
  assert.equal(resolveModelId(options, "old"), "old");
  assert.equal(resolveModelId(options.filter((item) => item.id !== "vtea"), ""), "hingon");
  assert.equal(resolveModelId([], "vtea"), "");
});

test("choice is remembered per tab and reset clears it", () => {
  const options = modelOptions(CAPS);
  const storage = memoryStorage();
  writeModelPreference(storage, "hingon");
  assert.equal(storage.getItem(MODEL_PREF_KEY), "hingon");
  assert.equal(readModelPreference(storage, options), "hingon");
  resetModelPreference(storage);
  assert.equal(readModelPreference(storage, options), "vtea");
});

test("blocked storage never throws", () => {
  const broken = { getItem() { throw new Error("blocked"); }, setItem() { throw new Error("blocked"); }, removeItem() { throw new Error("blocked"); } };
  assert.equal(readModelPreference(broken, modelOptions(CAPS)), "vtea");
  writeModelPreference(broken, "hingon");
  resetModelPreference(broken);
});

test("payload carries only the public model id", () => {
  const payload = buildChatPayload({ question: "hi", employeeId: "1", language: "vi", modelId: "hingon" });
  assert.equal(payload.model_id, "hingon");
  assert.equal("model_id" in buildChatPayload({ question: "hi", employeeId: "1", language: "vi" }), false);
});
