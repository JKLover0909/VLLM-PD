import test from "node:test";
import assert from "node:assert/strict";
import { gazePosition } from "../src/agent-presence.js";

test("gaze is bounded and centered for invalid inputs", () => {
  assert.deepEqual(gazePosition(1000, -1000), { x: 1, y: -1 });
  assert.deepEqual(gazePosition(NaN, Infinity), { x: 0, y: 0 });
  assert.deepEqual(gazePosition(0, 0), { x: 0, y: 0 });
});
