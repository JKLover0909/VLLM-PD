import test from "node:test";
import assert from "node:assert/strict";
import { canAnimate, prefersReducedMotion } from "../src/motion.js";

test("animation is allowed only when motion is on, not reduced and supported", () => {
  assert.equal(canAnimate({ motion: true, reduced: false }), true);
  assert.equal(canAnimate({ motion: false, reduced: false }), false);
  assert.equal(canAnimate({ motion: true, reduced: true }), false);
});

test("prefersReducedMotion is false when matchMedia is unavailable", () => {
  assert.equal(prefersReducedMotion(), false);
});
