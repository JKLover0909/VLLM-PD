import test from "node:test";
import assert from "node:assert/strict";
import { anchorFollowTop, isNearBottom, shouldObserveRobotMutations } from "../src/scroll-follow.js";

test("isNearBottom returns true when within threshold of the bottom", () => {
  assert.equal(isNearBottom({ scrollTop: 900, clientHeight: 500, scrollHeight: 1400 }), true);
  assert.equal(isNearBottom({ scrollTop: 840, clientHeight: 500, scrollHeight: 1400 }), true);
  assert.equal(isNearBottom({ scrollTop: 700, clientHeight: 500, scrollHeight: 1400 }), false);
});

test("isNearBottom handles short content that does not overflow", () => {
  assert.equal(isNearBottom({ scrollTop: 0, clientHeight: 800, scrollHeight: 400 }), true);
  assert.equal(isNearBottom(null), true);
});

test("isNearBottom respects custom threshold", () => {
  assert.equal(isNearBottom({ scrollTop: 860, clientHeight: 500, scrollHeight: 1400 }, 30), false);
  assert.equal(isNearBottom({ scrollTop: 875, clientHeight: 500, scrollHeight: 1400 }, 30), true);
});

test("anchorFollowTop follows the bottom until the prompt reaches the top edge", () => {
  // Prompt is 400px below the viewport top; bottom is 60px away.
  assert.equal(
    anchorFollowTop({ scrollTop: 100, clientHeight: 500, scrollHeight: 660, promptTop: 540, viewportTop: 140 }),
    160,
  );
  // Once the bottom would push the prompt past the top margin, stop at the margin.
  assert.equal(
    anchorFollowTop({ scrollTop: 500, clientHeight: 500, scrollHeight: 1800, promptTop: 292, viewportTop: 140, margin: 12 }),
    640,
  );
  // Prompt already at or above the top edge, or content fits: no more scroll.
  assert.equal(anchorFollowTop({ scrollTop: 640, clientHeight: 500, scrollHeight: 1800, promptTop: 152, viewportTop: 140 }), null);
  assert.equal(anchorFollowTop({ scrollTop: 0, clientHeight: 800, scrollHeight: 400, promptTop: 100, viewportTop: 0 }), null);
});

test("shouldObserveRobotMutations pauses subtree MutationObserver while streaming tokens", () => {
  assert.equal(shouldObserveRobotMutations({ state: "answering", hasConversation: true }), false);
  assert.equal(shouldObserveRobotMutations({ state: "working", hasConversation: true }), true);
  assert.equal(shouldObserveRobotMutations({ state: "ready", hasConversation: true }), true);
  assert.equal(shouldObserveRobotMutations({ state: "ready", hasConversation: false }), true);
});
