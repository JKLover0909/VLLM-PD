import test from "node:test";
import assert from "node:assert/strict";
import { isNearBottom, shouldObserveRobotMutations } from "../src/scroll-follow.js";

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

test("shouldObserveRobotMutations pauses subtree MutationObserver while streaming tokens", () => {
  assert.equal(shouldObserveRobotMutations({ state: "answering", hasConversation: true }), false);
  assert.equal(shouldObserveRobotMutations({ state: "working", hasConversation: true }), true);
  assert.equal(shouldObserveRobotMutations({ state: "ready", hasConversation: true }), true);
  assert.equal(shouldObserveRobotMutations({ state: "ready", hasConversation: false }), true);
});
