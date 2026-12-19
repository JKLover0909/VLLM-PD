import test from 'node:test';
import assert from 'node:assert/strict';
import { revealHeight, shouldReveal } from '../src/chat/answer-reveal.js';

test('small replies, history, stopped answers and reduced motion do not animate', () => {
  const live = { current: true, status: 'done', motion: true, reduced: false };
  assert.ok(shouldReveal(live));
  assert.ok(shouldReveal({ ...live, status: 'streaming' }));
  for (const patch of [{ current: false }, { reduced: true }, { motion: false }, { status: 'error' }, { status: 'stopped' }]) {
    assert.equal(shouldReveal({ ...live, ...patch }), false);
  }
  assert.equal(revealHeight(0, 100, 16), 100);
  assert.equal(revealHeight(240, 265, 16), 265);
});

test('a large burst progresses smoothly, catches up and ends exactly at the bottom', () => {
  for (const target of [340, 2000, 15000]) {
    let height = 0;
    for (let i = 0; i < 1200 && height < target; i++) {
      const next = revealHeight(height, target, 16, i > 0);
      assert.ok(next > height && next <= target);
      if (i < 5) assert.ok(next < target);
      height = next;
    }
    assert.equal(height, target);
  }
});

test('a typical answer unfolds at a readable pace instead of snapping in', () => {
  // 4000px (~10-12 screens) spreads over roughly 3-4 s at ~60 fps.
  let height = 0;
  let frames = 0;
  while (height < 4000 && frames < 1000) {
    height = revealHeight(height, 4000, 16, frames > 0);
    frames += 1;
  }
  assert.ok(frames >= 120, `too fast: ${frames} frames`);
  assert.ok(frames <= 420, `too slow: ${frames} frames`);
});

test('a second burst is paced even after a pause and reflow can shrink content', () => {
  // A 10 s gap is clamped to the 48 ms frame budget, so a resumed burst moves
  // at normal speed rather than jumping.
  const after = revealHeight(200, 1200, 10000);
  assert.ok(after > 200 && after < 250);
  const next = revealHeight(200, 1200, 16);
  assert.ok(next > 200 && next < 240);
  assert.equal(revealHeight(450, 300, 16), 300);
});
