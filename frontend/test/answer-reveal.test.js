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
    for (let i = 0; i < 300 && height < target; i++) {
      const next = revealHeight(height, target, 16, i > 0);
      assert.ok(next > height && next <= target);
      if (i < 5) assert.ok(next < target);
      height = next;
    }
    assert.equal(height, target);
  }
});

test('a second burst is paced even after a pause and reflow can shrink content', () => {
  const next = revealHeight(200, 1200, 10000);
  assert.ok(next > 200 && next < 300);
  assert.equal(revealHeight(450, 300, 16), 300);
});
