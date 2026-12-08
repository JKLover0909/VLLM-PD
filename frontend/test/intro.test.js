import test from "node:test";
import assert from "node:assert/strict";
import {
  formatElapsed,
  handoffTransform,
  introDuration,
  introForced,
  introStageTilt,
  introVariant,
  shouldPlayIntro,
} from "../src/intro.js";

// Product decision (2026-11-18): the wake-up intro plays on every page load,
// including reloads, so users always see it. It stays skippable and never
// blocks the app; "?intro=0" turns it off for one load (kiosk, demos, tests).
test("intro plays on every load, including repeated reloads", () => {
  assert.equal(shouldPlayIntro(), true);
  assert.equal(shouldPlayIntro({ search: "" }), true);
  for (let load = 0; load < 3; load += 1) assert.equal(shouldPlayIntro({ search: "?mode=mes" }), true);
});

test("intro does not depend on storage, so blocked storage still shows it", () => {
  const throwing = { getItem() { throw new Error("blocked"); }, setItem() { throw new Error("blocked"); } };
  assert.equal(shouldPlayIntro({ storage: throwing }), true);
});

test("?intro=0 skips the intro for a single load; ?intro=1 still plays", () => {
  assert.equal(shouldPlayIntro({ search: "?intro=0" }), false);
  assert.equal(shouldPlayIntro({ search: "?mode=mes&intro=0" }), false);
  assert.equal(shouldPlayIntro({ search: "?intro=1" }), true);
  assert.equal(introForced("?intro=1"), true);
  assert.equal(introForced("?mode=mes"), false);
});

test("variant honours reduced motion, save-data and very weak devices only", () => {
  assert.equal(introVariant({ reduced: true, cores: 16 }), "reduced");
  assert.equal(introVariant({ saveData: true, cores: 16 }), "lite");
  assert.equal(introVariant({ cores: 2 }), "lite");
  assert.equal(introVariant({ cores: 8 }), "full");
  // Unknown signals are not treated as weak.
  assert.equal(introVariant({}), "full");
  assert.equal(introVariant({ cores: undefined }), "full");
});

test("reduced intro is short; full intro stays under the 10 s attention limit", () => {
  assert.ok(introDuration("reduced") <= 1000);
  assert.ok(introDuration("full") <= 3000);
});

test("elapsed time is whole seconds of real wall-clock time", () => {
  assert.equal(formatElapsed(0), "0 giây");
  assert.equal(formatElapsed(12_900), "12 giây");
  assert.equal(formatElapsed(75_000), "1 phút 15 giây");
  assert.equal(formatElapsed(12_000, "ja"), "12秒");
  assert.equal(formatElapsed(75_000, "ja"), "1分15秒");
  assert.equal(formatElapsed(-5), "0 giây");
  assert.equal(formatElapsed(undefined), "0 giây");
});

test("handoff flies the intro robot onto the real robot's box", () => {
  const from = { left: 600, top: 300, width: 120, height: 120 };
  const to = { left: 100, top: 80, width: 60, height: 60 };
  // Center (660,360) -> (130,110); scale 0.5.
  assert.deepEqual(handoffTransform(from, to), { x: -530, y: -250, scale: 0.5 });
});

test("handoff is skipped when either box is missing or empty", () => {
  const box = { left: 0, top: 0, width: 10, height: 10 };
  assert.equal(handoffTransform(null, box), null);
  assert.equal(handoffTransform(box, undefined), null);
  assert.equal(handoffTransform({ ...box, width: 0 }, box), null);
  assert.equal(handoffTransform(box, { ...box, height: 0 }), null);
});

test("handoff scale is clamped so a tiny or huge target never distorts", () => {
  const from = { left: 0, top: 0, width: 100, height: 100 };
  assert.equal(handoffTransform(from, { left: 0, top: 0, width: 1, height: 1 }).scale, 0.2);
  assert.equal(handoffTransform(from, { left: 0, top: 0, width: 900, height: 900 }).scale, 2);
});

test("waiting copy prefers the real backend status and never invents progress", async () => {
  const { waitingCopy } = await import("../src/intro.js");
  assert.deepEqual(waitingCopy({ status: "Đang truy vấn MES", elapsedMs: 3000 }), { label: "Đang truy vấn MES", hint: "" });
  const vi = waitingCopy({ status: "", elapsedMs: 3000 });
  assert.equal(vi.hint, "");
  assert.doesNotMatch(vi.label, /đối chiếu|tổng hợp|sắp có|nguồn/i);
  const ja = waitingCopy({ status: "", elapsedMs: 3000, language: "ja" });
  assert.match(ja.label, /[぀-ヿ一-龯]/);
});

test("after 10 s the waiting copy says it can take longer and can be stopped", async () => {
  const { waitingCopy } = await import("../src/intro.js");
  assert.equal(waitingCopy({ elapsedMs: 9_999 }).hint, "");
  assert.match(waitingCopy({ elapsedMs: 10_000 }).hint, /Dừng/);
  assert.match(waitingCopy({ elapsedMs: 12_000, language: "ja" }).hint, /停止/);
  // Real status still wins for the label; the hint is time-based only.
  assert.equal(waitingCopy({ status: "Đang dịch", elapsedMs: 15_000 }).label, "Đang dịch");
});

test("introStageTilt computes bounded 3D parallax from pointer and skips non-full variants or invalid rects", () => {
  const viewport = { width: 1000, height: 800 };
  assert.equal(introStageTilt(viewport, 500, 400, "reduced"), null);
  assert.equal(introStageTilt(viewport, 500, 400, "lite"), null);
  assert.equal(introStageTilt({ width: 0, height: 800 }, 500, 400, "full"), null);

  const center = introStageTilt(viewport, 500, 400, "full");
  assert.deepEqual(center, { rx: 0, ry: 0, px: 0, py: 0 });

  const extreme = introStageTilt(viewport, 5000, -5000, "full");
  assert.ok(Math.abs(extreme.rx) <= 9);
  assert.ok(Math.abs(extreme.ry) <= 9);
  assert.equal(extreme.px, 1);
  assert.equal(extreme.py, -1);
});