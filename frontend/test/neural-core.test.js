import test from "node:test";
import assert from "node:assert/strict";
import {
  CORE_PALETTES,
  dampValue,
  resolveCoreTier,
  stateVisualProfile,
} from "../src/neural-core.js";

test("resolveCoreTier disables animation when motion is off or prefers-reduced-motion is active", () => {
  assert.equal(resolveCoreTier({ motion: false, reduced: false, webgl2: true, cores: 16 }), "static");
  assert.equal(resolveCoreTier({ motion: true, reduced: true, webgl2: true, cores: 16 }), "static");
});

test("resolveCoreTier selects webgl2 on capable hardware and falls back cleanly without WebGL2 or on save-data/low-core devices", () => {
  assert.equal(resolveCoreTier({ motion: true, reduced: false, webgl2: true, cores: 8 }), "webgl2");
  assert.equal(resolveCoreTier({ motion: true, reduced: false, webgl2: true }), "webgl2");
  assert.equal(resolveCoreTier({ motion: true, reduced: false, webgl2: false, cores: 8 }), "css");
  assert.equal(resolveCoreTier({ motion: true, reduced: false, webgl2: true, saveData: true, cores: 8 }), "css");
  assert.equal(resolveCoreTier({ motion: true, reduced: false, webgl2: true, cores: 2 }), "css");
});

test("stateVisualProfile maps every real agent state to distinct bounded shader parameters", () => {
  const ready = stateVisualProfile("ready");
  const composing = stateVisualProfile("composing");
  const working = stateVisualProfile("working");
  const answering = stateVisualProfile("answering");
  const error = stateVisualProfile("error");

  assert.ok(working.speed > ready.speed, "working spins faster than idle ready");
  assert.ok(working.turbulence > ready.turbulence, "working has higher plasma turbulence");
  assert.ok(composing.energy > ready.energy, "composing brightens to show active listening");
  assert.ok(answering.pulse > ready.pulse, "answering emits rhythmic wave pulses");
  assert.equal(error.alert, 1, "error state switches accent toward alert");

  for (const state of ["ready", "composing", "working", "answering", "asking", "complete", "stopped", "error", "unknown"]) {
    const profile = stateVisualProfile(state);
    assert.ok(profile.speed >= 0 && profile.speed <= 3);
    assert.ok(profile.energy >= 0.2 && profile.energy <= 2);
    assert.ok(profile.turbulence >= 0 && profile.turbulence <= 2);
    assert.ok(profile.rim >= 0.1 && profile.rim <= 1.5);
  }
});

test("CORE_PALETTES provides normalized RGB triplets for both light and dark themes", () => {
  for (const theme of ["light", "dark"]) {
    const palette = CORE_PALETTES[theme];
    assert.ok(palette, `missing palette for ${theme}`);
    for (const key of ["primary", "secondary", "accent", "alert"]) {
      assert.equal(palette[key].length, 3);
      for (const channel of palette[key]) {
        assert.ok(channel >= 0 && channel <= 1, `${theme}.${key} channel out of [0,1]`);
      }
    }
  }
});

test("dampValue is frame-rate independent, monotonic and bounded on tab refocus spikes", () => {
  const step60 = dampValue(0, 1, 6, 1 / 60);
  const twoSteps120 = dampValue(dampValue(0, 1, 6, 1 / 120), 1, 6, 1 / 120);
  assert.ok(Math.abs(step60 - twoSteps120) < 1e-6, "exponential damping matches across 60Hz and 120Hz");
  // Huge delta after hidden tab is clamped so values never overshoot.
  const spiked = dampValue(0, 1, 6, 10);
  assert.ok(spiked >= 0 && spiked <= 1);
});
