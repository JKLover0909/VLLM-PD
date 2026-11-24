import assert from "node:assert/strict";
import test from "node:test";
import fs from "node:fs";

const source = fs.readFileSync(new URL("../src/components/Fivem1eMode.jsx", import.meta.url), "utf8");

test("component copies views from the reducer into each turn", () => {
  assert.match(source, /views:\s*next\.views/);
  assert.match(source, /views:\s*\[\]/);
});

test("component renders the guarded view table and missing-view fallback", () => {
  const guarded = source.match(/turn\.done[^)]*Array\.isArray\(turn\.views\)[\s\S]{0,300}Fivem1eTableView/);
  assert.ok(guarded, "view table must render inside the turn.done + views guard");
  assert.match(source, /Fivem1eViewFallback/);
});
