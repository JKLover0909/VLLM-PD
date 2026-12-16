import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import { resolveStoredTheme, nextTheme } from "../src/theme-preference.js";

const bootstrap = readFileSync(new URL("../index.html", import.meta.url), "utf8").match(/<script>([\s\S]*?)<\/script>/)[1];

for (const [stored, expected] of [[null, "dark"], ["system", "dark"], ["invalid", "dark"], ["dark", "dark"], ["light", "light"]]) {
  test(`first paint and application agree: ${stored} → ${expected}`, () => {
    const root = { dataset: {}, style: {} };
    const document = { documentElement: root, querySelector: () => ({ setAttribute() {} }) };
    runInNewContext(bootstrap, { document, localStorage: { getItem: () => stored } });
    assert.equal(root.dataset.theme, expected);
    assert.equal(root.style.colorScheme, expected);
    assert.equal(resolveStoredTheme(stored), expected);
  });
}

test("toggle only alternates between dark and light", () => {
  assert.equal(nextTheme("dark"), "light");
  assert.equal(nextTheme("light"), "dark");
});
