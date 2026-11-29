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

test("component dispatches stats views to the overview card", () => {
  assert.match(source, /function Fivem1eOverviewCard\(\{\s*view,\s*language\s*\}\)[\s\S]{0,6000}report-kpis/);
  assert.match(source, /view\.kind === "stats"\s*\?\s*<Fivem1eOverviewCard/);
  assert.match(source, /<Fivem1eTableView/);
  assert.match(source, /Fivem1eViewFallback/);
});

test("overview card reuses report CSS and has no download or email controls", () => {
  const start = source.indexOf("function Fivem1eOverviewCard");
  const end = source.indexOf("function Fivem1eMode(", start);
  assert.ok(start > -1 && end > start, "overview card function body must be bounded");
  const card = source.slice(start, end);
  assert.match(card, /report-bar-row/);
  assert.match(card, /report-bar-label/);
  assert.match(card, /report-bar-track/);
  assert.match(card, /report-bar-fill/);
  assert.match(card, /<strong>/);   // visible count, matching the 3-column report CSS
  assert.match(card, /role="img"/);
  assert.match(card, /aria-label/);
  assert.doesNotMatch(card, /ReportArtifactCard|downloadCsv|onEmail|mail|download/);
  assert.doesNotMatch(card, /dangerouslySetInnerHTML/);
  assert.match(card, /report-artifact|msm-view/);
  assert.match(card, /Math\.max\(2,\s*Math\.round/);
});
