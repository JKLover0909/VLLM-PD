import test from "node:test";
import assert from "node:assert/strict";

import {
  buildSubmissionPayload,
  createEmptySurveyDraft,
  qaSurveyHref,
  resolveInitialSurveyLanguage,
  resolveQaSurveyRoute,
  resolveSurveyRecipient,
  shouldShowRobotSurveyInvite,
  toggleTop3Choice,
  validateSurveyStep,
} from "../src/qa-survey-route.js";
import { B_CODES, OPTION_GROUPS, QA_SURVEY_COPY } from "../src/qa-survey-data.js";

test("qaSurveyHref and shouldShowRobotSurveyInvite control survey entry points", () => {
  assert.equal(qaSurveyHref("vi"), "/qa-survey?lang=vi");
  assert.equal(qaSurveyHref("ja"), "/qa-survey?lang=ja");
  assert.equal(qaSurveyHref("unknown"), "/qa-survey?lang=vi");

  assert.equal(shouldShowRobotSurveyInvite({ state: "ready", dismissed: false }), true);
  assert.equal(shouldShowRobotSurveyInvite({ state: "ready", dismissed: true }), false);
  assert.equal(shouldShowRobotSurveyInvite({ state: "composing", dismissed: false }), false);
  assert.equal(shouldShowRobotSurveyInvite({ state: "working", dismissed: false }), false);
  assert.equal(shouldShowRobotSurveyInvite({ state: "error", dismissed: false }), false);
});

test("resolveQaSurveyRoute recognizes survey and results paths only", () => {
  assert.equal(resolveQaSurveyRoute("/qa-survey"), "survey");
  assert.equal(resolveQaSurveyRoute("/qa-survey/"), "survey");
  assert.equal(resolveQaSurveyRoute("/qa-survey/results"), "results");
  assert.equal(resolveQaSurveyRoute("/qa-survey/results/"), "results");
  assert.equal(resolveQaSurveyRoute("/"), null);
  assert.equal(resolveQaSurveyRoute("/", "?survey=qa&lang=ja"), "survey");
  assert.equal(resolveQaSurveyRoute("/", "?survey=qa-results"), "results");
  assert.equal(resolveQaSurveyRoute("/qa-survey/unknown"), null);
});

test("resolveInitialSurveyLanguage honors URL lang parameter before stored language", () => {
  assert.equal(resolveInitialSurveyLanguage({ search: "?lang=ja", storedLanguage: "vi" }), "ja");
  assert.equal(resolveInitialSurveyLanguage({ search: "?lang=vi", storedLanguage: "ja" }), "vi");
  assert.equal(resolveInitialSurveyLanguage({ search: "", storedLanguage: "ja" }), "ja");
  assert.equal(resolveInitialSurveyLanguage({ search: "", storedLanguage: "" }), "vi");
  assert.equal(resolveSurveyRecipient("?lang=ja&to=Example-Recipient"), "Example-Recipient");
});

test("bilingual copy covers all B1..B10 items and option groups in VI and JA", () => {
  assert.equal(B_CODES.length, 10);
  for (const lang of ["vi", "ja"]) {
    const copy = QA_SURVEY_COPY[lang];
    assert.ok(copy.headerTitle);
    assert.equal(copy.intro.comparisonRows.length, 4);
    assert.equal(copy.intro.examples.length, 4);
    for (const code of B_CODES) {
      assert.ok(copy.bItems[code], `Missing ${code} in ${lang}`);
    }
    for (const [group, codes] of Object.entries(OPTION_GROUPS)) {
      for (const code of codes) {
        assert.ok(copy.options[group]?.[code], `Missing ${group}.${code} in ${lang}`);
      }
    }
  }
});

test("validateSurveyStep and toggleTop3Choice enforce step rules and preserve language-neutral state", () => {
  const draft = createEmptySurveyDraft();
  assert.ok(validateSurveyStep(0, draft, "vi"));

  draft.respondent_name = "Test QA Engineer";
  assert.equal(validateSurveyStep(0, draft, "vi"), "");

  // Step 1 requires A1 and at least one A2 item
  assert.ok(validateSurveyStep(1, draft, "ja"));
  draft.answers.A1 = ["5m1e", "msm"];
  draft.answers.A2_items = ["集計作業", "", ""];
  assert.equal(validateSurveyStep(1, draft, "ja"), "");

  // Step 2 requires all B1..B10 rated and 1..3 Top-3 items
  assert.ok(validateSurveyStep(2, draft, "ja"));
  for (const code of B_CODES) {
    draft.answers.B_ratings[code] = 4;
  }
  assert.ok(validateSurveyStep(2, draft, "ja"));

  let top3 = [];
  top3 = toggleTop3Choice(top3, "B1");
  top3 = toggleTop3Choice(top3, "B3");
  top3 = toggleTop3Choice(top3, "B4");
  // 4th choice does not exceed max 3
  top3 = toggleTop3Choice(top3, "B6");
  assert.deepEqual(top3, ["B1", "B3", "B4"]);
  draft.answers.B_top3 = top3;
  assert.equal(validateSurveyStep(2, draft, "ja"), "");

  const payloadJa = buildSubmissionPayload(draft, "ja");
  const payloadVi = buildSubmissionPayload(draft, "vi");
  assert.deepEqual(payloadJa.answers, payloadVi.answers);
  assert.equal(payloadJa.ui_language, "ja");
  assert.equal(payloadVi.ui_language, "vi");
});
