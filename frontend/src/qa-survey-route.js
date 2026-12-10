import { B_CODES, QA_SURVEY_COPY } from "./qa-survey-data.js";

const EMP_ID_RE = /^\d{6}$/;

export function qaSurveyHref(language) {
  return `/qa-survey?lang=${language === "ja" ? "ja" : "vi"}`;
}

export function shouldShowRobotSurveyInvite({ state, dismissed }) {
  return state === "ready" && !dismissed;
}

export function resolveQaSurveyRoute(pathname = "", search = "") {
  const clean = String(pathname || "").replace(/\/+$/, "");
  if (clean === "/qa-survey") return "survey";
  if (clean === "/qa-survey/results") return "results";
  try {
    const params = new URLSearchParams(search || "");
    const q = (params.get("survey") || "").trim().toLowerCase();
    if (q === "qa") return "survey";
    if (q === "qa-results") return "results";
  } catch {
    // Ignore malformed query string.
  }
  return null;
}

export function resolveInitialSurveyLanguage({ search = "", storedLanguage = "" } = {}) {
  try {
    const params = new URLSearchParams(search || "");
    const urlLang = (params.get("lang") || "").trim().toLowerCase();
    if (urlLang === "ja" || urlLang === "vi") return urlLang;
  } catch {
    // Ignore malformed query strings.
  }
  return storedLanguage === "ja" ? "ja" : "vi";
}

export function resolveSurveyRecipient(search = "") {
  try {
    const params = new URLSearchParams(search || "");
    const raw = (params.get("to") || "").trim();
    return raw.slice(0, 80);
  } catch {
    return "";
  }
}

export function createEmptySurveyDraft(prefillEmployee = null) {
  const isRealEmployee =
    prefillEmployee?.id &&
    prefillEmployee.id !== "000000" &&
    prefillEmployee?.name;

  return {
    respondent_name: isRealEmployee ? String(prefillEmployee.name) : "",
    respondent_employee_id: isRealEmployee ? String(prefillEmployee.id) : "",
    respondent_role: "engineer",
    respondent_role_other: "",
    respondent_area: isRealEmployee && prefillEmployee.department ? String(prefillEmployee.department) : "",
    answers: {
      A1: [],
      A1_other: "",
      A2_items: ["", "", ""],
      A3: [],
      A3_other: "",
      A4_sources: [],
      A4_sources_other: "",
      A4_difficulty: "",
      A5: "",
      A6: "",
      A7: "",
      A8: [],
      A8_other: "",
      B_ratings: {},
      B_top3: [],
      C1: [],
      C2: [],
      C3: [],
      C4: [],
      C4_other: "",
      C5: "",
      C6: [],
      C7: [],
      C7_other: "",
      extra_notes: "",
    },
  };
}

export function toggleMultiChoice(list = [], code) {
  const current = Array.isArray(list) ? list : [];
  return current.includes(code)
    ? current.filter((item) => item !== code)
    : [...current, code];
}

export function toggleTop3Choice(list = [], code) {
  const current = Array.isArray(list) ? list : [];
  if (current.includes(code)) {
    return current.filter((item) => item !== code);
  }
  if (current.length >= 3) {
    return current;
  }
  return [...current, code];
}

export function validateSurveyStep(step, draft, language = "vi") {
  const copy = QA_SURVEY_COPY[language === "ja" ? "ja" : "vi"].validation;
  const name = String(draft?.respondent_name || "").trim();
  const empId = String(draft?.respondent_employee_id || "").trim();

  if (step === 0) {
    if (!name) return copy.nameRequired;
    if (empId && !EMP_ID_RE.test(empId)) return copy.empIdInvalid;
    return "";
  }

  const ans = draft?.answers || {};
  if (step === 1) {
    if (!Array.isArray(ans.A1) || ans.A1.length === 0) return copy.a1Required;
    const nonEmptyA2 = (ans.A2_items || []).map((x) => String(x || "").trim()).filter(Boolean);
    if (nonEmptyA2.length === 0) return copy.a2Required;
    return "";
  }

  if (step === 2) {
    const ratings = ans.B_ratings || {};
    const allRated = B_CODES.every((code) => {
      const score = Number(ratings[code]);
      return Number.isInteger(score) && score >= 1 && score <= 5;
    });
    if (!allRated) return copy.bRatingsRequired;
    const top3 = Array.isArray(ans.B_top3) ? ans.B_top3 : [];
    if (top3.length < 1 || top3.length > 3) return copy.bTop3Required;
    return "";
  }

  return "";
}

export function validateEntireSurvey(draft, language = "vi") {
  for (const step of [0, 1, 2]) {
    const err = validateSurveyStep(step, draft, language);
    if (err) return { step, message: err };
  }
  return { step: -1, message: "" };
}

export function buildSubmissionPayload(draft, language = "vi") {
  const ans = draft?.answers || {};
  const normalizedRatings = {};
  for (const code of B_CODES) {
    normalizedRatings[code] = Number(ans.B_ratings?.[code] || 3);
  }
  return {
    ui_language: language === "ja" ? "ja" : "vi",
    respondent_name: String(draft?.respondent_name || "").trim(),
    respondent_employee_id: String(draft?.respondent_employee_id || "").trim(),
    respondent_role: draft?.respondent_role || "engineer",
    respondent_role_other: String(draft?.respondent_role_other || "").trim(),
    respondent_area: String(draft?.respondent_area || "").trim(),
    answers: {
      A1: Array.isArray(ans.A1) ? ans.A1 : [],
      A1_other: String(ans.A1_other || "").trim(),
      A2_items: (ans.A2_items || []).map((item) => String(item || "").trim()).filter(Boolean).slice(0, 3),
      A3: Array.isArray(ans.A3) ? ans.A3 : [],
      A3_other: String(ans.A3_other || "").trim(),
      A4_sources: Array.isArray(ans.A4_sources) ? ans.A4_sources : [],
      A4_sources_other: String(ans.A4_sources_other || "").trim(),
      A4_difficulty: String(ans.A4_difficulty || "").trim(),
      A5: String(ans.A5 || "").trim(),
      A6: String(ans.A6 || "").trim(),
      A7: String(ans.A7 || "").trim(),
      A8: Array.isArray(ans.A8) ? ans.A8 : [],
      A8_other: String(ans.A8_other || "").trim(),
      B_ratings: normalizedRatings,
      B_top3: Array.isArray(ans.B_top3) ? ans.B_top3.slice(0, 3) : [],
      C1: Array.isArray(ans.C1) ? ans.C1 : [],
      C2: Array.isArray(ans.C2) ? ans.C2 : [],
      C3: Array.isArray(ans.C3) ? ans.C3 : [],
      C4: Array.isArray(ans.C4) ? ans.C4 : [],
      C4_other: String(ans.C4_other || "").trim(),
      C5: String(ans.C5 || "").trim(),
      C6: Array.isArray(ans.C6) ? ans.C6 : [],
      C7: Array.isArray(ans.C7) ? ans.C7 : [],
      C7_other: String(ans.C7_other || "").trim(),
      extra_notes: String(ans.extra_notes || "").trim(),
    },
  };
}
