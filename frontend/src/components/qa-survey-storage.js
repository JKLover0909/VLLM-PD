import { createEmptySurveyDraft, resolveInitialSurveyLanguage } from "../qa-survey-route.js";
export const DRAFT_STORAGE_KEY = "meibook-qa-survey-draft-v1";
const EMPLOYEE_STORAGE_KEY = "meibook-mkac-employee";
export const LANGUAGE_STORAGE_KEY = "meibook-language";

export function readStoredEmployee() {
  try {
    const parsed = JSON.parse(localStorage.getItem(EMPLOYEE_STORAGE_KEY) || "null");
    return parsed?.id && parsed?.name ? parsed : null;
  } catch {
    return null;
  }
}

export function readInitialLanguage() {
  let stored = "";
  try {
    stored = localStorage.getItem(LANGUAGE_STORAGE_KEY) || "";
  } catch {
    stored = "";
  }
  return resolveInitialSurveyLanguage({
    search: window.location.search,
    storedLanguage: stored,
  });
}

export function loadSavedDraft() {
  const prefill = readStoredEmployee();
  const empty = createEmptySurveyDraft(prefill);
  try {
    const raw = localStorage.getItem(DRAFT_STORAGE_KEY);
    if (!raw) return empty;
    const saved = JSON.parse(raw);
    if (!saved || typeof saved !== "object") return empty;
    return {
      ...empty,
      ...saved,
      answers: {
        ...empty.answers,
        ...(saved.answers || {}),
        A2_items: Array.isArray(saved.answers?.A2_items)
          ? [
              saved.answers.A2_items[0] || "",
              saved.answers.A2_items[1] || "",
              saved.answers.A2_items[2] || "",
            ]
          : ["", "", ""],
        B_ratings:
          saved.answers?.B_ratings && typeof saved.answers.B_ratings === "object"
            ? saved.answers.B_ratings
            : {},
        B_top3: Array.isArray(saved.answers?.B_top3) ? saved.answers.B_top3 : [],
      },
    };
  } catch {
    return empty;
  }
}
