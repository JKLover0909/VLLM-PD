import { applyTheme, nextTheme, storedTheme } from "../theme-preference.js";
import React, { useEffect, useMemo, useState } from "react";
import { BarChart3, BookOpen, ExternalLink, Moon, Sun } from "lucide-react";
import { QA_SURVEY_COPY } from "../qa-survey-data.js";
import { resolveSurveyRecipient } from "../qa-survey-route.js";
import SurveyFormView from "./SurveyFormView.jsx";
import ResultsDashboardView from "./ResultsDashboardView.jsx";
import { LANGUAGE_STORAGE_KEY, readInitialLanguage } from "./qa-survey-storage.js";
import "../qa-survey.css";

export default function QaSurveyApp({ initialView = "survey" }) {
  const [view, setView] = useState(initialView);
  const [language, setLanguage] = useState(readInitialLanguage);
  const [theme, setTheme] = useState(storedTheme);
  const recipient = useMemo(() => resolveSurveyRecipient(window.location.search), []);

  const copy = QA_SURVEY_COPY[language === "ja" ? "ja" : "vi"];

  useEffect(() => {
    document.documentElement.lang = language;
    document.title = `${copy.headerTitle} — Meibook`;
    try {
      localStorage.setItem(LANGUAGE_STORAGE_KEY, language);
      const url = new URL(window.location.href);
      url.searchParams.set("lang", language);
      window.history.replaceState({}, "", url.toString());
    } catch {
      // Ignore.
    }
  }, [language, copy.headerTitle]);

  useEffect(() => { applyTheme(theme); }, [theme]);

  useEffect(() => {
    const onPop = () => {
      const p = window.location.pathname.replace(/\/+$/, "");
      setView(p === "/qa-survey/results" ? "results" : "survey");
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const switchView = (targetView) => {
    const nextPath = targetView === "results" ? "/qa-survey/results" : "/qa-survey";
    const url = new URL(window.location.href);
    url.pathname = nextPath;
    window.history.pushState({}, "", url.toString());
    setView(targetView);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  return (
    <div className="qa-survey-shell">
      <header className="qa-survey-header">
        <div className="qa-survey-header-inner">
          <div className="qa-survey-brand">
            <img src="/mkac-logo.png" alt="Meiko Automation" className="qa-survey-logo" />
            <div className="qa-survey-brand-text">
              <span className="qa-survey-kicker">{copy.headerBadge}</span>
              <h1>{copy.headerTitle}</h1>
            </div>
          </div>

          <div className="qa-survey-toolbar">
            {view === "results" && (
              <button
                type="button"
                className="qs-btn qs-btn-ghost"
                onClick={() => switchView("survey")}
              >
                <BookOpen size={15} />
                <span>{copy.openSurvey}</span>
              </button>
            )}

            <a href="/" className="qs-btn qs-btn-ghost">
              <ExternalLink size={14} />
              <span>{copy.openMeibook}</span>
            </a>

            <button
              type="button"
              className="qs-btn qs-btn-ghost"
              aria-label={theme === "dark" ? copy.themeLight : copy.themeDark}
              title={theme === "dark" ? copy.themeLight : copy.themeDark}
              onClick={() => setTheme(nextTheme)}
            >
              {theme === "dark" ? <Sun size={16} /> : <Moon size={16} />}
            </button>

            <div className="qs-lang-switch" role="group" aria-label="Language switch">
              <button
                type="button"
                className={language === "vi" ? "is-active" : ""}
                aria-pressed={language === "vi"}
                onClick={() => setLanguage("vi")}
              >
                VI
              </button>
              <button
                type="button"
                className={language === "ja" ? "is-active" : ""}
                aria-pressed={language === "ja"}
                onClick={() => setLanguage("ja")}
              >
                JA
              </button>
            </div>
          </div>
        </div>
      </header>

      <main className="qa-survey-main">
        {view === "results" ? (
          <ResultsDashboardView language={language} copy={copy} />
        ) : (
          <SurveyFormView language={language} copy={copy} recipient={recipient} />
        )}
      </main>

      <footer className="qs-subtle-footer">
        <span>Meiko Automation · Meibook QA AI Agent Survey</span>
        {view === "survey" ? (
          <a
            href="/qa-survey/results"
            onClick={(e) => {
              e.preventDefault();
              switchView("results");
            }}
          >
            <BarChart3 size={13} style={{ verticalAlign: "text-bottom", marginRight: 4 }} />
            {copy.openResults}
          </a>
        ) : (
          <a
            href="/qa-survey"
            onClick={(e) => {
              e.preventDefault();
              switchView("survey");
            }}
          >
            {copy.openSurvey}
          </a>
        )}
      </footer>
    </div>
  );
}
