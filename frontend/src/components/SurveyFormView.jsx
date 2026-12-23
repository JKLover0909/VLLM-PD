import React, { useEffect, useRef, useState } from "react";
import { ArrowLeft, ArrowRight, BookOpen, Check, CheckCircle2, Printer, RotateCcw, X } from "lucide-react";
import { B_CODES, OPTION_GROUPS, ROLE_CODES } from "../qa-survey-data.js";
import { buildSubmissionPayload, createEmptySurveyDraft, toggleMultiChoice, toggleTop3Choice, validateEntireSurvey, validateSurveyStep } from "../qa-survey-route.js";
import { DRAFT_STORAGE_KEY, loadSavedDraft, readStoredEmployee } from "./qa-survey-storage.js";

function IntroExplainerContent({ copy, recipient }) {
  const greeting = recipient
    ? copy.intro.recipientPrefix
      ? `${copy.intro.recipientPrefix}${recipient}`
      : `${recipient} 様`
    : copy.intro.defaultGreeting;

  return (
    <div>
      <p className="qs-letter-greeting">{greeting}</p>
      <p className="qs-letter-lead">{copy.intro.lead}</p>

      <span className="qs-section-badge">{copy.intro.whatIsTitle}</span>

      <div className="qs-intro-block">
        <h3>{copy.intro.conceptTitle}</h3>
        <div className="qs-concept-box">{copy.intro.conceptBody}</div>
      </div>

      <div className="qs-intro-block">
        <h3>{copy.intro.compareTitle}</h3>
        <div className="qs-table-wrap">
          <table className="qs-compare-table">
            <thead>
              <tr>
                <th>{copy.intro.compareLeftHead}</th>
                <th>{copy.intro.compareRightHead}</th>
              </tr>
            </thead>
            <tbody>
              {copy.intro.comparisonRows.map(([left, right], index) => (
                <tr key={index}>
                  <td>– {left}</td>
                  <td>✓ {right}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="qs-intro-block">
        <h3>{copy.intro.flowTitle}</h3>
        <div className="qs-flow-row">
          {copy.intro.flowSteps.map((stepText, idx) => (
            <div className="qs-flow-step" key={idx}>
              <strong>STEP {idx + 1}</strong>
              <span>{stepText}</span>
            </div>
          ))}
        </div>
      </div>

      <div className="qs-intro-block">
        <h3>{copy.intro.examplesTitle}</h3>
        <div className="qs-examples-grid">
          {copy.intro.examples.map(([ask, action], idx) => (
            <div className="qs-example-card" key={idx}>
              <p className="qs-example-ask">{ask}</p>
              <p className="qs-example-do">➜ {action}</p>
            </div>
          ))}
        </div>
      </div>

      <div className="qs-principles-box">
        <strong>{copy.intro.principlesLabel}</strong> {copy.intro.principlesBody}
      </div>
      <p className="qs-sender-line">{copy.intro.sender}</p>
    </div>
  );
}

function MultiChoiceBlock({
  code,
  title,
  groupKey,
  selected,
  onToggle,
  otherValue,
  onOtherChange,
  copy,
}) {
  const codes = OPTION_GROUPS[groupKey] || [];
  const labels = copy.options[groupKey] || {};
  const hasOther = codes.includes("other") && selected.includes("other");

  return (
    <div className="qs-question-block">
      <div className="qs-question-head">
        <span className="qs-qcode">{code}</span>
        <h3 className="qs-qtitle">{title}</h3>
      </div>
      <div className="qs-check-grid">
        {codes.map((optCode) => {
          const checked = selected.includes(optCode);
          return (
            <label
              key={optCode}
              className={`qs-check-card ${checked ? "is-checked" : ""}`}
            >
              <input
                type="checkbox"
                checked={checked}
                onChange={() => onToggle(optCode)}
              />
              <span>{labels[optCode] || optCode}</span>
            </label>
          );
        })}
      </div>
      {hasOther && onOtherChange && (
        <div style={{ marginTop: 8 }}>
          <input
            type="text"
            className="qs-input"
            value={otherValue || ""}
            onChange={(e) => onOtherChange(e.target.value)}
            placeholder={copy.partA.otherPlaceholder}
            maxLength={300}
          />
        </div>
      )}
    </div>
  );
}

export default function SurveyFormView({ language, copy, recipient }) {
  const [step, setStep] = useState(0);
  const [draft, setDraft] = useState(loadSavedDraft);
  const [errorMsg, setErrorMsg] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [submittedInfo, setSubmittedInfo] = useState(null);
  const [guideOpen, setGuideOpen] = useState(false);
  const guideTriggerRef = useRef(null);
  const guideDialogRef = useRef(null);

  useEffect(() => {
    try {
      localStorage.setItem(DRAFT_STORAGE_KEY, JSON.stringify(draft));
    } catch {
      // Ignore storage quota errors.
    }
  }, [draft]);

  useEffect(() => {
    if (!guideOpen) return undefined;
    const onKey = (e) => {
      if (e.key === "Escape") {
        setGuideOpen(false);
        requestAnimationFrame(() => guideTriggerRef.current?.focus());
        return;
      }
      if (e.key !== "Tab") return;
      const items = [
        ...(guideDialogRef.current?.querySelectorAll(
          'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])',
        ) || []),
      ].filter((node) => !node.disabled);
      if (!items.length) return;
      const first = items[0];
      const last = items[items.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [guideOpen]);

  const updateAnswer = (key, value) => {
    setErrorMsg("");
    setDraft((prev) => ({
      ...prev,
      answers: {
        ...prev.answers,
        [key]: value,
      },
    }));
  };

  const goStep = (nextStep) => {
    if (nextStep > step) {
      const err = validateSurveyStep(step, draft, language);
      if (err) {
        setErrorMsg(err);
        window.scrollTo({ top: 0, behavior: "smooth" });
        return;
      }
    }
    setErrorMsg("");
    setStep(nextStep);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const resetDraft = () => {
    const fresh = createEmptySurveyDraft(readStoredEmployee());
    setDraft(fresh);
    setErrorMsg("");
    setSubmittedInfo(null);
    setStep(0);
    try {
      localStorage.removeItem(DRAFT_STORAGE_KEY);
    } catch {
      // Ignore.
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    const check = validateEntireSurvey(draft, language);
    if (check.message) {
      setStep(check.step);
      setErrorMsg(check.message);
      window.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }
    setSubmitting(true);
    setErrorMsg("");
    try {
      const payload = buildSubmissionPayload(draft, language);
      const response = await fetch("/api/surveys/qa/submissions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!response.ok) {
        let msg = copy.validation.submitFailed;
        try {
          const body = await response.json();
          if (typeof body?.detail === "string") msg = body.detail;
          else if (body?.detail?.message) msg = body.detail.message;
        } catch {
          // Keep default error message.
        }
        throw new Error(msg);
      }
      const result = await response.json();
      try {
        localStorage.removeItem(DRAFT_STORAGE_KEY);
      } catch {
        // Ignore.
      }
      setSubmittedInfo(result);
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (err) {
      setErrorMsg(err.message || copy.validation.submitFailed);
    } finally {
      setSubmitting(false);
    }
  };

  if (submittedInfo) {
    return (
      <section className="qs-card">
        <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 12 }}>
          <CheckCircle2 size={32} color="#059669" />
          <h2 style={{ margin: 0 }}>{copy.thanks.title}</h2>
        </div>
        <p style={{ marginTop: 0 }}>{copy.thanks.body}</p>
        <p className="qs-draft-note">
          {copy.thanks.submittedAt}:{" "}
          <strong>{new Date(submittedInfo.submitted_at).toLocaleString(language === "ja" ? "ja-JP" : "vi-VN")}</strong>
          {" · "}
          {draft.respondent_name}
        </p>
        <div className="qs-nav-footer">
          <button type="button" className="qs-btn" onClick={() => window.print()}>
            <Printer size={16} />
            <span>{copy.thanks.printBtn}</span>
          </button>
          <button type="button" className="qs-btn qs-btn-primary" onClick={resetDraft}>
            <RotateCcw size={16} />
            <span>{copy.thanks.newResponseBtn}</span>
          </button>
        </div>
      </section>
    );
  }

  const ans = draft.answers;
  const ratedCount = B_CODES.filter((c) => Number(ans.B_ratings?.[c]) >= 1).length;

  return (
    <form onSubmit={handleSubmit} noValidate>
      <nav className="qs-stepper" aria-label="Survey steps">
        {copy.steps.map((st, idx) => {
          const done = idx < step && !validateSurveyStep(idx, draft, language);
          return (
            <button
              key={st.id}
              type="button"
              className={`qs-step-tab ${step === idx ? "is-active" : ""} ${done ? "is-done" : ""}`}
              onClick={() => goStep(idx)}
            >
              <span className="qs-step-num">{done ? <Check size={14} /> : idx + 1}</span>
              <span>{st.title}</span>
            </button>
          );
        })}
      </nav>

      {step > 0 && (
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12, flexWrap: "wrap", gap: 8 }}>
          <button
            ref={guideTriggerRef}
            type="button"
            className="qs-btn qs-btn-ghost"
            onClick={() => setGuideOpen(true)}
          >
            <BookOpen size={15} />
            <span>{copy.openGuideBtn}</span>
          </button>
          <span className="qs-draft-note">{copy.draftSaved}</span>
        </div>
      )}

      {errorMsg && (
        <div className="qs-error-banner" role="alert">
          {errorMsg}
        </div>
      )}

      {step === 0 && (
        <>
          <section className="qs-card">
            <IntroExplainerContent copy={copy} recipient={recipient} />
          </section>

          <section className="qs-card">
            <div className="qs-card-header">
              <h2>{copy.respondent.sectionTitle}</h2>
              <p>{copy.respondent.sectionHint}</p>
            </div>
            <div className="qs-form-grid">
              <div className="qs-field">
                <label className="qs-label" htmlFor="qs-resp-name">
                  {copy.respondent.nameLabel}
                </label>
                <input
                  id="qs-resp-name"
                  type="text"
                  className="qs-input"
                  value={draft.respondent_name}
                  onChange={(e) => {
                    setErrorMsg("");
                    setDraft((p) => ({ ...p, respondent_name: e.target.value }));
                  }}
                  placeholder={copy.respondent.namePlaceholder}
                  maxLength={120}
                  required
                />
              </div>

              <div className="qs-field">
                <label className="qs-label" htmlFor="qs-resp-emp">
                  {copy.respondent.empIdLabel}
                </label>
                <input
                  id="qs-resp-emp"
                  type="text"
                  inputMode="numeric"
                  className="qs-input"
                  value={draft.respondent_employee_id}
                  onChange={(e) => {
                    const digits = e.target.value.replace(/\D/g, "").slice(0, 6);
                    setErrorMsg("");
                    setDraft((p) => ({ ...p, respondent_employee_id: digits }));
                  }}
                  placeholder={copy.respondent.empIdPlaceholder}
                />
              </div>

              <div className="qs-field">
                <label className="qs-label" htmlFor="qs-resp-role">
                  {copy.respondent.roleLabel}
                </label>
                <select
                  id="qs-resp-role"
                  className="qs-select"
                  value={draft.respondent_role}
                  onChange={(e) =>
                    setDraft((p) => ({ ...p, respondent_role: e.target.value }))
                  }
                >
                  {ROLE_CODES.map((rCode) => (
                    <option key={rCode} value={rCode}>
                      {copy.respondent.roles[rCode]}
                    </option>
                  ))}
                </select>
                {draft.respondent_role === "other" && (
                  <input
                    type="text"
                    className="qs-input"
                    value={draft.respondent_role_other}
                    onChange={(e) =>
                      setDraft((p) => ({ ...p, respondent_role_other: e.target.value }))
                    }
                    placeholder={copy.respondent.roleOtherPlaceholder}
                    maxLength={200}
                  />
                )}
              </div>

              <div className="qs-field">
                <label className="qs-label" htmlFor="qs-resp-area">
                  {copy.respondent.areaLabel}
                </label>
                <input
                  id="qs-resp-area"
                  type="text"
                  className="qs-input"
                  value={draft.respondent_area}
                  onChange={(e) =>
                    setDraft((p) => ({ ...p, respondent_area: e.target.value }))
                  }
                  placeholder={copy.respondent.areaPlaceholder}
                  maxLength={200}
                />
              </div>
            </div>

            <div className="qs-nav-footer">
              <button type="button" className="qs-btn qs-btn-ghost" onClick={resetDraft}>
                <RotateCcw size={15} />
                <span>{copy.clearDraft}</span>
              </button>
              <button
                type="button"
                className="qs-btn qs-btn-primary"
                onClick={() => goStep(1)}
              >
                <span>{copy.nav.startSurvey}</span>
                <ArrowRight size={16} />
              </button>
            </div>
          </section>
        </>
      )}

      {step === 1 && (
        <section className="qs-card">
          <div className="qs-card-header">
            <h2>{copy.partA.title}</h2>
            <p>{copy.partA.subtitle}</p>
          </div>

          <MultiChoiceBlock
            code="A1"
            title={copy.partA.A1}
            groupKey="A1"
            selected={ans.A1}
            onToggle={(c) => updateAnswer("A1", toggleMultiChoice(ans.A1, c))}
            otherValue={ans.A1_other}
            onOtherChange={(v) => updateAnswer("A1_other", v)}
            copy={copy}
          />

          <div className="qs-question-block">
            <div className="qs-question-head">
              <span className="qs-qcode">A2</span>
              <h3 className="qs-qtitle">{copy.partA.A2}</h3>
            </div>
            <div className="qs-a2-stack">
              {[0, 1, 2].map((idx) => (
                <div className="qs-a2-row" key={idx}>
                  <span className="qs-a2-num">{idx + 1}</span>
                  <input
                    type="text"
                    className="qs-input"
                    value={ans.A2_items?.[idx] || ""}
                    onChange={(e) => {
                      const next = [...(ans.A2_items || ["", "", ""])];
                      next[idx] = e.target.value;
                      updateAnswer("A2_items", next);
                    }}
                    placeholder={copy.partA.A2Placeholders[idx]}
                    maxLength={400}
                  />
                </div>
              ))}
            </div>
          </div>

          <MultiChoiceBlock
            code="A3"
            title={copy.partA.A3}
            groupKey="A3"
            selected={ans.A3}
            onToggle={(c) => updateAnswer("A3", toggleMultiChoice(ans.A3, c))}
            otherValue={ans.A3_other}
            onOtherChange={(v) => updateAnswer("A3_other", v)}
            copy={copy}
          />

          <div className="qs-question-block">
            <div className="qs-question-head">
              <span className="qs-qcode">A4</span>
              <h3 className="qs-qtitle">{copy.partA.A4}</h3>
            </div>
            <p className="qs-sublabel">{copy.partA.A4SourcesSub}</p>
            <div className="qs-check-grid">
              {OPTION_GROUPS.A4_sources.map((optCode) => {
                const checked = ans.A4_sources.includes(optCode);
                return (
                  <label
                    key={optCode}
                    className={`qs-check-card ${checked ? "is-checked" : ""}`}
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() =>
                        updateAnswer("A4_sources", toggleMultiChoice(ans.A4_sources, optCode))
                      }
                    />
                    <span>{copy.options.A4_sources[optCode]}</span>
                  </label>
                );
              })}
            </div>
            {ans.A4_sources.includes("other") && (
              <div style={{ marginTop: 8 }}>
                <input
                  type="text"
                  className="qs-input"
                  value={ans.A4_sources_other}
                  onChange={(e) => updateAnswer("A4_sources_other", e.target.value)}
                  placeholder={copy.partA.otherPlaceholder}
                  maxLength={300}
                />
              </div>
            )}
            <label className="qs-sublabel" htmlFor="qs-a4-diff" style={{ display: "block", marginTop: 12 }}>
              {copy.partA.A4DiffSub}
            </label>
            <textarea
              id="qs-a4-diff"
              className="qs-textarea"
              value={ans.A4_difficulty}
              onChange={(e) => updateAnswer("A4_difficulty", e.target.value)}
              placeholder={copy.partA.A4DiffPlaceholder}
              maxLength={1500}
            />
          </div>

          <div className="qs-question-block">
            <div className="qs-question-head">
              <span className="qs-qcode">A5</span>
              <label className="qs-qtitle" htmlFor="qs-a5">
                {copy.partA.A5}
              </label>
            </div>
            <textarea
              id="qs-a5"
              className="qs-textarea"
              value={ans.A5}
              onChange={(e) => updateAnswer("A5", e.target.value)}
              placeholder={copy.partA.A5Placeholder}
              maxLength={1500}
            />
          </div>

          <div className="qs-question-block">
            <div className="qs-question-head">
              <span className="qs-qcode">A6</span>
              <label className="qs-qtitle" htmlFor="qs-a6">
                {copy.partA.A6}
              </label>
            </div>
            <textarea
              id="qs-a6"
              className="qs-textarea"
              value={ans.A6}
              onChange={(e) => updateAnswer("A6", e.target.value)}
              placeholder={copy.partA.A6Placeholder}
              maxLength={1500}
            />
          </div>

          <div className="qs-question-block">
            <div className="qs-question-head">
              <span className="qs-qcode">A7</span>
              <label className="qs-qtitle" htmlFor="qs-a7">
                {copy.partA.A7}
              </label>
            </div>
            <textarea
              id="qs-a7"
              className="qs-textarea"
              value={ans.A7}
              onChange={(e) => updateAnswer("A7", e.target.value)}
              placeholder={copy.partA.A7Placeholder}
              maxLength={1500}
            />
          </div>

          <MultiChoiceBlock
            code="A8"
            title={copy.partA.A8}
            groupKey="A8"
            selected={ans.A8}
            onToggle={(c) => updateAnswer("A8", toggleMultiChoice(ans.A8, c))}
            otherValue={ans.A8_other}
            onOtherChange={(v) => updateAnswer("A8_other", v)}
            copy={copy}
          />

          <div className="qs-nav-footer">
            <button type="button" className="qs-btn" onClick={() => goStep(0)}>
              <ArrowLeft size={16} />
              <span>{copy.nav.back}</span>
            </button>
            <button type="button" className="qs-btn qs-btn-primary" onClick={() => goStep(2)}>
              <span>{copy.nav.next}</span>
              <ArrowRight size={16} />
            </button>
          </div>
        </section>
      )}

      {step === 2 && (
        <section className="qs-card">
          <div className="qs-card-header">
            <h2>
              {copy.partB.title} <small style={{ fontWeight: 600, color: "var(--qs-primary)" }}>({ratedCount}/10)</small>
            </h2>
            <p>{copy.partB.subtitle}</p>
          </div>

          <div className="qs-scale-legend">
            {copy.partB.scaleLegend.map((item) => (
              <span key={item.score}>{item.label}</span>
            ))}
          </div>

          <div className="qs-rating-list">
            {B_CODES.map((code) => {
              const currentScore = Number(ans.B_ratings?.[code] || 0);
              return (
                <div
                  key={code}
                  className={`qs-rating-row ${currentScore >= 1 ? "is-rated" : ""}`}
                >
                  <div className="qs-rating-text">
                    <span className="qs-qcode">{code}</span>
                    <span>{copy.bItems[code]}</span>
                  </div>
                  <div className="qs-rating-buttons" role="group" aria-label={`${code}: ${copy.bItems[code]}`}>
                    {[1, 2, 3, 4, 5].map((score) => {
                      const selected = currentScore === score;
                      return (
                        <button
                          key={score}
                          type="button"
                          className={`qs-rating-btn ${selected ? "is-selected" : ""} ${score >= 4 ? "score-high" : ""}`}
                          aria-pressed={selected}
                          onClick={() =>
                            updateAnswer("B_ratings", {
                              ...ans.B_ratings,
                              [code]: score,
                            })
                          }
                        >
                          {score}
                        </button>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>

          <div className="qs-top3-box">
            <div className="qs-top3-head">
              <div>
                <h3 style={{ margin: "0 0 3px", fontSize: "1rem" }}>{copy.partB.top3Title}</h3>
                <p style={{ margin: 0, fontSize: "0.84rem", color: "var(--qs-muted)" }}>
                  {copy.partB.top3Hint}
                </p>
              </div>
              <span className="qs-top3-counter">
                {copy.partB.top3SelectedCount.replace("{count}", String(ans.B_top3.length))}
              </span>
            </div>

            <div className="qs-top3-grid">
              {B_CODES.map((code) => {
                const rankIdx = ans.B_top3.indexOf(code);
                const picked = rankIdx !== -1;
                const score = ans.B_ratings?.[code];
                return (
                  <button
                    key={code}
                    type="button"
                    className={`qs-top3-item ${picked ? "is-picked" : ""}`}
                    disabled={!picked && ans.B_top3.length >= 3}
                    aria-pressed={picked}
                    onClick={() =>
                      updateAnswer("B_top3", toggleTop3Choice(ans.B_top3, code))
                    }
                  >
                    <span>
                      <strong>{code}</strong>
                      {score ? ` (${score}/5)` : ""} · {copy.bItems[code]}
                    </span>
                    {picked && <span className="qs-top3-rank">#{rankIdx + 1}</span>}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="qs-nav-footer">
            <button type="button" className="qs-btn" onClick={() => goStep(1)}>
              <ArrowLeft size={16} />
              <span>{copy.nav.back}</span>
            </button>
            <button type="button" className="qs-btn qs-btn-primary" onClick={() => goStep(3)}>
              <span>{copy.nav.next}</span>
              <ArrowRight size={16} />
            </button>
          </div>
        </section>
      )}

      {step === 3 && (
        <section className="qs-card">
          <div className="qs-card-header">
            <h2>{copy.partC.title}</h2>
            <p>{copy.partC.subtitle}</p>
          </div>

          <MultiChoiceBlock
            code="C1"
            title={copy.partC.C1}
            groupKey="C1"
            selected={ans.C1}
            onToggle={(c) => updateAnswer("C1", toggleMultiChoice(ans.C1, c))}
            copy={copy}
          />

          <MultiChoiceBlock
            code="C2"
            title={copy.partC.C2}
            groupKey="C2"
            selected={ans.C2}
            onToggle={(c) => updateAnswer("C2", toggleMultiChoice(ans.C2, c))}
            copy={copy}
          />

          <MultiChoiceBlock
            code="C3"
            title={copy.partC.C3}
            groupKey="C3"
            selected={ans.C3}
            onToggle={(c) => updateAnswer("C3", toggleMultiChoice(ans.C3, c))}
            copy={copy}
          />

          <MultiChoiceBlock
            code="C4"
            title={copy.partC.C4}
            groupKey="C4"
            selected={ans.C4}
            onToggle={(c) => updateAnswer("C4", toggleMultiChoice(ans.C4, c))}
            otherValue={ans.C4_other}
            onOtherChange={(v) => updateAnswer("C4_other", v)}
            copy={copy}
          />

          <div className="qs-question-block">
            <div className="qs-question-head">
              <span className="qs-qcode">C5</span>
              <label className="qs-qtitle" htmlFor="qs-c5">
                {copy.partC.C5}
              </label>
            </div>
            <textarea
              id="qs-c5"
              className="qs-textarea"
              value={ans.C5}
              onChange={(e) => updateAnswer("C5", e.target.value)}
              placeholder={copy.partC.C5Placeholder}
              maxLength={1500}
            />
          </div>

          <MultiChoiceBlock
            code="C6"
            title={copy.partC.C6}
            groupKey="C6"
            selected={ans.C6}
            onToggle={(c) => updateAnswer("C6", toggleMultiChoice(ans.C6, c))}
            copy={copy}
          />

          <MultiChoiceBlock
            code="C7"
            title={copy.partC.C7}
            groupKey="C7"
            selected={ans.C7}
            onToggle={(c) => updateAnswer("C7", toggleMultiChoice(ans.C7, c))}
            otherValue={ans.C7_other}
            onOtherChange={(v) => updateAnswer("C7_other", v)}
            copy={copy}
          />

          <div className="qs-question-block">
            <div className="qs-question-head">
              <label className="qs-qtitle" htmlFor="qs-extra">
                {copy.partC.extraNotes}
              </label>
            </div>
            <textarea
              id="qs-extra"
              className="qs-textarea"
              value={ans.extra_notes}
              onChange={(e) => updateAnswer("extra_notes", e.target.value)}
              placeholder={copy.partC.extraNotesPlaceholder}
              maxLength={1500}
            />
          </div>

          <div className="qs-nav-footer">
            <button type="button" className="qs-btn" onClick={() => goStep(2)} disabled={submitting}>
              <ArrowLeft size={16} />
              <span>{copy.nav.back}</span>
            </button>
            <button type="submit" className="qs-btn qs-btn-primary" disabled={submitting}>
              <Check size={17} />
              <span>{submitting ? copy.nav.submitting : copy.nav.submit}</span>
            </button>
          </div>
        </section>
      )}

      {guideOpen && (
        <div
          className="qs-modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label={copy.intro.whatIsTitle}
          onClick={(e) => {
            if (e.target === e.currentTarget) setGuideOpen(false);
          }}
        >
          <div className="qs-modal" ref={guideDialogRef}>
            <div className="qs-modal-head">
              <strong>{copy.headerTitle}</strong>
              <button
                type="button"
                className="qs-btn qs-btn-ghost"
                onClick={() => setGuideOpen(false)}
              >
                <X size={16} />
                <span>{copy.closeGuideBtn}</span>
              </button>
            </div>
            <IntroExplainerContent copy={copy} recipient={recipient} />
          </div>
        </div>
      )}
    </form>
  );
}
