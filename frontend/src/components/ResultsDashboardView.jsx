import React, { useMemo, useState } from "react";
import { Download, Lock, Printer, RefreshCw, Save, ShieldCheck, X } from "lucide-react";
import { B_CODES } from "../qa-survey-data.js";
import { readStoredEmployee } from "./qa-survey-storage.js";

export default function ResultsDashboardView({ language, copy }) {
  const rCopy = copy.results;
  const storedEmp = readStoredEmployee();
  const initialEmpId =
    storedEmp?.id && storedEmp.id !== "000000" ? storedEmp.id : "";

  const [empId, setEmpId] = useState(initialEmpId);
  const [adminKey, setAdminKey] = useState("");
  const [unlocked, setUnlocked] = useState(false);
  const [loading, setLoading] = useState(false);
  const [authError, setAuthError] = useState("");
  const [data, setData] = useState(null);
  const [noteDrafts, setNoteDrafts] = useState({});
  const [savedNoteId, setSavedNoteId] = useState("");
  const [actionError, setActionError] = useState("");

  const fetchResults = async (targetEmpId, targetKey) => {
    setLoading(true);
    setAuthError("");
    try {
      const res = await fetch("/api/surveys/qa/results", {
        headers: {
          "X-Survey-Employee-Id": targetEmpId,
          "X-Survey-Admin-Key": targetKey,
        },
      });
      if (!res.ok) {
        let msg = "403 Forbidden";
        try {
          const body = await res.json();
          msg = body?.detail?.message || body?.detail || msg;
        } catch {
          // Ignore.
        }
        throw new Error(msg);
      }
      const json = await res.json();
      setData(json);
      setUnlocked(true);
      const initialNotes = {};
      for (const s of json.submissions || []) {
        initialNotes[s.id] = s.admin_note || "";
      }
      setNoteDrafts(initialNotes);
    } catch (err) {
      setUnlocked(false);
      setData(null);
      setAuthError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleUnlock = (e) => {
    e.preventDefault();
    fetchResults(empId.trim(), adminKey.trim());
  };

  const handleLock = () => {
    setUnlocked(false);
    setData(null);
    setAdminKey("");
  };

  const handleDownload = async (format) => {
    setActionError("");
    try {
      const res = await fetch(`/api/surveys/qa/export?format=${format}&lang=${language}`, {
        headers: {
          "X-Survey-Employee-Id": empId.trim(),
          "X-Survey-Admin-Key": adminKey.trim(),
        },
      });
      if (!res.ok) {
        setActionError(rCopy.exportFailed || copy.validation.submitFailed);
        return;
      }
      const blob = await res.blob();
      const disposition = res.headers.get("Content-Disposition") || "";
      const match = disposition.match(/filename="([^"]+)"/);
      const filename = match ? match[1] : `qa_survey.${format === "markdown" ? "md" : format}`;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch {
      setActionError(rCopy.exportFailed || copy.validation.submitFailed);
    }
  };

  const handleSaveNote = async (submissionId) => {
    setActionError("");
    try {
      const res = await fetch(`/api/surveys/qa/submissions/${submissionId}/notes`, {
        method: "PUT",
        headers: {
          "Content-Type": "application/json",
          "X-Survey-Employee-Id": empId.trim(),
          "X-Survey-Admin-Key": adminKey.trim(),
        },
        body: JSON.stringify({ admin_note: noteDrafts[submissionId] || "" }),
      });
      if (res.ok) {
        setSavedNoteId(submissionId);
        setTimeout(() => setSavedNoteId(""), 2000);
      } else {
        setActionError(rCopy.noteSaveFailed || copy.validation.submitFailed);
      }
    } catch {
      setActionError(rCopy.noteSaveFailed || copy.validation.submitFailed);
    }
  };

  const openQuestionTopics = useMemo(() => {
    if (!data?.submissions?.length) return [];
    const specs = [
      { key: "A2_items", code: "A2", title: copy.partA.A2, isArray: true },
      { key: "A4_difficulty", code: "A4", title: copy.partA.A4DiffSub },
      { key: "A5", code: "A5", title: copy.partA.A5 },
      { key: "A6", code: "A6", title: copy.partA.A6 },
      { key: "A7", code: "A7", title: copy.partA.A7 },
      { key: "C5", code: "C5", title: copy.partC.C5 },
      { key: "extra_notes", code: "+", title: copy.partC.extraNotes },
    ];
    return specs.map((spec) => {
      const entries = [];
      for (const sub of data.submissions) {
        const val = sub.answers?.[spec.key];
        const text = spec.isArray
          ? (val || []).filter(Boolean).join(" · ")
          : String(val || "").trim();
        if (text) {
          entries.push({
            id: sub.id,
            name: sub.respondent_name,
            role: copy.respondent.roles[sub.respondent_role] || sub.respondent_role,
            lang: sub.ui_language?.toUpperCase() || "VI",
            text,
          });
        }
      }
      return { ...spec, entries };
    });
  }, [data, copy]);

  if (!unlocked || !data) {
    return (
      <section className="qs-card qs-gate-card">
        <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 8 }}>
          <ShieldCheck size={26} color="#0284c7" />
          <h2 style={{ margin: 0, fontSize: "1.12rem" }}>{rCopy.gateTitle}</h2>
        </div>
        <p style={{ marginTop: 0, fontSize: "0.88rem", color: "var(--qs-muted)" }}>
          {rCopy.gateDesc}
        </p>

        {authError && (
          <div className="qs-error-banner" role="alert">
            {authError}
          </div>
        )}

        <form onSubmit={handleUnlock} style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div className="qs-field">
            <label className="qs-label" htmlFor="qs-admin-emp">
              {rCopy.empIdLabel}
            </label>
            <input
              id="qs-admin-emp"
              type="text"
              inputMode="numeric"
              className="qs-input"
              value={empId}
              onChange={(e) => setEmpId(e.target.value.replace(/\D/g, "").slice(0, 6))}
              placeholder={rCopy.empIdPlaceholder}
              required
            />
          </div>

          <div className="qs-field">
            <label className="qs-label" htmlFor="qs-admin-key">
              {rCopy.adminKeyLabel}
            </label>
            <input
              id="qs-admin-key"
              type="password"
              autoComplete="off"
              className="qs-input"
              value={adminKey}
              onChange={(e) => setAdminKey(e.target.value)}
              placeholder={rCopy.adminKeyPlaceholder}
              required
            />
          </div>

          <button type="submit" className="qs-btn qs-btn-primary" disabled={loading}>
            <Lock size={16} />
            <span>{loading ? rCopy.unlocking : rCopy.unlockBtn}</span>
          </button>
        </form>
      </section>
    );
  }

  const total = data.total_submissions || 0;
  const topMeanItem = [...(data.b_priority_ranking || [])].sort((a, b) => b.mean - a.mean)[0];
  const topVoteItem = [...(data.b_priority_ranking || [])].sort((a, b) => b.top3_count - a.top3_count)[0];

  const tallySpecs = [
    { key: "A1", title: `A1 · ${copy.partA.A1}` },
    { key: "A3", title: `A3 · ${copy.partA.A3}` },
    { key: "A4_sources", title: `A4 · ${copy.partA.A4SourcesSub}` },
    { key: "A8", title: `A8 · ${copy.partA.A8}` },
    { key: "C1", title: `C1 · ${copy.partC.C1}` },
    { key: "C2", title: `C2 · ${copy.partC.C2}` },
    { key: "C3", title: `C3 · ${copy.partC.C3}` },
    { key: "C4", title: `C4 · ${copy.partC.C4}` },
    { key: "C6", title: `C6 · ${copy.partC.C6}` },
    { key: "C7", title: `C7 · ${copy.partC.C7}` },
  ];

  return (
    <div>
      <div className="qs-card" style={{ padding: "14px 18px" }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
          <div style={{ fontSize: "0.88rem" }}>
            <ShieldCheck size={16} style={{ verticalAlign: "text-bottom", color: "var(--qs-success)", marginRight: 6 }} />
            <strong>{data.viewer?.employee_name}</strong> ({data.viewer?.employee_id})
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <button type="button" className="qs-btn qs-btn-ghost" onClick={() => fetchResults(empId, adminKey)}>
              <RefreshCw size={14} />
              <span>{rCopy.refreshBtn}</span>
            </button>
            <button type="button" className="qs-btn qs-btn-ghost" onClick={() => handleDownload("csv")} disabled={!total}>
              <Download size={14} />
              <span>{rCopy.exportCsvBtn}</span>
            </button>
            <button type="button" className="qs-btn qs-btn-ghost" onClick={() => handleDownload("markdown")} disabled={!total}>
              <Download size={14} />
              <span>{rCopy.exportMdBtn}</span>
            </button>
            <button type="button" className="qs-btn qs-btn-ghost" onClick={() => handleDownload("json")} disabled={!total}>
              <Download size={14} />
              <span>{rCopy.exportJsonBtn}</span>
            </button>
            <button type="button" className="qs-btn qs-btn-ghost" onClick={() => window.print()}>
              <Printer size={14} />
              <span>{rCopy.printBtn}</span>
            </button>
            <button type="button" className="qs-btn qs-btn-ghost" onClick={handleLock}>
              <Lock size={14} />
              <span>{rCopy.logoutBtn}</span>
            </button>
          </div>
        </div>
      </div>

      {actionError && (
        <div className="qs-error-banner" role="alert">
          {actionError}
        </div>
      )}

      {total === 0 ? (
        <section className="qs-card">
          <p style={{ margin: 0 }}>{rCopy.emptyState}</p>
        </section>
      ) : (
        <>
          <div className="qs-kpi-grid">
            <div className="qs-kpi-tile">
              <span>{rCopy.kpiTotal}</span>
              <strong>{total}</strong>
              <small>
                {data.latest_submitted_at
                  ? new Date(data.latest_submitted_at).toLocaleDateString(language === "ja" ? "ja-JP" : "vi-VN")
                  : ""}
              </small>
            </div>
            <div className="qs-kpi-tile">
              <span>{rCopy.kpiLangSplit}</span>
              <strong>
                JA {data.by_language?.ja || 0} · VI {data.by_language?.vi || 0}
              </strong>
              <small>Bilingual QA</small>
            </div>
            <div className="qs-kpi-tile">
              <span>{rCopy.kpiTopNeed}</span>
              <strong>{topMeanItem ? `${topMeanItem.code} (${topMeanItem.mean}/5)` : "—"}</strong>
              <small>{topMeanItem ? copy.bItems[topMeanItem.code]?.slice(0, 42) + "…" : ""}</small>
            </div>
            <div className="qs-kpi-tile">
              <span>{rCopy.kpiTopVote}</span>
              <strong>{topVoteItem ? `${topVoteItem.code} (${topVoteItem.top3_count}/${total})` : "—"}</strong>
              <small>{topVoteItem ? `${topVoteItem.top3_pct}% Top 3` : ""}</small>
            </div>
          </div>

          <section className="qs-card">
            <div className="qs-card-header">
              <h2>{rCopy.directionTitle}</h2>
            </div>
            <div className="qs-direction-grid">
              <div className="qs-direction-box">
                <h3>{rCopy.quickWinsTitle}</h3>
                <p>{rCopy.quickWinsDesc}</p>
                <ul>
                  {(data.direction_recommendations?.quick_wins || []).map((code) => (
                    <li key={code}>
                      <strong>{code}:</strong> {copy.bItems[code]}
                    </li>
                  ))}
                </ul>
              </div>
              <div className="qs-direction-box">
                <h3>{rCopy.strategicTitle}</h3>
                <p>{rCopy.strategicDesc}</p>
                <ul>
                  {(data.direction_recommendations?.strategic_next || []).map((code) => (
                    <li key={code}>
                      <strong>{code}:</strong> {copy.bItems[code]}
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          </section>

          <section className="qs-card">
            <div className="qs-card-header">
              <h2>{rCopy.rankingTitle}</h2>
            </div>
            <div className="qs-table-wrap">
              <table className="qs-ranking-table">
                <thead>
                  <tr>
                    <th>{rCopy.colRank}</th>
                    <th>{rCopy.colItem}</th>
                    <th>{rCopy.colMean}</th>
                    <th>{rCopy.colHighNeed}</th>
                    <th>{rCopy.colTop3}</th>
                    <th>{rCopy.colReadiness}</th>
                  </tr>
                </thead>
                <tbody>
                  {(data.b_priority_ranking || []).map((item, index) => (
                    <tr key={item.code}>
                      <td>
                        <strong>#{index + 1}</strong>
                      </td>
                      <td>
                        <span className="qs-qcode" style={{ marginRight: 7 }}>
                          {item.code}
                        </span>
                        {copy.bItems[item.code]}
                      </td>
                      <td style={{ whiteSpace: "nowrap" }}>
                        <strong>{item.mean.toFixed(2)}</strong>
                        <span className="qs-meter" aria-hidden="true">
                          <i style={{ width: `${Math.round((item.mean / 5) * 100)}%` }} />
                        </span>
                      </td>
                      <td>{item.high_need_pct}%</td>
                      <td>
                        <strong>
                          {item.top3_count}/{total}
                        </strong>{" "}
                        ({item.top3_pct}%)
                      </td>
                      <td>
                        <span className={`qs-pill qs-pill-${item.readiness}`}>
                          {rCopy.readinessLabels[item.readiness]}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="qs-card">
            <div className="qs-card-header">
              <h2>{rCopy.talliesTitle}</h2>
            </div>
            <div className="qs-tally-grid">
              {tallySpecs.map((spec) => {
                const rows = data.option_tallies?.[spec.key] || [];
                const others = data.other_entries?.[spec.key] || [];
                return (
                  <div className="qs-tally-box" key={spec.key}>
                    <h3>{spec.title}</h3>
                    {rows.map((row) => (
                      <div className="qs-bar-row" key={row.code}>
                        <div className="qs-bar-meta">
                          <span>{language === "ja" ? row.label_ja : row.label_vi}</span>
                          <strong>
                            {row.count}/{total} ({row.pct}%)
                          </strong>
                        </div>
                        <div className="qs-bar-track">
                          <i style={{ width: `${row.pct}%` }} />
                        </div>
                      </div>
                    ))}
                    {others.length > 0 && (
                      <div style={{ marginTop: 8, fontSize: "0.8rem", color: "var(--qs-muted)" }}>
                        {others.map((o) => (
                          <div key={o.submission_id}>
                            • <strong>{o.respondent_name}:</strong> {o.text}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </section>

          <section className="qs-card">
            <div className="qs-card-header">
              <h2>{rCopy.openAnswersTitle}</h2>
            </div>
            {openQuestionTopics.map(
              (topic) =>
                topic.entries.length > 0 && (
                  <div className="qs-open-topic" key={topic.key}>
                    <div className="qs-question-head">
                      <span className="qs-qcode">{topic.code}</span>
                      <h3 className="qs-qtitle">{topic.title}</h3>
                    </div>
                    {topic.entries.map((entry) => (
                      <div className="qs-open-item" key={entry.id}>
                        <div className="qs-open-meta">
                          {entry.name} · {entry.role} · [{entry.lang}]
                        </div>
                        <div>{entry.text}</div>
                      </div>
                    ))}
                  </div>
                ),
            )}
          </section>

          <section className="qs-card">
            <div className="qs-card-header">
              <h2>{rCopy.submissionsTitle}</h2>
            </div>
            {(data.submissions || []).map((sub) => (
              <details className="qs-sub-details" key={sub.id}>
                <summary>
                  {sub.respondent_name} ({copy.respondent.roles[sub.respondent_role] || sub.respondent_role})
                  {sub.respondent_area ? ` · ${sub.respondent_area}` : ""} · [{sub.ui_language.toUpperCase()}] ·{" "}
                  {new Date(sub.submitted_at).toLocaleString(language === "ja" ? "ja-JP" : "vi-VN")}
                </summary>
                <div style={{ marginTop: 12, fontSize: "0.86rem" }}>
                  <p style={{ margin: "0 0 6px" }}>
                    <strong>Top 3:</strong> {(sub.answers?.B_top3 || []).join(", ")}
                  </p>
                  <p style={{ margin: "0 0 10px" }}>
                    <strong>B1–B10:</strong>{" "}
                    {B_CODES.map((c) => `${c}=${sub.answers?.B_ratings?.[c] ?? "-"}`).join(" · ")}
                  </p>
                  <label className="qs-sublabel" style={{ display: "block" }}>
                    {rCopy.adminNoteLabel}
                  </label>
                  <textarea
                    className="qs-textarea"
                    value={noteDrafts[sub.id] ?? ""}
                    onChange={(e) =>
                      setNoteDrafts((prev) => ({ ...prev, [sub.id]: e.target.value }))
                    }
                    placeholder={rCopy.adminNotePlaceholder}
                  />
                  <div style={{ marginTop: 8, display: "flex", alignItems: "center", gap: 10 }}>
                    <button
                      type="button"
                      className="qs-btn qs-btn-ghost"
                      onClick={() => handleSaveNote(sub.id)}
                    >
                      <Save size={14} />
                      <span>{rCopy.saveNoteBtn}</span>
                    </button>
                    {savedNoteId === sub.id && (
                      <span style={{ color: "var(--qs-success)", fontWeight: 700, fontSize: "0.82rem" }}>
                        ✓ {rCopy.noteSaved}
                      </span>
                    )}
                  </div>
                </div>
              </details>
            ))}
          </section>
        </>
      )}
    </div>
  );
}
