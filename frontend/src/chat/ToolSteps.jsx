import React from "react";
import { CheckCircle2 } from "lucide-react";
import { splitToolSteps } from "./work-helpers.js";

// Work tool steps: completed lookups fold into one quiet summary, while any step
// that did not verify (not found, denied, error, partial...) stays visible.
export default function ToolSteps({ steps, scopeLabel = "", describe, summary }) {
  const { done, warnings } = splitToolSteps(steps);
  if (!done.length && !warnings.length && !scopeLabel) return null;
  return (
    <div className="chat-tool-steps">
      {(done.length > 0 || scopeLabel) && (
        <details className="chat-tool-done">
          <summary>
            <CheckCircle2 size={14} aria-hidden="true" />
            <span>{summary(done.length)}</span>
          </summary>
          <ul>
            {scopeLabel ? <li>{scopeLabel}</li> : null}
            {done.map((item, index) => <li key={`${item.name}-${index}`}>{describe(item)}</li>)}
          </ul>
        </details>
      )}
      {warnings.map((item, index) => (
        <p key={`${item.name}-${index}`} className="chat-info is-warning" role="status">
          {describe(item)}
        </p>
      ))}
    </div>
  );
}
