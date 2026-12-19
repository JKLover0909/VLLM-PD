import React, { useLayoutEffect, useRef, useState } from 'react';
import { revealHeight } from './answer-reveal.js';

// Only clip the presentation. The complete Markdown, history and export data
// stay untouched even when a single SSE event contains the entire answer.
// The view itself never scrolls: onGrow lets the workspace follow the growing
// bottom until the user's prompt reaches the top edge, then stop there.
export default function AnswerReveal({ content, enabled, onGrow, language, children }) {
  const viewport = useRef(null);
  const prose = useRef(null);
  const [skipped, setSkipped] = useState(false);
  const [running, setRunning] = useState(false);
  const target = useRef(0);
  const shown = useRef(0);
  const previous = useRef(0);
  const frame = useRef(0);
  const grow = useRef(onGrow);
  grow.current = onGrow;

  useLayoutEffect(() => {
    const box = viewport.current;
    function paint(height) {
      const pending = height < target.current;
      shown.current = height;
      box.style.height = pending ? `${height}px` : "";
      box.classList.toggle("is-revealing", pending);
      if (!pending) setRunning(false);
      grow.current?.();
    }
    function tick(now) {
      const elapsed = Math.max(0, now - previous.current);
      previous.current = now;
      paint(revealHeight(shown.current, target.current, elapsed, true));
      frame.current = shown.current < target.current ? requestAnimationFrame(tick) : 0;
    }
    target.current = prose.current.offsetHeight;
    if (!enabled || skipped || document.hidden || shown.current >= target.current) {
      cancelAnimationFrame(frame.current);
      frame.current = 0;
      paint(target.current);
    } else if (!frame.current) {
      paint(revealHeight(shown.current, target.current, 0));
      if (shown.current < target.current) {
        setRunning(true);
        previous.current = performance.now();
        frame.current = requestAnimationFrame(tick);
      }
    }
  }, [content, enabled, skipped]);
  useLayoutEffect(() => () => {
    cancelAnimationFrame(frame.current);
    frame.current = 0;
  }, []);

  function finish() { setSkipped(true); }
  return <>
    <div className="answer-viewport" ref={viewport} onFocusCapture={running ? finish : undefined}>
      <div className="chat-prose" ref={prose}>{children}</div>
    </div>
    {running && <button type="button" className="answer-reveal-all" onClick={finish}>
      {language === 'ja' ? '全文を表示' : 'Hiện toàn bộ'}
    </button>}
  </>;
}
