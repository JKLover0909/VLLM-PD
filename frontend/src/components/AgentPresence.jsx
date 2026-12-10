import React, { useEffect, useState } from "react";
import { ClipboardList, Pause, Play, X } from "lucide-react";
import { qaSurveyHref, shouldShowRobotSurveyInvite } from "../qa-survey-route.js";
import NeuralCore from "./NeuralCore.jsx";
import { deriveLiveHeartbeat } from "../live-telemetry.js";
import { formatElapsed } from "../intro.js";

const labels = {
  vi: {
    headline: "Bạn muốn làm gì?", ready: "", composing: "Bạn đang nhập câu hỏi",
    asking: "Cần bạn chọn hoặc bổ sung thông tin", working: "Đang xử lý yêu cầu",
    answering: "Đang hiển thị câu trả lời", complete: "Bạn có thể xem nguồn hoặc hỏi tiếp",
    stopped: "Đã dừng nhận câu trả lời", error: "Có vấn đề cần kiểm tra",
    motion: "Chuyển động robot", motionOn: "Tắt chuyển động robot", motionOff: "Bật chuyển động robot",
  },
  ja: {
    headline: "何をしますか？", ready: "", composing: "質問を入力中です",
    asking: "選択または追加情報が必要です", working: "リクエストを処理中",
    answering: "回答を表示中", complete: "出典を確認するか、続けて質問できます",
    stopped: "回答の受信を停止しました", error: "確認が必要な問題があります",
    motion: "ロボットの動き", motionOn: "ロボットの動きをオフ", motionOff: "ロボットの動きをオン",
  },
};

// Welcome stage (Act 2 of the first 8s and ongoing idle/composing dock):
// renders a living 3D Neural Core + orbital dock for RoamingRobot + headline.
export default function AgentPresence({ presence, mode, language, motion = true }) {
  const copy = labels[language] || labels.vi;
  const safePresence = presence || { state: "ready", detail: "" };
  const statusHint = safePresence.detail || copy[safePresence.state] || "";
  const [dismissed, setDismissed] = useState(() => {
    try { return sessionStorage.getItem("qa-survey-invite-hidden") === "1"; }
    catch { return false; }
  });
  function hideInvite() {
    setDismissed(true);
    try { sessionStorage.setItem("qa-survey-invite-hidden", "1"); } catch { /* Tab storage unavailable. */ }
  }
  const ja = language === "ja";
  return (
    <div className={`agent-presence stage agent-mode-${mode}`} data-state={safePresence.state}>
      <div className="agent-stage-visual" data-robot-anchor="home" aria-hidden="true">
        <NeuralCore kind="dock" state={safePresence.state} motion={motion} />
        <span className="agent-orbit" />
      </div>
      <div className="agent-presence-copy">
        <h1 className="agent-headline">{copy.headline}</h1>
        <p className="agent-presence-label">{statusHint}</p>
      </div>
      {shouldShowRobotSurveyInvite({ state: safePresence.state, dismissed }) && (
        <div className="qa-welcome-invite">
          <span>{ja ? "QA業務で、AIにまず何を手伝ってほしいですか？" : "Trong công việc QA, bạn muốn AI hỗ trợ việc gì trước?"}</span>
          <a href={qaSurveyHref(language)}><ClipboardList size={16} aria-hidden="true" />{ja ? "QAアンケートに回答" : "Làm khảo sát QA"}</a>
          <button type="button" onClick={hideInvite} aria-label={ja ? "案内を閉じる" : "Ẩn lời mời"}><X size={15} aria-hidden="true" /></button>
        </div>
      )}
    </div>
  );
}

// Header live heartbeat pill: reflects genuine connection & agent activity
// every second without causing layout shift or fake progress claims.
export function LivePresencePill({
  health = "checking",
  presence = { state: "ready", detail: "" },
  language = "vi",
  motion = true,
}) {
  const beat = deriveLiveHeartbeat({
    health,
    state: presence?.state || "ready",
    detail: presence?.detail || "",
    language,
  });
  const isTimedWork = beat.tone === "working" || beat.tone === "answering";
  const [elapsedMs, setElapsedMs] = useState(0);

  useEffect(() => {
    if (!isTimedWork) {
      setElapsedMs(0);
      return undefined;
    }
    const start = Date.now();
    setElapsedMs(0);
    const id = window.setInterval(() => setElapsedMs(Date.now() - start), 1000);
    return () => window.clearInterval(id);
  }, [isTimedWork]);

  const title = beat.detail ? `${beat.label} — ${beat.detail}` : beat.label;

  return (
    <div
      className={`live-presence-pill tone-${beat.tone}`}
      data-active={String(beat.active)}
      data-motion={String(motion)}
      title={title}
      aria-hidden="true"
    >
      <span className="live-presence-dot" />
      <span className="live-presence-label">{beat.label}</span>
      {beat.active && (
        <span className="live-presence-bars">
          <i />
          <i />
          <i />
        </span>
      )}
      {isTimedWork && (
        <span className="live-presence-timer">{formatElapsed(elapsedMs, language)}</span>
      )}
    </div>
  );
}

// Screen-reader announcement of the real request state (WCAG 4.1.3). Always
// mounted so changes are announced; visually hidden because the robot and the
// waiting bubble already show the state.
export function AgentStatus({ presence, language }) {
  const copy = labels[language] || labels.vi;
  const status = presence.detail || copy[presence.state] || "";
  return <p className="sr-only" role="status" aria-live="polite" aria-atomic="true">{status}</p>;
}

// Header button: fixed accessible name, state carried by aria-pressed.
export function MotionToggle({ motion, onMotionChange, language }) {
  const copy = labels[language] || labels.vi;
  const MotionIcon = motion ? Pause : Play;
  return (
    <button
      type="button"
      className="icon-button header-tool agent-motion-toggle"
      aria-pressed={motion}
      aria-label={copy.motion}
      title={motion ? copy.motionOn : copy.motionOff}
      onClick={() => onMotionChange(!motion)}
    >
      <MotionIcon size={17} aria-hidden="true" />
    </button>
  );
}
