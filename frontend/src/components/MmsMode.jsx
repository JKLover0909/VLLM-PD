import React, { useMemo, useRef, useState, useEffect, useCallback } from "react";
import ReactMarkdown from "react-markdown";
import { Bot, Send, Square } from "lucide-react";
import AgentPresence from "./AgentPresence.jsx";
import TaskLauncher from "./TaskLauncher.jsx";
import { buildTaskGroups } from "../task-launcher.js";
import { getMessageMarkdownOptions } from "../markdown-tables";
import {
  buildMmsPayload,
  canSubmitMmsQuestion,
  formatMmsErrorMessage,
  initialMmsState,
  reduceMmsEvent,
  shouldApplyMmsEvent,
  stopMmsQuery,
  streamMmsQuery,
} from "../mms-mode.js";
import "../msm-mode.css";

const MMS_MARKDOWN_OPTIONS = getMessageMarkdownOptions({ qa: true });

const STARTER_PROMPTS = {
  vi: [
    { question: "Danh sách thiết bị cần bảo trì trong tuần này" },
    { question: "Phiếu sự cố thiết bị đang mở cần xử lý" },
    { question: "Lịch bảo trì định kỳ tháng này theo dây chuyền" },
    { question: "Tra cứu lịch sử sửa chữa và linh kiện thay thế" },
  ],
  ja: [
    { question: "今週メンテナンスが必要な設備一覧" },
    { question: "対応中の設備故障・不具合チケット" },
    { question: "今月のライン別定期メンテナンス計画" },
    { question: "修理履歴と交換部品の照会" },
  ],
};

const COPY = {
  vi: {
    emptyTitle: "Quản lý bảo trì MMS",
    emptyBody:
      "Hỏi đáp về lịch bảo trì định kỳ, phiếu sự cố thiết bị, lịch sử sửa chữa và linh kiện thay thế trong hệ thống MMS.",
    statusBanner:
      "Chế độ MMS đang chờ kết nối API backend (/mms/query/stream). Bạn vẫn có thể xem trước giao diện và mẫu câu hỏi.",
    inputLabel: "Câu hỏi về bảo trì MMS",
    placeholder: "Hỏi theo mã thiết bị, dây chuyền hoặc lịch bảo trì, ví dụ: thiết bị nào cần bảo trì tuần này?",
    send: "Gửi",
    stop: "Dừng",
    processing: "Đang xử lý",
    stopped: "Đã dừng",
    loginRequired: "Vui lòng nhập mã nhân viên ở góc trên để gửi câu hỏi.",
    nextCandidate: "Gợi ý tiếp theo:",
    infoItems: [
      "Lịch bảo trì định kỳ theo máy và dây chuyền",
      "Phiếu sự cố thiết bị đang mở",
      "Lịch sử sửa chữa và linh kiện thay thế",
      "Endpoint dự kiến: POST /mms/query/stream và POST /mms/query/stop",
    ],
  },
  ja: {
    emptyTitle: "設備保全管理 MMS",
    emptyBody:
      "MMSシステムの定期メンテナンス計画、設備故障チケット、修理履歴、交換部品を照会します。",
    statusBanner:
      "MMSモードはバックエンドAPI（/mms/query/stream）の接続待ちです。画面と質問テンプレートをプレビューできます。",
    inputLabel: "MMS保全に関する質問",
    placeholder: "設備コードやライン、保全計画について質問（例: 今週メンテナンスが必要な設備は？）",
    send: "送信",
    stop: "停止",
    processing: "処理中",
    stopped: "停止済み",
    loginRequired: "質問を送信するには上部で社員番号を入力してください。",
    nextCandidate: "次の候補:",
    infoItems: [
      "設備・ライン別の定期メンテナンス計画",
      "対応中の設備故障チケット一覧",
      "修理履歴と交換部品の照会",
      "予定エンドポイント: POST /mms/query/stream・/mms/query/stop",
    ],
  },
};

export function MmsMode({
  employeeId,
  language = "vi",
  presence,
  motion = true,
  backendReady = false,
  onTurnCountChange,
  onPreviewOpenChange,
  onStreamingChange,
  onAnsweringChange,
  onErrorChange,
}) {
  const [turns, setTurns] = useState([]);
  const [draft, setDraft] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [showFreeInput, setShowFreeInput] = useState(false);
  const [taskInfoOpen, setTaskInfoOpen] = useState(false);
  const [selectedTask, setSelectedTask] = useState(null);
  const [taskPreviewDraft, setTaskPreviewDraft] = useState("");

  const sessionIdRef = useRef("");
  if (!sessionIdRef.current) {
    sessionIdRef.current =
      typeof crypto !== "undefined" && crypto.randomUUID
        ? crypto.randomUUID()
        : `mms-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  }
  const abortRef = useRef(null);
  const activeTurnRef = useRef(null);
  const employeeRef = useRef(employeeId);
  employeeRef.current = employeeId;
  const textareaRef = useRef(null);
  const scrollRef = useRef(null);

  const t = COPY[language] || COPY.vi;
  const starterPrompts = useMemo(
    () => STARTER_PROMPTS[language] || STARTER_PROMPTS.vi,
    [language],
  );
  const taskGroups = useMemo(
    () => buildTaskGroups("mms", starterPrompts, language),
    [starterPrompts, language],
  );

  useEffect(() => {
    onTurnCountChange?.(turns.length);
  }, [turns.length, onTurnCountChange]);

  useEffect(() => {
    onPreviewOpenChange?.(Boolean(selectedTask));
  }, [selectedTask, onPreviewOpenChange]);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [turns]);

  const cancelActiveStream = useCallback(() => {
    const turnId = activeTurnRef.current;
    const controller = abortRef.current;
    if (turnId && controller) {
      setTurns((prev) =>
        prev.map((turn) => (turn.id === turnId ? reduceMmsEvent(turn, { type: "stopped" }) : turn)),
      );
      activeTurnRef.current = null;
      abortRef.current = null;
      controller.abort();
      void stopMmsQuery({ sessionId: sessionIdRef.current, employeeId });
    }
    setStreaming(false);
    onStreamingChange?.(false);
    onAnsweringChange?.(false);
  }, [employeeId, onAnsweringChange, onStreamingChange]);

  useEffect(
    () => () => {
      const controller = abortRef.current;
      if (!controller) return;
      activeTurnRef.current = null;
      abortRef.current = null;
      controller.abort();
      void stopMmsQuery({ sessionId: sessionIdRef.current, employeeId: employeeRef.current });
      onStreamingChange?.(false);
      onAnsweringChange?.(false);
    },
    [],
  );

  const submitQuestion = useCallback(
    async (rawQuestion) => {
      const q = String(rawQuestion || "").trim();
      if (!canSubmitMmsQuestion({ question: q, employeeId }) || streaming) return;

      cancelActiveStream();

      const newTurn = {
        id: `turn-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        question: q,
        answer: "",
        meta: "",
        pills: [],
        error: null,
        done: false,
        stopped: false,
      };
      activeTurnRef.current = newTurn.id;
      onErrorChange?.("");
      onAnsweringChange?.(false);

      setTurns((prev) => [...prev, newTurn]);
      setDraft("");
      setSelectedTask(null);
      setTaskPreviewDraft("");
      setShowFreeInput(false);
      setStreaming(true);
      onStreamingChange?.(true);

      const controller = new AbortController();
      abortRef.current = controller;

      let currentState = initialMmsState();

      const onEvent = (event) => {
        if (
          !shouldApplyMmsEvent({
            turnId: newTurn.id,
            activeTurnId: activeTurnRef.current,
            controller,
            activeController: abortRef.current,
          })
        ) {
          return;
        }
        const previousAnswer = currentState.answer;
        const next = reduceMmsEvent(currentState, event);
        currentState = next;
        if (event?.type === "token" && event.content && !previousAnswer) onAnsweringChange?.(true);
        if (event?.type === "error") onErrorChange?.(event.code || "MMS_ERROR");
        setTurns((prev) =>
          prev.map((turn) =>
            turn.id === newTurn.id
              ? {
                  ...turn,
                  answer: next.answer,
                  meta: next.meta,
                  pills: next.pills,
                  error: next.error,
                  done: next.done,
                  stopped: next.stopped,
                }
              : turn,
          ),
        );
      };

      try {
        const payload = buildMmsPayload({
          sessionId: sessionIdRef.current,
          question: q,
          employeeId,
        });
        await streamMmsQuery(payload, onEvent, controller.signal);
      } catch (err) {
        if (
          err.name !== "AbortError" &&
          shouldApplyMmsEvent({
            turnId: newTurn.id,
            activeTurnId: activeTurnRef.current,
            controller,
            activeController: abortRef.current,
          })
        ) {
          const message = formatMmsErrorMessage(err, language);
          onErrorChange?.(err.code || String(err.status || "ERROR"));
          setTurns((prev) =>
            prev.map((turn) =>
              turn.id === newTurn.id
                ? { ...turn, error: { code: err.code || String(err.status || "ERROR"), message }, done: true }
                : turn,
            ),
          );
        }
      } finally {
        if (activeTurnRef.current === newTurn.id && abortRef.current === controller) {
          setStreaming(false);
          onStreamingChange?.(false);
          onAnsweringChange?.(false);
          activeTurnRef.current = null;
          abortRef.current = null;
        }
      }
    },
    [cancelActiveStream, employeeId, language, onAnsweringChange, onErrorChange, onStreamingChange, streaming],
  );

  const handleSubmit = (event) => {
    event.preventDefault();
    if (!canSubmitMmsQuestion({ question: draft, employeeId }) || streaming) return;
    submitQuestion(draft);
  };

  const handleKeyDown = (event) => {
    if (event.nativeEvent?.isComposing || event.keyCode === 229) return;
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (!canSubmitMmsQuestion({ question: draft, employeeId }) || streaming) return;
      submitQuestion(draft);
    }
  };

  const isComposerOpen = turns.length > 0 || showFreeInput;

  return (
    <div className="msm-mode" lang={language === "ja" ? "ja" : "vi"} aria-label={t.emptyTitle}>
      {!backendReady ? (
        <div className="wms-health-banner disabled" role="status">
          {t.statusBanner}
        </div>
      ) : null}

      <div className="msm-scroll conversation-scroll" ref={scrollRef}>
        {turns.length === 0 ? (
          <div className="empty-conversation">
            <div className="empty-copy">
              <AgentPresence presence={presence} mode="mms" language={language} motion={motion} />
            </div>
            <TaskLauncher
              mode="mms"
              language={language}
              groups={taskGroups}
              selectedTask={selectedTask}
              previewQuestion={taskPreviewDraft}
              onPreviewChange={setTaskPreviewDraft}
              onSelect={(task) => {
                setSelectedTask(task);
                setTaskPreviewDraft(task.question);
              }}
              onRun={(task, edited) => {
                const q = typeof edited === "string" && edited.trim() ? edited.trim() : task?.question || task;
                if (!q) return;
                setSelectedTask(null);
                setTaskPreviewDraft("");
                submitQuestion(q);
              }}
              onBack={() => {
                setSelectedTask(null);
                setTaskPreviewDraft("");
              }}
              onFreeInput={() => {
                setSelectedTask(null);
                setShowFreeInput(true);
                setTimeout(() => textareaRef.current?.focus(), 50);
              }}
              onBackToTasks={() => {
                setShowFreeInput(false);
              }}
              showFreeInput={showFreeInput}
              onToggleInfo={() => setTaskInfoOpen((o) => !o)}
              showInfo={taskInfoOpen}
              modeDescription={t.emptyBody}
              infoItems={t.infoItems}
            />
          </div>
        ) : null}

        {turns.map((turn, index) => (
          <div className="msm-turn" key={turn.id}>
            <article className="message user">
              <div className="message-avatar">U</div>
              <div className="message-content">{turn.question}</div>
            </article>
            <article className="message assistant" data-latest={index === turns.length - 1 ? "true" : undefined}>
              <div className="message-avatar">
                <Bot size={18} />
              </div>
              <div className="message-content">
                {turn.answer ? (
                  <ReactMarkdown {...MMS_MARKDOWN_OPTIONS}>{turn.answer}</ReactMarkdown>
                ) : null}
                {!turn.done && !turn.error ? (
                  <div className="msm-progress" role="status">
                    {turn.meta || t.processing}
                  </div>
                ) : null}
                {turn.stopped ? (
                  <p className="msm-progress" role="status">
                    {t.stopped}
                  </p>
                ) : null}
                {turn.error ? (
                  <p className="msm-error" role="alert">
                    {turn.error.message}
                  </p>
                ) : null}
                {Array.isArray(turn.pills) && turn.pills.length > 0 ? (
                  <div className="msm-pills" role="group" aria-label={t.nextCandidate}>
                    <p className="msm-pills-label">
                      <span>{t.nextCandidate}</span>
                    </p>
                    <div className="msm-pills-list">
                      {turn.pills.map((pill, idx) => (
                        <button
                          key={`${turn.id}-pill-${idx}`}
                          type="button"
                          className="msm-pill"
                          onClick={() => submitQuestion(pill)}
                          disabled={streaming}
                        >
                          {pill}
                        </button>
                      ))}
                    </div>
                  </div>
                ) : null}
              </div>
            </article>
          </div>
        ))}
      </div>

      {isComposerOpen ? (
        <form className="composer" onSubmit={handleSubmit}>
          <textarea
            ref={textareaRef}
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={handleKeyDown}
            aria-label={t.inputLabel}
            placeholder={t.placeholder}
            rows={2}
            disabled={streaming || !employeeId}
          />
          <div className="composer-footer">
            <div className="composer-context" />
            <div className="composer-actions">
              <button
                className={streaming ? "send-button stopping" : "send-button"}
                type={streaming ? "button" : "submit"}
                title={streaming ? t.stop : t.send}
                onClick={streaming ? cancelActiveStream : undefined}
                disabled={streaming ? false : !draft.trim() || !employeeId}
              >
                {streaming ? (
                  <Square size={16} fill="currentColor" />
                ) : (
                  <Send size={18} />
                )}
              </button>
            </div>
          </div>
        </form>
      ) : null}

      {!employeeId && isComposerOpen ? (
        <p className="msm-hint" role="status">
          {t.loginRequired}
        </p>
      ) : null}
    </div>
  );
}

export default MmsMode;
