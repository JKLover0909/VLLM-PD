import { useEffect, useRef, useState } from "react";
import { shouldApplyStreamEvent } from "../query-stream.js";
import { isSessionExpired } from "../password-login.js";
import { markAttachmentsExpired } from "./chat-files.js";
import { updateMessage } from "./chat-store.js";
import { formatChatError, streamChat, streamWork } from "./chat-stream.js";

function workToolLabel(name, ja) {
  if (name?.startsWith("mms_")) return "MMS";
  if (name?.startsWith("abn_")) return "QMS";
  if (name?.startsWith("f5_")) return "5M1E";
  if (name?.startsWith("msm_")) return "MSM";
  if (name?.startsWith("spc_")) return "SPC";
  return ({ hr_directory: "HR", mes_data: "MES", wms_inventory: "WMS", web_search: "Web",
    research_docs: "Research", company_docs: ja ? "社内資料" : "Tài liệu công ty",
    factory_lot_report: ja ? "ロット照合" : "Báo cáo Lot",
    factory_stock_scenario: ja ? "在庫試算" : "Kịch bản tồn kho",
    chat_attachments: ja ? "添付資料" : "Tệp đính kèm", lookup_work_links: ja ? "コード照合" : "Đối chiếu mã",
  })[name] || name;
}

export function useChatStream({ beta, language, updateActive, persist, setError, onExpired }) {
  const ja = language === "ja";
  const [streaming, setStreaming] = useState(false);
  const [streamStatus, setStreamStatus] = useState("");
  const [revealId, setRevealId] = useState("");
  const abortRef = useRef(null);
  const activeTurnRef = useRef("");
  const inFlight = useRef(null);
  useEffect(() => () => {
    abortRef.current?.abort();
    abortRef.current = null;
  }, []);

  function patchMessage(threadId, messageId, patch) {
    updateActive((s) => ({
      ...s,
      threads: s.threads.map((thread) => (thread.id === threadId ? updateMessage(thread, messageId, patch) : thread)),
    }));
  }

  function resetStream() {
    setRevealId("");
    inFlight.current?.interrupt();
    inFlight.current = null;
    abortRef.current?.abort();
    abortRef.current = null;
    activeTurnRef.current = "";
    setStreaming(false);
    setStreamStatus("");
  }

  async function runStreamTurn(threadId, aiId, payload) {
    const { question, attachment_ids: attachmentIds = [] } = payload;
    const controller = new AbortController();
    inFlight.current = {
      question,
      files: attachmentIds.length > 0,
      interrupt: () => patchMessage(threadId, aiId, { status: "stopped" }),
    };
    abortRef.current = controller;
    activeTurnRef.current = aiId;
    setRevealId(aiId);
    setStreaming(true);
    setStreamStatus("");
    setError("");

    let truncated = false;
    let buffer = "";
    let frame = 0;
    const flush = () => {
      frame = 0;
      if (!buffer || abortRef.current !== controller) return;
      const chunk = buffer;
      buffer = "";
      patchMessage(threadId, aiId, (message) => ({ content: message.content + chunk }));
    };
    const flushNow = () => {
      if (frame) window.cancelAnimationFrame(frame);
      flush();
    };

    try {
      const runStream = beta ? streamWork : streamChat;
      await runStream(payload, (event) => {
        if (!shouldApplyStreamEvent({
          turnId: aiId,
          activeTurnId: activeTurnRef.current,
          controller,
          activeController: abortRef.current,
        })) return;
        if (beta && event.type === "tool" && event.status === "running") {
          const label = workToolLabel(event.name, ja);
          if (label) setStreamStatus(ja ? `${label} を検索中…` : `Đang tra cứu ${label}…`);
        }
        if (event.type === "token" && event.content) {
          buffer += event.content;
          if (!frame) frame = window.requestAnimationFrame(flush);
        } else if (event.type === "status" && typeof event.message === "string") {
          setStreamStatus(event.message);
        } else if (event.type === "done") {
          truncated = event.truncated === true;
        } else if (event.type === "meta" || event.type === "model") {
          if (typeof event.model === "string" && event.model) patchMessage(threadId, aiId, { model: event.model });
          if (event.attachments || event.web) {
            patchMessage(threadId, aiId, { info: { attachments: event.attachments, web: event.web } });
          }
        } else if (event.type === "sources" && Array.isArray(event.sources)) {
          const sources = event.sources.filter((source, index, items) =>
            source.type !== "attachment" || items.findIndex(other =>
              other.type === "attachment" && other.title === source.title) === index);
          patchMessage(threadId, aiId, { sources });
        }
      }, controller.signal);
      flushNow();
      if (abortRef.current === controller) {
        patchMessage(threadId, aiId, { status: controller.signal.aborted ? "stopped" : "done", truncated });
      }
    } catch (err) {
      flushNow();
      if (abortRef.current !== controller) return;
      if (controller.signal.aborted) {
        patchMessage(threadId, aiId, { status: "stopped" });
      } else {
        const message = formatChatError(err, language);
        patchMessage(threadId, aiId, { status: "error", error: message });
        if (err?.code === "CHAT_ATTACHMENT_EXPIRED") {
          // The server no longer has the files: stop re-sending their ids.
          updateActive((s) => ({
            ...s,
            threads: s.threads.map((thread) => (
              thread.id === threadId ? { ...thread, messages: markAttachmentsExpired(thread.messages, err.missingIds ?? attachmentIds) } : thread
            )),
          }));
        }
        setError(message);
        if (isSessionExpired(err) || err?.code === "INVALID_EMPLOYEE_ID") await onExpired?.();
      }
    } finally {
      if (abortRef.current === controller) {
        inFlight.current = null;
        abortRef.current = null;
        activeTurnRef.current = "";
        setStreaming(false);
        setStreamStatus("");
        persist();
      }
    }
  }

  return {
    streaming, streamStatus, revealId, setRevealId, inFlight, runStreamTurn, resetStream,
    stopStream: () => abortRef.current?.abort(),
  };
}
