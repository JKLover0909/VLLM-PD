// Pure presence state mapper for the Chat surface so RoamingRobot, NeuralCore
// and LivePresencePill share the exact same state machine as Work.

export function resolveChatPresence({
  streaming = false,
  streamStatus = "",
  draft = "",
  pending = [],
  error = "",
  exportError = "",
  lastAssistant = null,
  uploadingLabel = "",
} = {}) {
  const safePending = Array.isArray(pending) ? pending : [];
  const hasUploading = safePending.some((item) => item?.status === "uploading");
  const hasReadyFile = safePending.some((item) => item?.status === "ready");
  const hasFileError = safePending.some((item) => item?.status === "error");

  if (error || exportError || hasFileError) {
    return { state: "error", detail: "" };
  }
  if (streaming) {
    const hasTokens = Boolean(lastAssistant?.content);
    return {
      state: hasTokens ? "answering" : "working",
      detail: hasTokens ? "" : String(streamStatus || ""),
    };
  }
  if (hasUploading) {
    return { state: "working", detail: String(uploadingLabel || "") };
  }
  if (String(draft || "").trim() || hasReadyFile) {
    return { state: "composing", detail: "" };
  }
  if (lastAssistant?.status === "error") {
    return { state: "error", detail: "" };
  }
  if (lastAssistant?.status === "stopped") {
    return { state: "stopped", detail: "" };
  }
  return { state: "ready", detail: "" };
}
