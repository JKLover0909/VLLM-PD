function parseSseBlock(block) {
  const data = [];
  for (const line of block.split("\n")) {
    if (!line || line.startsWith(":")) continue;
    if (line.startsWith("data:")) {
      data.push(line.slice(5).replace(/^ /, ""));
    }
  }
  if (!data.length) return null;
  try {
    return JSON.parse(data.join("\n"));
  } catch {
    return null;
  }
}

function terminalError(event) {
  const error = new Error(event.message || "The request failed.");
  error.code = event.code || "";
  error.retryAfter = event.retry_after;
  return error;
}

export function shouldApplyStreamEvent({ turnId, activeTurnId, controller, activeController }) {
  return Boolean(turnId && turnId === activeTurnId && controller && controller === activeController);
}

export async function streamQuery(payload, onEvent, signal, fetchImpl = fetch, endpoint = "/query/stream", { requireTerminal = payload.mode === "qa", incompleteCode = payload.mode === "fivem1e" ? "FIVEM1E_INCOMPLETE_STREAM" : "QA_INCOMPLETE_STREAM" } = {}) {
  const response = await fetchImpl(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!response.ok) {
    let message = `HTTP ${response.status}`;
    let code = "";
    let retryAfter;
    let missingIds;
    try {
      const body = await response.json();
      const detail = body.detail && typeof body.detail === "object" ? body.detail : body;
      message = detail.message || detail.detail || message;
      code = detail.code || "";
      retryAfter = detail.retry_after;
      if (Array.isArray(detail.missing_ids)) {
        missingIds = detail.missing_ids.filter((id) => payload.attachment_ids?.includes(id));
      }
    } catch {
      // Keep the safe HTTP status message when the error body is not JSON.
    }
    const error = new Error(message);
    error.status = response.status;
    error.code = code;
    error.retryAfter = retryAfter;
    error.missingIds = missingIds;
    throw error;
  }
  if (!response.body?.getReader) {
    if (requireTerminal) throw new Error(incompleteCode);
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let terminal = false;
  let reachedEof = false;

  async function dispatch(block) {
    const event = parseSseBlock(block);
    if (!event || typeof event !== "object") return;
    if (event.type === "error") {
      terminal = true;
      throw terminalError(event);
    }
    if (event.type === "done") terminal = true;
    // Presentation pacing belongs to AnswerReveal, not the transport.
    onEvent(event);
  }

  async function consumeBlocks(final = false) {
    const blocks = buffer.split(/\n\n/);
    buffer = blocks.pop() || "";
    for (const block of blocks) await dispatch(block);
    if (final && buffer) {
      await dispatch(buffer);
      buffer = "";
    }
  }

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        reachedEof = true;
        buffer += decoder.decode();
        await consumeBlocks(true);
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      // Normalize CRLF (and lone CR) before splitting SSE event blocks.
      buffer = buffer.replace(/\r\n?/g, "\n");
      await consumeBlocks();
    }
    if (requireTerminal && !terminal) {
      throw new Error(incompleteCode);
    }
  } finally {
    if (!reachedEof) {
      try {
        await reader.cancel();
      } catch {
        // Abort/transport failure already determines the request outcome.
      }
    }
    try {
      reader.releaseLock();
    } catch {
      // A reader may already have released its lock after a stream failure.
    }
  }
}
