// Pure helpers for Chat attachments (documents / images) and message metadata.
export const DOC_EXTENSIONS = [".pdf", ".docx", ".xlsx", ".pptx", ".txt", ".md", ".csv"];
export const IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp", ".gif"];
export const MAX_ATTACHMENTS = 5;
export const DEFAULT_MAX_MB = 10;
export const ATTACHMENTS_ENDPOINT = "/chat/attachments";

export function fileExtension(name) {
  const match = /\.[^./\\]+$/.exec(String(name || ""));
  return match ? match[0].toLowerCase() : "";
}

export function acceptAttr({ vision = false } = {}) {
  return [...DOC_EXTENSIONS, ...(vision ? IMAGE_EXTENSIONS : [])].join(",");
}

export function validateFile(file, { vision = false, maxMb = DEFAULT_MAX_MB, existing = 0 } = {}) {
  const extension = fileExtension(file?.name);
  const isImage = IMAGE_EXTENSIONS.includes(extension);
  if (!DOC_EXTENSIONS.includes(extension) && !isImage) return { ok: false, code: "CHAT_FILE_UNSUPPORTED" };
  if (isImage && !vision) return { ok: false, code: "CHAT_VISION_DISABLED" };
  if (!file.size) return { ok: false, code: "CHAT_FILE_EMPTY" };
  if (file.size > maxMb * 1024 * 1024) return { ok: false, code: "CHAT_FILE_TOO_LARGE" };
  if (existing >= MAX_ATTACHMENTS) return { ok: false, code: "CHAT_TOO_MANY_FILES" };
  return { ok: true, kind: isImage ? "image" : "document" };
}

export async function uploadChatAttachment(file, employeeId, fetchImpl = fetch, signal) {
  const form = new FormData();
  form.append("employee_id", employeeId);
  form.append("file", file, file.name);
  const response = await fetchImpl(ATTACHMENTS_ENDPOINT, { method: "POST", body: form, signal });
  if (!response.ok) {
    let message = `HTTP ${response.status}`;
    let code = "";
    try {
      const body = await response.json();
      const detail = body.detail && typeof body.detail === "object" ? body.detail : body;
      message = detail.message || detail.detail || message;
      code = detail.code || "";
    } catch {
      // Non-JSON error bodies keep the generic message.
    }
    const error = new Error(message);
    error.status = response.status;
    error.code = code;
    throw error;
  }
  return response.json();
}

export async function deleteChatAttachment(id, employeeId, fetchImpl = fetch) {
  try {
    const url = `${ATTACHMENTS_ENDPOINT}/${encodeURIComponent(id)}?employee_id=${encodeURIComponent(employeeId)}`;
    const response = await fetchImpl(url, { method: "DELETE" });
    return Boolean(response?.ok);
  } catch {
    return false;
  }
}

// Files stay in context for the whole thread: collect the latest few unique
// ids from earlier user messages, skipping those the server reported expired.
export function activeAttachmentIds(messages, max = MAX_ATTACHMENTS) {
  const seen = new Map();
  for (const message of messages || []) {
    if (message?.role !== "user") continue;
    for (const item of message.attachments || []) {
      if (!item?.id || item.expired) continue;
      seen.delete(item.id);
      seen.set(item.id, true);
    }
  }
  return [...seen.keys()].slice(-max);
}

// Every server-side copy this tab still references (for best-effort cleanup).
export function collectAttachmentIds(threads, pendingItems) {
  const ids = new Set();
  for (const thread of threads || []) {
    for (const message of thread?.messages || []) {
      if (message?.role !== "user") continue;
      for (const item of message.attachments || []) {
        if (item?.id && !item.expired) ids.add(item.id);
      }
    }
  }
  for (const item of pendingItems || []) {
    if (item?.status === "ready" && item.id) ids.add(item.id);
  }
  return [...ids];
}

export function markAttachmentsExpired(messages, ids) {
  const missing = ids ? new Set(ids) : null;
  return (messages || []).map((message) =>
    message?.role === "user" && message.attachments?.length
      ? {
          ...message,
          attachments: message.attachments.map((item) =>
            !missing || missing.has(item.id) ? { ...item, expired: true } : item),
        }
      : message,
  );
}

const FILE_COPY = {
  vi: {
    CHAT_FILE_UNSUPPORTED: "Định dạng chưa được hỗ trợ (dùng PDF, Word, Excel, PowerPoint, TXT, CSV hoặc ảnh).",
    CHAT_FILE_TOO_LARGE: "Tệp quá lớn (tối đa {mb} MB).",
    CHAT_FILE_EMPTY: "Tệp trống.",
    CHAT_FILE_NO_TEXT: "Không tìm thấy chữ trong tệp (PDF dạng ảnh quét chưa được hỗ trợ).",
    CHAT_FILE_UNREADABLE: "Không đọc được tệp (hỏng, có mật khẩu hoặc quá phức tạp).",
    CHAT_VISION_DISABLED: "Chưa bật đọc hình ảnh trên máy chủ này.",
    CHAT_TOO_MANY_FILES: "Tối đa 5 tệp cho mỗi cuộc trò chuyện.",
    busy: "Máy chủ đang bận, vui lòng thử lại sau ít giây.",
    network: "Không kết nối được máy chủ để tải tệp lên.",
  },
  ja: {
    CHAT_FILE_UNSUPPORTED: "未対応の形式です（PDF・Word・Excel・PowerPoint・TXT・CSV・画像）。",
    CHAT_FILE_TOO_LARGE: "ファイルが大きすぎます（最大 {mb} MB）。",
    CHAT_FILE_EMPTY: "空のファイルです。",
    CHAT_FILE_NO_TEXT: "文字が見つかりません（スキャンPDFは未対応です）。",
    CHAT_FILE_UNREADABLE: "ファイルを読み取れません（破損・パスワード付き・複雑すぎる）。",
    CHAT_VISION_DISABLED: "このサーバーでは画像の読み取りが無効です。",
    CHAT_TOO_MANY_FILES: "1つの会話に添付できるのは5件までです。",
    busy: "サーバーが混み合っています。少し待ってから再度お試しください。",
    network: "ファイルをアップロードできません。",
  },
};

export function formatFileError(error, language = "vi", maxMb = DEFAULT_MAX_MB) {
  const copy = FILE_COPY[language] || FILE_COPY.vi;
  const code = String(error?.code || "");
  if (copy[code]) return copy[code].replace("{mb}", String(maxMb));
  if (Number(error?.status) === 429) return copy.busy;
  if (error instanceof TypeError || !error?.message || String(error.message).startsWith("HTTP ")) return copy.network;
  return String(error.message);
}

export function humanSize(bytes) {
  const value = Number(bytes) || 0;
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${Math.round(value / 1024)} KB`;
  return `${(value / (1024 * 1024)).toFixed(1)} MB`;
}

export function sourceHost(url) {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return "";
  }
}

// Short, honest notes shown under an answer about what the model really saw.
export function describeMeta(meta, language = "vi") {
  const ja = language === "ja";
  const lines = [];
  for (const item of meta?.attachments || []) {
    if (item.used < item.total) {
      lines.push(
        ja
          ? `📎 ${item.name}: ${item.total}ブロック中 ${item.used}ブロックのみ使用（質問に関連する部分）`
          : `📎 Đã đọc ${item.used}/${item.total} đoạn liên quan nhất của ${item.name}`,
      );
    }
  }
  if (meta?.web?.skipped === "attachments") {
    lines.push(
      ja
        ? "🌐 添付ファイルがあるため、ウェブ検索は行いませんでした"
        : "🌐 Đã bỏ qua tìm web vì có tệp đính kèm",
    );
  } else if (meta?.web) {
    if (meta.web.results > 0 && meta.web.query) {
      lines.push(ja ? `🌐 検索: ${meta.web.query}` : `🌐 Đã tìm web: ${meta.web.query}`);
    } else if (!meta.web.results) {
      lines.push(
        ja
          ? "🌐 ウェブ検索の結果を取得できませんでした（回答は未確認の情報です）"
          : "🌐 Không tìm được kết quả web (câu trả lời chưa được kiểm chứng trên web)",
      );
    }
  }
  return lines;
}
