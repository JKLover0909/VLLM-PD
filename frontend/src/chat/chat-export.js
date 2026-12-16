// Export a Chat answer to Word/Excel/PDF/PowerPoint through the server.
export const EXPORT_ENDPOINT = "/chat/export";

const SEPARATOR = /^\s*\|?\s*:?-{1,}:?\s*(\|\s*:?-{1,}:?\s*)+\|?\s*$|^\s*\|\s*:?-{1,}:?\s*\|\s*$/;

// Same rule as the server: a header line followed by a separator row.
export function hasMarkdownTable(markdown) {
  const lines = String(markdown || "").split(/\r?\n/);
  for (let i = 0; i + 1 < lines.length; i += 1) {
    if (lines[i].includes("|") && lines[i + 1].includes("|") && SEPARATOR.test(lines[i + 1])) return true;
  }
  return false;
}

export function parseFilename(header, format) {
  const fallback = `meibook-chat.${format}`;
  const value = String(header || "");
  const encoded = /filename\*\s*=\s*UTF-8''([^;]+)/i.exec(value);
  let name = "";
  if (encoded) {
    try {
      name = decodeURIComponent(encoded[1].trim());
    } catch {
      name = "";
    }
  }
  if (!name) {
    const quoted = /filename\s*=\s*"([^"]+)"/i.exec(value) || /filename\s*=\s*([^;\s]+)/i.exec(value);
    name = quoted ? quoted[1] : "";
  }
  name = name.replace(/[\\/]+/g, "-").replace(/\.\.+/g, ".").trim();
  return name || fallback;
}

export async function exportAnswer({ format, content, title = "", employeeId }, fetchImpl = fetch) {
  const response = await fetchImpl(EXPORT_ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ employee_id: employeeId, format, content, title }),
  });
  if (!response.ok) {
    let message = `HTTP ${response.status}`;
    let code = "";
    try {
      const body = await response.json();
      const detail = body.detail && typeof body.detail === "object" ? body.detail : body;
      message = detail.message || detail.detail || message;
      code = detail.code || "";
    } catch {
      // Non-JSON error body: keep the generic message.
    }
    const error = new Error(message);
    error.status = response.status;
    error.code = code;
    throw error;
  }
  const blob = await response.blob();
  return { blob, filename: parseFilename(response.headers?.get?.("content-disposition"), format) };
}

// Browser-only: hand the blob to the user as a download.
export function saveBlob(blob, filename, doc = document, urlApi = URL) {
  const url = urlApi.createObjectURL(blob);
  const link = doc.createElement("a");
  link.href = url;
  link.download = filename;
  link.rel = "noopener";
  doc.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => urlApi.revokeObjectURL(url), 10_000);
}

const COPY = {
  vi: {
    disabled: "Xuất tệp chưa được bật trên máy chủ này.",
    empty: "Không có nội dung để xuất.",
    busy: "Bạn xuất tệp quá nhanh. Vui lòng thử lại sau ít giây.",
    failed: "Không tạo được tệp. Vui lòng thử lại.",
    network: "Không kết nối được máy chủ để xuất tệp.",
  },
  ja: {
    disabled: "このサーバーではエクスポートが無効です。",
    empty: "エクスポートする内容がありません。",
    busy: "エクスポートが速すぎます。少し待ってから再度お試しください。",
    failed: "ファイルを作成できませんでした。再度お試しください。",
    network: "サーバーに接続できません。",
  },
};

export function formatExportError(error, language = "vi") {
  const copy = COPY[language] || COPY.vi;
  const code = String(error?.code || "");
  if (code === "CHAT_EXPORT_DISABLED") return copy.disabled;
  if (code === "CHAT_EXPORT_EMPTY") return copy.empty;
  if (Number(error?.status) === 429) return copy.busy;
  if (error instanceof TypeError || !error?.status) return copy.network;
  return copy.failed;
}
