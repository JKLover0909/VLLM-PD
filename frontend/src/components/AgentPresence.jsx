import React from "react";

const labels = {
  vi: {
    ready: "", composing: "Bạn đang nhập câu hỏi",
    asking: "Cần bạn chọn hoặc bổ sung thông tin", working: "Đang xử lý yêu cầu",
    answering: "Đang hiển thị câu trả lời", complete: "Bạn có thể xem nguồn hoặc hỏi tiếp",
    stopped: "Đã dừng nhận câu trả lời", error: "Có vấn đề cần kiểm tra",
  },
  ja: {
    ready: "", composing: "質問を入力中です",
    asking: "選択または追加情報が必要です", working: "リクエストを処理中",
    answering: "回答を表示中", complete: "出典を確認するか、続けて質問できます",
    stopped: "回答の受信を停止しました", error: "確認が必要な問題があります",
  },
};

// Screen-reader announcement of the real request state (WCAG 4.1.3). Always
// mounted so changes are announced; visually hidden because the robot and the
// waiting bubble already show the state.
export function AgentStatus({ presence, language }) {
  const copy = labels[language] || labels.vi;
  const status = presence.detail || copy[presence.state] || "";
  return <p className="sr-only" role="status" aria-live="polite" aria-atomic="true">{status}</p>;
}
