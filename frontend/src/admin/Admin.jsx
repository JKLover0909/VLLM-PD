import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  ArrowLeft,
  Boxes,
  ClipboardList,
  Cpu,
  Download,
  Gauge,
  Languages,
  LogOut,
  Moon,
  RefreshCw,
  Settings2,
  ShieldCheck,
  Sun,
  Users,
  Wrench,
  X,
} from "lucide-react";
import "./admin.css";

const api = "/admin/api/";
const labels = {
  email: ["Email", "メール"],
  uid: ["Mã NV", "社員ID"],
  department: ["Phòng ban", "部署"],
  requests: ["Yêu cầu", "リクエスト"],
  users: ["Người dùng", "利用者"],
  tokens: ["Token", "トークン"],
  input: ["Đầu vào", "入力"],
  output: ["Đầu ra", "出力"],
  incomplete: ["Thiếu token", "不完全"],
  unknown: ["Thiếu usage", "不明"],
  started: ["Bắt đầu", "開始"],
  finished: ["Kết thúc", "終了"],
  mode: ["Chế độ", "モード"],
  model: ["Model yêu cầu", "指定モデル"],
  actual: ["Model trả về", "応答モデル"],
  status: ["Trạng thái", "状態"],
  ms: ["Thời gian", "時間"],
  avg_ms: ["Trung bình", "平均"],
  ttft_ms: ["Token đầu", "初回表示"],
  last_active: ["Lần cuối", "最終利用"],
  files: ["Tệp", "添付"],
  llm_calls: ["Lượt LLM", "LLM 回数"],
  tool_calls: ["Lượt tool", "ツール回数"],
  fallback: ["Fallback", "代替"],
  failed: ["Lỗi", "失敗"],
  error: ["Mã lỗi", "エラー"],
  calls: ["Lượt gọi", "呼出回数"],
  name: ["Công cụ", "ツール"],
  day: ["Ngày", "日付"],
  daily_requests: ["Request/ngày", "リクエスト/日"],
  daily_tokens: ["Token/ngày", "トークン/日"],
  locked: ["Khóa", "ロック"],
  at: ["Thời gian", "日時"],
  actor: ["Người sửa", "操作者"],
  action: ["Thao tác", "操作"],
  settings: ["Thiết lập", "設定"],
  source: ["Nguồn", "ソース"],
  imported_at: ["Nhập lúc", "取込日時"],
  rows: ["Dòng", "行数"],
  expires_at: ["Hết hạn", "有効期限"],
  sessions: ["Phiên", "セッション"],
  start: ["Từ ngày", "開始日"],
  end: ["Đến ngày", "終了日"],
};
const tabs = [
  ["overview", "Tổng quan", "概要", Gauge],
  ["users", "Người dùng", "利用者", Users],
  ["requests", "Lịch sử request", "履歴", ClipboardList],
  ["live", "Trực tiếp", "リアルタイム", Activity],
  ["sessions", "Phiên đăng nhập", "セッション", ShieldCheck],
  ["models", "Model & token", "モデル", Boxes],
  ["tools", "Công cụ Work", "ツール", Wrench],
  ["reports", "Báo cáo ngày", "日報", ClipboardList],
  ["health", "Hệ thống", "システム", Cpu],
  ["settings", "Quản trị", "管理", Settings2],
];
const fmt = (v) =>
  v == null
    ? "—"
    : typeof v === "number"
      ? v.toLocaleString("vi-VN")
      : String(v);
// Calendar day in Vietnam time, independent of the browser's local timezone.
const dayFormat = new Intl.DateTimeFormat("en-CA", {
  timeZone: "Asia/Ho_Chi_Minh",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
});
const dateAt = (offset = 0) =>
  dayFormat.format(new Date(Date.now() - offset * 86400000));
const asTime = (v) =>
  new Date(typeof v === "number" && v < 1e12 ? v * 1000 : v).toLocaleString(
    "vi-VN",
    { timeZone: "Asia/Ho_Chi_Minh" },
  );
const sec = (v) => (v == null ? "—" : (v / 1000).toFixed(2) + " s");
const requestCols =
  "started email mode model status ms ttft_ms tokens llm_calls tool_calls error";
const userCols =
  "email department requests chat work tokens unknown failed avg_ms last_active";
const init = {
  email: "",
  daily_requests: 0,
  daily_tokens: 0,
  locked: false,
  admin: false,
};

async function get(path, signal) {
  const r = await fetch(api + path, { cache: "no-store", signal });
  if (!r.ok) throw new Error(String(r.status));
  return r.json();
}
async function save(path, body) {
  const session = await fetch("/auth/password/session", {
    method: "POST",
    headers: { "X-Requested-With": "employee-password-auth" },
  });
  if (!session.ok) throw new Error("session");
  const r = await fetch(api + path, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-CSRF-Token": (await session.json()).csrf_token,
    },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(String(r.status));
}

export default function Admin({
  owner,
  ja,
  theme,
  onLanguage,
  onTheme,
  onLogout,
}) {
  const t = (vi, jp) => (ja ? jp : vi);
  const label = (k) => labels[k]?.[ja ? 1 : 0] || k;
  const [tab, change] = useState("overview"),
    [data, setData] = useState(null),
    [error, setError] = useState("");
  const [filters, setFilters] = useState({
    start: dateAt(6),
    end: dateAt(),
    mode: "",
    status: "",
    search: "",
  });
  const [sort, setSort] = useState("requests"),
    [page, setPage] = useState(1),
    [tick, setTick] = useState(0);
  const [detail, show] = useState(null),
    [policy, edit] = useState(init),
    [message, notify] = useState(""),
    [busy, setBusy] = useState(false);
  const dialogRef = useRef(null);
  const ThemeIcon = theme === "dark" ? Sun : Moon;
  const query = new URLSearchParams({ ...filters, page, sort }).toString();
  const refresh = () => setTick((x) => x + 1);
  const filter = (fields) => {
    setPage(1);
    setFilters((old) => ({ ...old, ...fields }));
  };
  function go(next) {
    if (next === tab) {
      refresh();
      return;
    }
    change(next);
    show(null);
    notify("");
    setPage(1);
    setData(null);
  }
  const filtered = [
    "overview",
    "requests",
    "users",
    "models",
    "tools",
  ].includes(tab);
  useEffect(() => {
    const ac = new AbortController();
    let timer;
    async function load() {
      try {
        const [main, extra] = await Promise.all([
          get(tab + (filtered ? "?" + query : ""), ac.signal),
          tab === "overview" ? get("users?" + query, ac.signal) : null,
        ]);
        if (!ac.signal.aborted) {
          setData({ ...main, top: extra?.items });
          setError("");
        }
      } catch (e) {
        if (!ac.signal.aborted) {
          setData(null);
          show(null);
          setError(e.message);
        }
      }
      if (!ac.signal.aborted && tab === "live" && !document.hidden) {
        timer = setTimeout(load, 3000);
      }
    }
    const debounce = setTimeout(load, 150);
    return () => {
      ac.abort();
      clearTimeout(debounce);
      clearTimeout(timer);
    };
  }, [tab, query, tick]);
  useEffect(() => {
    // Background tabs must not keep polling the admin API.
    const check = () => {
      if (document.hidden) return;
      get("me")
        .then((r) => {
          if ((r.role === "owner") !== owner) location.reload();
        })
        .catch(() => {
          setData(null);
          show(null);
          setError("403");
        });
    };
    const timer = setInterval(check, 60000);
    window.addEventListener("focus", check);
    return () => {
      clearInterval(timer);
      window.removeEventListener("focus", check);
    };
  }, [owner]);
  useEffect(() => {
    if (!detail) return undefined;
    const previous = document.activeElement;
    const focusable = () =>
      [
        ...(dialogRef.current?.querySelectorAll(
          'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])',
        ) || []),
      ].filter((node) => !node.disabled);
    const onKey = (event) => {
      if (event.key === "Escape") {
        show(null);
        return;
      }
      if (event.key !== "Tab") return;
      const items = focusable();
      if (!items.length) return;
      const first = items[0];
      const last = items[items.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      if (previous?.focus) previous.focus();
    };
  }, [detail]);
  async function selectRequest(row) {
    try {
      show(await get("requests/" + row.id));
    } catch (e) {
      setError(e.message);
    }
  }
  function selectUser(row) {
    filter({ uid: row.uid, search: "" });
    go("requests");
  }
  function cell(k, v) {
    if (v == null) return "—";
    if (
      [
        "started",
        "finished",
        "at",
        "last_active",
        "imported_at",
        "expires_at",
      ].includes(k)
    )
      return asTime(v);
    if (k === "status") return <span className={"adm-status " + v}>{v}</span>;
    if (k === "ms" || k.endsWith("_ms")) return sec(v);
    if (["locked", "admin", "web", "incomplete", "fallback"].includes(k))
      return v ? t("Có", "はい") : t("Không", "いいえ");
    return fmt(v);
  }
  function table(cols, items = [], onRow) {
    const keys = cols.split(" ");
    if (!items?.length)
      return (
        <p className="adm-empty">
          {t("Không có bản ghi trong phạm vi này.", "該当データはありません。")}
        </p>
      );
    return (
      <div className="adm-scroll">
        <table>
          <thead>
            <tr>
              {keys.map((k) => (
                <th key={k}>{label(k)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {items.map((r, i) => (
              <tr
                key={r.id || i}
                onClick={onRow ? () => onRow(r) : undefined}
                onKeyDown={
                  onRow
                    ? (e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          onRow(r);
                        }
                      }
                    : undefined
                }
                tabIndex={onRow ? 0 : undefined}
                className={onRow ? "selectable" : ""}
              >
                {keys.map((k, j) => (
                  <td key={k}>
                    {!j && onRow ? (
                      <button
                        className="adm-link"
                        onClick={(e) => {
                          e.stopPropagation();
                          onRow(r);
                        }}
                        onKeyDown={(e) => e.stopPropagation()}
                      >
                        {cell(k, r[k])}
                      </button>
                    ) : (
                      cell(k, r[k])
                    )}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }
  function stats(pairs) {
    return (
      <div className="adm-stats">
        {pairs.map(([k, v]) => (
          <div key={k}>
            <span>{k}</span>
            <strong>{fmt(v)}</strong>
          </div>
        ))}
      </div>
    );
  }
  function bars(rows, key) {
    const peak = Math.max(1, ...rows.map((r) => r.requests));
    return (
      <div className="adm-bars">
        {rows.map((r) => (
          <div key={r[key]} title={`${r[key]} · ${r.requests}`}>
            <span>{fmt(r.requests)}</span>
            <i
              style={{ height: `${Math.max(2, (100 * r.requests) / peak)}px` }}
            />
            <small>{key === "day" ? r[key].slice(5) : r[key] + "h"}</small>
          </div>
        ))}
      </div>
    );
  }
  async function submit(type, body) {
    if (
      !confirm(
        type === "policy"
          ? t(
              `Áp dụng quyền và hạn mức cho ${body.email}?`,
              `設定を変更しますか？ ${body.email}`,
            )
          : t(
              `Giữ ${body.days} ngày. Dữ liệu cũ hơn sẽ bị xóa ở lần dọn kế tiếp. Tiếp tục?`,
              `${body.days} 日より古いデータは削除されます。続行しますか？`,
            ),
      )
    )
      return;
    setBusy(true);
    try {
      await save(type, body);
      notify(t("Đã lưu.", "保存しました。"));
      refresh();
    } catch {
      notify(
        t(
          "Không lưu được. Kiểm tra email, quyền và phiên đăng nhập.",
          "メールと権限をご確認ください。",
        ),
      );
    } finally {
      setBusy(false);
    }
  }
  const alerts = {
    DISK_LOW: t("Ổ đĩa còn dưới 10%", "ディスク残量 10% 未満"),
    ERROR_RATE_5_PERCENT: t("Tỷ lệ lỗi từ 5%", "失敗率 5% 以上"),
    P95_OVER_30S: t("P95 trên 30 giây", "P95 が 30 秒超"),
  };
  return (
    <div className="adm">
      <aside>
        <div className="adm-brand">
          <ShieldCheck size={24} />
          Meibook <small>Admin</small>
        </div>
        <nav>
          {tabs.map(([key, vi, jp, Icon]) => (
            <button
              key={key}
              aria-current={tab === key ? "page" : undefined}
              onClick={() => go(key)}
            >
              <Icon size={17} />
              {t(vi, jp)}
            </button>
          ))}
        </nav>
        <a href="/">
          <ArrowLeft size={16} />
          Meibook
        </a>
      </aside>
      <main>
        <header>
          <div>
            <small>{owner ? "SUPER ADMIN" : "ADMIN"} · UTC+7</small>
            <h1>{tabs.find((x) => x[0] === tab)[ja ? 2 : 1]}</h1>
          </div>
          <div className="adm-actions">
            <button
              type="button"
              aria-label={t("Làm mới", "更新")}
              title={t("Làm mới", "更新")}
              onClick={refresh}
            >
              <RefreshCw size={17} />
            </button>
            <button
              type="button"
              aria-label="VI / JA"
              title="VI / JA"
              onClick={onLanguage}
            >
              <Languages size={17} />
            </button>
            <button
              type="button"
              aria-label={t("Giao diện", "テーマ")}
              title={t("Giao diện", "テーマ")}
              onClick={onTheme}
            >
              <ThemeIcon size={17} />
            </button>
            <button
              type="button"
              aria-label={t("Đăng xuất", "ログアウト")}
              title={t("Đăng xuất", "ログアウト")}
              onClick={onLogout}
            >
              <LogOut size={17} />
            </button>
          </div>
        </header>
        {filtered && (
          <div className="adm-filters">
            <select
              aria-label={t("Thời gian", "期間")}
              value=""
              onChange={(e) => {
                const v = e.target.value,
                  now = dateAt();
                let start = dateAt(Number(v) || 0),
                  end = now;
                if (v === "y") start = end = dateAt(1);
                if (v === "m") start = now.slice(0, 8) + "01";
                if (v === "prev") {
                  end = dateAt(Number(now.slice(-2)));
                  start = end.slice(0, 8) + "01";
                }
                filter({ start, end });
              }}
            >
              <option value="" disabled>
                {t("Chọn kỳ", "期間選択")}
              </option>
              {[
                ["0", "Hôm nay", "今日"],
                ["y", "Hôm qua", "昨日"],
                ["6", "7 ngày", "7日"],
                ["29", "30 ngày", "30日"],
                ["m", "Tháng này", "今月"],
                ["prev", "Tháng trước", "先月"],
              ].map(([v, a, b]) => (
                <option key={v} value={v}>
                  {t(a, b)}
                </option>
              ))}
            </select>
            {["start", "end"].map((k) => (
              <input
                key={k}
                type="date"
                aria-label={label(k)}
                value={filters[k]}
                onChange={(e) => filter({ [k]: e.target.value })}
              />
            ))}
            <input
              type="search"
              placeholder={t("Email, mã NV, phòng ban", "メール・社員ID・部署")}
              value={filters.search}
              onChange={(e) => filter({ search: e.target.value, uid: "" })}
            />
            <select
              value={filters.mode}
              aria-label={label("mode")}
              onChange={(e) => filter({ mode: e.target.value })}
            >
              <option value="">Chat + Work</option>
              <option value="chat">Chat</option>
              <option value="work">Work</option>
            </select>
            <select
              value={filters.status}
              aria-label={label("status")}
              onChange={(e) => filter({ status: e.target.value })}
            >
              <option value="">{t("Mọi trạng thái", "全状態")}</option>
              {["success", "failed", "cancelled", "running"].map((s) => (
                <option key={s}>{s}</option>
              ))}
            </select>
            {filters.uid && (
              <button onClick={() => filter({ uid: "" })}>
                {filters.uid} ×
              </button>
            )}
            <a href={api + "export?" + query} download>
              <Download size={15} /> CSV
            </a>
          </div>
        )}
        {error ? (
          <p role="alert">
            {["401", "403"].includes(error)
              ? t(
                  "Phiên hoặc quyền đã thay đổi.",
                  "セッション・権限を確認してください。",
                )
              : t(
                  "Không thể tải dữ liệu. Kiểm tra bộ lọc.",
                  "読み込みに失敗しました。",
                )}{" "}
            <a href="/admin">{t("Tải lại", "再読込")}</a>
          </p>
        ) : !data ? (
          <p>…</p>
        ) : (
          <>
            {data.alerts?.map((a) => (
              <p key={a} className="adm-alert">
                {alerts[a] || a}
              </p>
            ))}
            {tab === "overview" && (
              <>
                {stats([
                  [label("requests"), data.requests],
                  [label("users"), data.users],
                  [label("tokens"), data.tokens],
                  [
                    t("Thành công", "成功率"),
                    data.requests
                      ? Math.round((100 * data.success) / data.requests) + "%"
                      : "—",
                  ],
                  [label("avg_ms"), sec(data.avg_ms)],
                  ["P95", sec(data.p95)],
                  ["TTFT", sec(data.ttft)],
                  [label("failed"), data.failed],
                  ["Chat / Work", `${data.chat || 0} / ${data.work || 0}`],
                  [label("llm_calls"), data.llm_calls],
                  [label("tool_calls"), data.tool_calls],
                  ["Fallback", data.fallback],
                ])}
                <p className="adm-note">
                  {t(
                    "Token chỉ tính khi upstream trả usage. Request thiếu toàn bộ hoặc một phần:",
                    "トークンは取得分のみ。欠損あり:",
                  )}{" "}
                  {data.unknown || 0}
                </p>
                {data.series?.length > 0 && (
                  <div className="adm-grid">
                    <section>
                      <h2>{t("Request theo ngày", "日別")}</h2>
                      {bars(data.series, "day")}
                    </section>
                    <section>
                      <h2>{t("Khung giờ hoạt động", "時間別")}</h2>
                      {bars(data.hours, "hour")}
                    </section>
                  </div>
                )}
                <section>
                  <h2>{t("Người dùng nhiều nhất", "利用上位")}</h2>
                  {table(userCols, data.top?.slice(0, 10), selectUser)}
                </section>
                <section>
                  <h2>{t("Theo phòng ban", "部署別")}</h2>
                  {table("department requests tokens", data.departments)}
                </section>
              </>
            )}
            {tab === "users" && (
              <section>
                <h2>{t("Chọn email để xem lịch sử", "メールで履歴を表示")}</h2>
                <select
                  aria-label={t("Sắp xếp", "並び順")}
                  value={sort}
                  onChange={(e) => setSort(e.target.value)}
                >
                  {["requests", "tokens", "avg_ms", "last_active"].map((k) => (
                    <option key={k} value={k}>
                      {label(k)} ↓
                    </option>
                  ))}
                </select>
                {table(userCols, data.items, selectUser)}
              </section>
            )}
            {tab === "requests" && (
              <section>
                {table(requestCols, data.items, selectRequest)}
                <div className="adm-actions">
                  <button disabled={page < 2} onClick={() => setPage(page - 1)}>
                    ←
                  </button>
                  {page}
                  <button
                    disabled={!data.more}
                    onClick={() => setPage(page + 1)}
                  >
                    →
                  </button>
                </div>
              </section>
            )}
            {tab === "live" && (
              <>
                {stats([
                  [t("Đang chạy", "実行中"), data.items.length],
                  [t("Hoạt động 5 phút", "直近5分"), data.active],
                ])}
                <section>
                  <h2>
                    {t(
                      "Request đang chạy · cập nhật 3 giây",
                      "実行中 · 3秒更新",
                    )}
                  </h2>
                  {table("started email mode model", data.items, selectRequest)}
                </section>
                <section>
                  <h2>{t("Từ 20 request/phút", "20件/分以上")}</h2>
                  {table("email requests", data.bursts)}
                </section>
              </>
            )}
            {tab === "sessions" && (
              <section>
                <h2>
                  {t(
                    "Phiên chưa hết hạn · không phải số người online",
                    "有効なセッション",
                  )}
                </h2>
                {table("email sessions expires_at", data.items, selectUser)}
              </section>
            )}
            {tab === "models" && (
              <section>
                {table(
                  "model actual calls input output tokens unknown avg_ms failed fallback",
                  data.items,
                )}
              </section>
            )}
            {tab === "tools" && (
              <section>{table("name status calls avg_ms", data.items)}</section>
            )}
            {tab === "reports" && (
              <section>
                <h2>
                  {t("Tổng hợp các ngày đã kết thúc", "完了した日の日報")}
                </h2>
                {table("day requests users failed tokens unknown", data.items)}
              </section>
            )}
            {tab === "health" && (
              <>
                {stats([
                  ["Disk · GB", `${data.disk_free_gb} / ${data.disk_total_gb}`],
                  ["MMS", data.mms],
                  [
                    "RAM",
                    data.ram_percent != null ? data.ram_percent + "%" : null,
                  ],
                  ["Uptime · h", Math.floor(data.uptime_s / 3600) || 0],
                  [
                    "LiteLLM",
                    data.LITELLM_URL == null
                      ? "—"
                      : data.LITELLM_URL
                        ? "OK"
                        : "Error",
                  ],
                  [
                    "Qdrant",
                    data.QDRANT_HOST == null
                      ? "—"
                      : data.QDRANT_HOST
                        ? "OK"
                        : "Error",
                  ],
                ])}
                <section>
                  <h2>GPU · {t("Máy chạy app", "アプリ側")}</h2>
                  {table("used_mb total_mb utilization temperature", data.gpus)}
                </section>
                <section>
                  <h2>vLLM</h2>
                  {table(
                    "name value",
                    Object.entries(data.vllm).map(([name, value]) => ({
                      name,
                      value,
                    })),
                  )}
                </section>
                <section>
                  <h2>Oracle · SQLite</h2>
                  {table("source imported_at rows", data.oracle)}
                </section>
                <section>
                  <h2>
                    {t("Lịch sử snapshot đã ghi nhận", "スナップショット履歴")}
                  </h2>
                  {table("source imported_at rows", data.history)}
                </section>
              </>
            )}
            {tab === "settings" && (
              <>
                {owner && (
                  <section>
                    <h2>{t("Quyền và hạn mức", "権限・上限")}</h2>
                    <p>
                      {t(
                        "0 = không giới hạn. Chỉ tính token đã ghi nhận. Khóa hoặc cấp quyền admin sẽ thu hồi phiên của người dùng.",
                        "0 = 無制限。取得したトークンのみ。ロック・管理者付与でセッションを破棄します。",
                      )}
                    </p>
                    <form
                      onSubmit={(e) => {
                        e.preventDefault();
                        submit("policy", policy);
                      }}
                      className="adm-form"
                    >
                      <label>
                        Email
                        <input
                          type="email"
                          required
                          value={policy.email}
                          onChange={(e) =>
                            edit({ ...init, email: e.target.value })
                          }
                        />
                      </label>
                      {["daily_requests", "daily_tokens"].map((k) => (
                        <label key={k}>
                          {label(k)}
                          <input
                            required
                            type="number"
                            min="0"
                            value={policy[k]}
                            onChange={(e) =>
                              edit({ ...policy, [k]: Number(e.target.value) })
                            }
                          />
                        </label>
                      ))}
                      {["locked", "admin"].map((k) => (
                        <label key={k}>
                          <input
                            type="checkbox"
                            checked={policy[k]}
                            onChange={(e) =>
                              edit({ ...policy, [k]: e.target.checked })
                            }
                          />
                          {label(k)}
                        </label>
                      ))}
                      <button className="primary" disabled={busy}>
                        {t("Lưu chính sách", "保存")}
                      </button>
                    </form>
                    <form
                      className="adm-form"
                      onSubmit={(e) => {
                        e.preventDefault();
                        submit("retention", {
                          days: Number(e.target.days.value),
                        });
                      }}
                    >
                      <label>
                        {t("Ngày lưu (7–365)", "保存日数")}
                        <input
                          type="number"
                          name="days"
                          min="7"
                          max="365"
                          defaultValue={data.days}
                          required
                        />
                      </label>
                      <button disabled={busy}>{t("Cập nhật", "更新")}</button>
                    </form>
                    <p role="status">{message}</p>
                  </section>
                )}
                <section>
                  <h2>{t("Chính sách theo email", "ユーザー設定")}</h2>
                  {table(
                    "email daily_requests daily_tokens locked admin",
                    data.policies,
                    owner
                      ? (r) =>
                          edit({
                            ...r,
                            locked: Boolean(r.locked),
                            admin: Boolean(r.admin),
                            uid: undefined,
                          })
                      : null,
                  )}
                </section>
                <section>
                  <h2>{t("Nhật ký thay đổi", "変更履歴")}</h2>
                  {table("at actor action uid settings", data.changes)}
                </section>
              </>
            )}
          </>
        )}
        {detail && (
          <div
            className="adm-overlay"
            onClick={(event) => {
              if (event.target === event.currentTarget) show(null);
            }}
          >
            <section
              ref={dialogRef}
              role="dialog"
              aria-modal="true"
              aria-label={detail.email || detail.id || "Request"}
              onClick={(e) => e.stopPropagation()}
            >
              <button
                type="button"
                autoFocus
                aria-label={t("Đóng", "閉じる")}
                onClick={() => show(null)}
              >
                <X size={18} />
              </button>
              <h2>{detail.email}</h2>
              <small>{detail.id}</small>
              <dl>
                {"department mode model status started finished ms ttft_ms input output tokens incomplete web files error"
                  .split(" ")
                  .map((k) => (
                    <div key={k}>
                      <dt>{label(k)}</dt>
                      <dd>{cell(k, detail[k])}</dd>
                    </div>
                  ))}
              </dl>
              <h2>LLM</h2>
              {table(
                "model actual ms input output status fallback",
                detail.calls,
              )}
              <h2>Tools</h2>
              {table("name status ms", detail.tools)}
            </section>
          </div>
        )}
        <footer>
          Meibook ·{" "}
          {t(
            "Chỉ lưu metadata, không lưu nội dung hội thoại.",
            "会話内容は保存しません。",
          )}
        </footer>
      </main>
    </div>
  );
}
