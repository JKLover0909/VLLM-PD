import React, { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { isSessionExpired, showPasswordReminder } from "../password-login.js";
import { saveDraft, takeDraft } from "../session-draft.js";
import ReactMarkdown from "react-markdown";
import AnswerReveal from "./AnswerReveal.jsx";
import { shouldReveal } from "./answer-reveal.js";
import { prefersReducedMotion } from "../motion.js";
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  Bot,
  CalendarDays,
  Files,
  Users,
  Warehouse,
  Check,
  Copy,
  ExternalLink,
  FileSpreadsheet,
  FileText,
  FileType,
  Languages,
  ListChecks,
  Mail,
  Presentation,
  Image as ImageIcon,
  Loader2,
  Menu,
  MessageSquare,
  Moon,
  MoreHorizontal,
  Paperclip,
  Pencil,
  PanelLeft,
  Plus,
  RefreshCw,
  Search,
  Share2,
  Download,
  Square,
  Sun,
  Trash2,
  X,
} from "lucide-react";
import { getMessageMarkdownOptions } from "../markdown-tables";
import NeuralCore from "../components/NeuralCore.jsx";
import RoamingRobot from "../components/RoamingRobot.jsx";
import { AgentStatus } from "../components/AgentPresence.jsx";
import { deriveLiveHeartbeat } from "../live-telemetry.js";
import { anchorFollowTop, isNearBottom } from "../scroll-follow.js";
import { shouldApplyStreamEvent } from "../query-stream.js";
import { resolveChatPresence } from "./chat-presence.js";
import AccountMenu from "./AccountMenu.jsx";
import ChatMenu, { MenuItem } from "./ChatMenu.jsx";
import ExportMenu from "./ExportMenu.jsx";
import {
  WORK_MODEL_KEY,
  clearWorkStore,
  readWorkStore,
  writeWorkStore,
} from "./work-helpers.js";
import {
  appendMessages,
  clearChatStore,
  createThread,
  deleteThread,
  emptyStore,
  groupThreads,
  loadChatStore,
  newId,
  renameThread,
  saveChatStore,
  searchThreads,
  titleFromQuestion,
  updateMessage,
  upsertThread,
} from "./chat-store.js";
import {
  buildChatHistory,
  buildChatPayload,
  buildWorkPayload,
  formatChatError,
  streamChat,
  streamWork,
} from "./chat-stream.js";
import {
  acceptAttr,
  activeAttachmentIds,
  collectAttachmentIds,
  deleteChatAttachment,
  describeMeta,
  formatFileError,
  humanSize,
  markAttachmentsExpired,
  sourceHost,
  uploadChatAttachment,
  validateFile,
} from "./chat-files.js";
import { exportAnswer, formatExportError, hasMarkdownTable, saveBlob } from "./chat-export.js";
import { IDLE, collectPrompts, step, wantsRecall } from "./prompt-history.js";
import {
  MODEL_PREF_KEY, modelOptions, resetModelPreference, resolveModelId, writeModelPreference,
} from "./model-pref.js";
import "./chat.css";


const COPY = {
  vi: {
    newChat: "Chat mới",
    workNewChat: "Work mới",
    workScope: "Phạm vi dữ liệu",
    workScopeAll: "Tổng hợp · HR + MES + WMS + tài liệu",
    workScopeCompany: "Công ty · HR + MES + WMS + chính sách",
    workScopeResearch: "Tài liệu Research",
    workResearchTopic: "Nhóm tài liệu",
    workShare: "Sao chép lịch sử Work (JSON)",
    workExport: "Tải lịch sử Work",
    workClear: "Xóa lịch sử Work",
    workModel: "Model Work",
    workUserLabel: "Bạn",
    workAssistantLabel: "Meibook",
    search: "Tìm kiếm",
    searchHint: "Ctrl K",
    noMatch: "Không tìm thấy",
    groups: { today: "Hôm nay", week: "7 ngày trước", month: "30 ngày trước", older: "Cũ hơn" },
    work: "Work",
    chat: "Chat",
    greeting: "Hôm nay bạn cần giúp gì?",
    greetingNamed: "Xin chào {name}, bạn cần giúp gì?",
    placeholder: "Nhập câu hỏi của bạn…",
    send: "Gửi",
    stop: "Dừng",
    copy: "Sao chép",
    copied: "Đã chép",
    regenerate: "Tạo lại",
    rename: "Đổi tên",
    remove: "Xóa",
    confirmRemove: "Xóa cuộc trò chuyện này?",
    chatNote: "Không tra dữ liệu công ty · Lịch sử chỉ lưu trong tab này.",
    workNote: "Tra cứu chỉ đọc; có thể dùng mô hình đám mây khi có lỗi.",
    workWebOn: "Có thể tìm web bên ngoài",
    workWebOff: "Web chưa sẵn sàng",
    mmsOn: "MMS chỉ đọc",
    mmsOff: "MMS chưa kết nối",
    modelLabel: "Model",
    attach: "Đính kèm tệp (PDF, Word, Excel, PowerPoint, ảnh)",
    drop: "Thả tệp vào đây để đính kèm",
    uploading: "Đang tải lên…",
    removeFile: "Gỡ tệp",
    expiredFile: "hết hạn",
    webNote: "Tìm web gửi câu hỏi ra ngoài.",
    exportWord: "Tải Word",
    exportExcel: "Tải Excel",
    exportPdf: "Tải PDF",
    exportPptx: "Tải PowerPoint",
    exportWordTip: "Tải câu trả lời này thành tệp Word (.docx)",
    exportExcelTip: "Tải các bảng trong câu trả lời thành tệp Excel (.xlsx)",
    exportPdfTip: "Tải câu trả lời này thành tệp PDF",
    exportPptxTip: "Tải câu trả lời này thành bài thuyết trình PowerPoint (.pptx): mỗi mục ## là một slide",
    exporting: "Đang tạo tệp…",
    download: "Tải xuống",
    threadMenu: "Tùy chọn cuộc trò chuyện",
    account: "Tài khoản",
    motionOn: "Tắt chuyển động robot",
    motionOff: "Bật chuyển động robot",
    survey: "Khảo sát QA",
    changePassword: "Đổi mật khẩu",
    ocrTag: "OCR",
    sources: "Nguồn",
    defaultFileQuestion: "Hãy tóm tắt nội dung của tệp đính kèm.",
    thinking: "Đang suy nghĩ…",
    stopped: "Đã dừng",
    interrupted: "Bị gián đoạn",
    scrollDown: "Cuộn xuống cuối",
    collapse: "Thu gọn thanh bên",
    expand: "Mở rộng thanh bên",
    menu: "Mở thanh bên",
    close: "Đóng",
    theme: "Đổi giao diện",
    language: "Đổi ngôn ngữ",
    logout: "Đăng xuất",
    guest: "Khách",
    suggestions: [
      { key: "mail", label: "Viết email", prompt: "Giúp tôi viết một email cảm ơn đối tác sau buổi họp hôm nay, giọng lịch sự và ngắn gọn." },
      { key: "translate", label: "Dịch Việt ↔ Nhật", prompt: "Dịch sang tiếng Nhật lịch sự trong môi trường công sở: “Xin vui lòng gửi lại báo cáo trước 5 giờ chiều.”" },
      { key: "summary", label: "Tóm tắt", prompt: "Tóm tắt giúp tôi nội dung sau thành 5 gạch đầu dòng:\n\n" },
      { key: "excel", label: "Công thức Excel", prompt: "Cho tôi công thức Excel để đếm số dòng có giá trị lớn hơn 100 trong cột B kèm ví dụ." },
    ],
  },
  ja: {
    newChat: "新しいチャット",
    workNewChat: "新しいWork相談",
    workScope: "検索範囲",
    workScopeAll: "統合 · HR + MES + WMS + 資料",
    workScopeCompany: "社内 · HR + MES + WMS + 規程",
    workScopeResearch: "Research資料",
    workResearchTopic: "資料グループ",
    workShare: "Work履歴をコピー (JSON)",
    workExport: "Work履歴をダウンロード",
    workClear: "Work履歴を削除",
    workModel: "Workモデル",
    workUserLabel: "あなた",
    workAssistantLabel: "Meibook",
    search: "チャットを検索",
    searchHint: "Ctrl K",
    noMatch: "見つかりません",
    groups: { today: "今日", week: "過去7日間", month: "過去30日間", older: "それ以前" },
    work: "Work",
    chat: "Chat",
    greeting: "今日は何をお手伝いしましょうか？",
    greetingNamed: "{name}さん、何をお手伝いしましょうか？",
    placeholder: "質問を入力してください…",
    send: "送信",
    stop: "停止",
    copy: "コピー",
    copied: "コピーしました",
    regenerate: "再生成",
    rename: "名前を変更",
    remove: "削除",
    confirmRemove: "このチャットを削除しますか？",
    chatNote: "Chatは社内データを使用しません。履歴はこのタブにのみ保存されます。",
    workNote: "参照のみ。障害時はクラウドモデルを利用する場合があります。",
    workWebOn: "必要に応じてウェブ検索を使用します",
    workWebOff: "ウェブ検索は利用できません",
    mmsOn: "MMS 読み取り専用",
    mmsOff: "MMS 未接続",
    modelLabel: "モデル",
    attach: "ファイルを添付（PDF・Word・Excel・PowerPoint・画像）",
    drop: "ここにファイルをドロップして添付",
    uploading: "アップロード中…",
    removeFile: "ファイルを外す",
    expiredFile: "期限切れ",
    webNote: "ウェブ検索時に質問文を外部サービスへ送信します。",
    exportWord: "Wordで保存",
    exportExcel: "Excelで保存",
    exportPdf: "PDFで保存",
    exportPptx: "PowerPointで保存",
    exportWordTip: "この回答をWordファイル（.docx）として保存",
    exportExcelTip: "回答内の表をExcelファイル（.xlsx）として保存",
    exportPdfTip: "この回答をPDFファイルとして保存",
    exportPptxTip: "この回答をPowerPoint（.pptx）として保存：「##」見出しごとに1スライド",
    exporting: "ファイルを作成中…",
    download: "ダウンロード",
    threadMenu: "チャットのオプション",
    account: "アカウント",
    motionOn: "ロボットの動きをオフ",
    motionOff: "ロボットの動きをオン",
    survey: "QAアンケート",
    changePassword: "パスワードを変更",
    ocrTag: "OCR",
    sources: "出典",
    defaultFileQuestion: "添付ファイルの内容を要約してください。",
    thinking: "考えています…",
    stopped: "停止しました",
    interrupted: "中断されました",
    scrollDown: "一番下へ",
    collapse: "サイドバーを閉じる",
    expand: "サイドバーを開く",
    menu: "サイドバーを開く",
    close: "閉じる",
    theme: "テーマを切り替え",
    language: "言語を切り替え",
    logout: "ログアウト",
    guest: "ゲスト",
    suggestions: [
      { key: "mail", label: "メール作成", prompt: "本日の会議のお礼を取引先に伝える、丁寧で簡潔なメールを書いてください。" },
      { key: "translate", label: "ベトナム語↔日本語", prompt: "次の文をベトナム語に翻訳してください：「本日17時までに報告書を再送してください。」" },
      { key: "summary", label: "要約", prompt: "次の内容を5つの箇条書きで要約してください：\n\n" },
      { key: "excel", label: "Excel 関数", prompt: "B列で100より大きい行の数を数えるExcelの数式を、例付きで教えてください。" },
    ],
  },
};

const SUGGESTION_ICONS = {
  leave: CalendarDays, forms: Files, staff: Users, stock: Warehouse,
  mail: Mail,
  translate: Languages,
  summary: ListChecks,
  excel: FileSpreadsheet,
};

const ChatMarkdown = memo(function ChatMarkdown({ content }) {
  return <ReactMarkdown {...getMessageMarkdownOptions({ qa: true })}>{content}</ReactMarkdown>;
});

function fill(template, values) {
  return String(template).replace(/\{(\w+)\}/g, (_, key) => values[key] ?? "");
}

function workToolLabel(name, ja) {
  if (name?.startsWith("mms_")) return "MMS";
  if (name?.startsWith("abn_")) return "QMS";
  if (name?.startsWith("f5_")) return "5M1E";
  if (name?.startsWith("msm_")) return "MSM";
  return ({ hr_directory: "HR", mes_data: "MES", wms_inventory: "WMS", web_search: "Web",
    research_docs: "Research", company_docs: ja ? "社内資料" : "Tài liệu công ty",
    factory_lot_report: ja ? "ロット照合" : "Báo cáo Lot",
    factory_stock_scenario: ja ? "在庫試算" : "Kịch bản tồn kho",
    chat_attachments: ja ? "添付資料" : "Tệp đính kèm", lookup_work_links: ja ? "コード照合" : "Đối chiếu mã",
  })[name] || name;
}

const RESEARCH_TOPICS = [
  ["information_systems", "Hệ thống thông tin", "情報システム"],
  ["legal_compliance", "Pháp chế", "法務・コンプライアンス"],
  ["accounting", "Kế toán", "経理"],
  ["general_affairs", "Tổng vụ", "総務"],
];

export default function ChatWorkspace({
  active,
  language,
  theme,
  health = "online",
  motion = true,
  onMotionChange,
  employee,
  t,
  loginView = null,
  onLogout,
  adminAccess,
  onChangePassword,
  onSessionCheck,
  onCycleTheme,
  onCycleLanguage,
  onOpenChat,
  onOpenBeta,
  onOpenSource,
  workCatalog = [],
  mmsReady = false,
  beta = false,
  capabilities = {},
}) {
  const ja = language === "ja";
  const base = COPY[language] || COPY.vi;
  const copy = beta ? {
    ...base,
    newChat: base.workNewChat,
    placeholder: ja ? "業務や資料について質問…" : "Hỏi về công việc hoặc tài liệu…",
    workScope: ja ? "優先する情報源" : "Ưu tiên tra cứu",
    workScopeAll: ja ? "自動" : "Tự động",
    workScopeCompany: ja ? "社内データ" : "Dữ liệu công ty",
    workScopeResearch: ja ? "資料" : "Tài liệu",
    workResearchTopic: ja ? "資料グループ" : "Nhóm tài liệu",
    workModel: ja ? "Workモデル" : "Model Work",
    suggestions: (employee?.id === "000000" ? [
      ["summary", "Tóm tắt tệp", "添付資料の要約", "Tóm tắt tài liệu đính kèm.", "添付資料を要約してください。"],
      ["translate", "Dịch tài liệu", "資料の翻訳", "Dịch đoạn sau sang tiếng Nhật: ", "次の文をベトナム語に翻訳してください："],
    ] : [
      ["staff", "Nhân sự & MES", "人事とMES", "Có bao nhiêu nhân viên và bao nhiêu Lot trong MES?", "社員数とMESの全ロット数を教えてください。"],
      ["stock", "MES & WMS", "MES・WMS", "Đếm số Lot có lỗi trong MES và số mã vật tư riêng biệt ở WMS.", "MESの不良ロット数とWMSの品目数を教えてください。"],
      ["leave", "Quy định nghỉ phép", "休暇規程", "Quy định nghỉ phép năm như thế nào?", "年次有給休暇の規程を教えてください。"],
      ["forms", "Tìm biểu mẫu", "様式検索", "Tìm biểu mẫu xin cấp đồng phục trong tài liệu tổng vụ.", "作業服の貸与を申請する様式を探してください。"],
    ]).map(([key, viLabel, jaLabel, viPrompt, jaPrompt]) => ({key, label: ja ? jaLabel : viLabel, prompt: ja ? jaPrompt : viPrompt})),
  } : base;
  const canFiles = Boolean(capabilities.files);
  const canVision = Boolean(capabilities.vision);
  const canWeb = Boolean(capabilities.web_search);
  const canExport = Boolean(capabilities.export);
  const ownerId = employee?.id || "";
  const isGuest = ownerId === "000000";

  const [store, setStore] = useState(() => emptyStore(""));
  const [workStore, setWorkStore] = useState(() => emptyStore(""));
  const storeRef = useRef(store);
  const workRef = useRef(workStore);
  const [streaming, setStreaming] = useState(false);
  const [streamStatus, setStreamStatus] = useState("");
  const [error, setError] = useState("");
  const [draft, setDraft] = useState("");
  const inFlight = useRef(null);
  const currentDraft = useRef("");
  currentDraft.current = draft;
  const [query, setQuery] = useState("");
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [collapsed, setCollapsed] = useState(false);
  const [editingId, setEditingId] = useState("");
  const [editingTitle, setEditingTitle] = useState("");
  const [copiedId, setCopiedId] = useState("");
  const [showJump, setShowJump] = useState(false);
  const [pending, setPending] = useState([]);
  const pendingRef = useRef([]);
  const uploadsRef = useRef(new Map());
  const fileInputRef = useRef(null);
  const [dragActive, setDragActive] = useState(false);
  const [exportBusy, setExportBusy] = useState("");
  const [exportError, setExportError] = useState("");
  // Work scope controls live in the composer; guests are limited to public research.
  const [workScope, setWorkScope] = useState("all");
  const [workTopic, setWorkTopic] = useState("general_affairs");
  const [workModelId, setWorkModelId] = useState(() => {
    try {
      return window.sessionStorage.getItem(WORK_MODEL_KEY) || "";
    } catch {
      return "";
    }
  });
  // The server's /ui/config catalogs are the only source of model ids.
  const workModels = useMemo(() => modelOptions({ models: workCatalog }), [workCatalog]);
  const models = useMemo(() => modelOptions(capabilities), [capabilities]);

  const [chatModelId, setChatModelId] = useState(() => {
    try {
      return window.sessionStorage.getItem(MODEL_PREF_KEY) || "";
    } catch {
      return "";
    }
  });
  const activeModelId = beta
    ? (workModels.some((item) => item.id === workModelId) ? workModelId : workModels[0]?.id || "")
    : resolveModelId(models, chatModelId);

  const abortRef = useRef(null);
  const activeTurnRef = useRef("");
  const [revealId, setRevealId] = useState("");
  const saveTimerRef = useRef(0);
  const ownerRef = useRef(ownerId);
  const prevOwnerRef = useRef(ownerId);
  const scrollRef = useRef(null);
  const jumpShownRef = useRef(false);
  // While a turn streams: follow the bottom until the prompt hits the top edge.
  // A manual scroll by the user ends auto-follow for the rest of the turn.
  const followActiveRef = useRef(false);
  const programmaticTopRef = useRef(null);
  const textareaRef = useRef(null);
  // ArrowUp/ArrowDown prompt recall: { index, saved } while browsing, IDLE otherwise.
  const recallRef = useRef(IDLE);
  const searchRef = useRef(null);

  ownerRef.current = ownerId;

  const persist = useCallback(() => {
    window.clearTimeout(saveTimerRef.current);
    saveTimerRef.current = 0;
    const owner = ownerRef.current;
    if (!owner) return;
    try {
      saveChatStore(window.sessionStorage, { ...storeRef.current, owner });
    } catch {
      // sessionStorage can be blocked; history then lives in memory only.
    }
    try { writeWorkStore(window.sessionStorage, owner, workRef.current); } catch { /* blocked storage */ }
  }, []);

  const schedulePersist = useCallback(() => {
    if (saveTimerRef.current) return;
    saveTimerRef.current = window.setTimeout(persist, 800);
  }, [persist]);

  const update = useCallback((fn) => {
    const next = fn(storeRef.current);
    storeRef.current = next;
    setStore(next);
    schedulePersist();
    return next;
  }, [schedulePersist]);

  const updateWork = useCallback((fn) => {
    const next = fn(workRef.current);
    workRef.current = next;
    setWorkStore(next);
    schedulePersist();
    return next;
  }, [schedulePersist]);

  const updateActive = beta ? updateWork : update;

  function rememberInterrupted() {
    if (!ownerId || isGuest || ownerRef.current !== ownerId) return;
    const sent = inFlight.current;
    saveDraft(window.sessionStorage, ownerId, beta, currentDraft.current || sent?.question,
      pendingRef.current.length > 0 || sent?.files);
  }

  function resetTransient() {
    setRevealId("");
    followActiveRef.current = false;
    programmaticTopRef.current = null;
    inFlight.current = null;
    abortRef.current?.abort();
    abortRef.current = null;
    activeTurnRef.current = "";
    setStreaming(false);
    setStreamStatus("");
    setError("");
    setExportError("");
    setDraft("");
    recallRef.current = IDLE;
    setQuery("");
    for (const controller of uploadsRef.current.values()) controller.abort();
    uploadsRef.current.clear();
    pendingRef.current = [];
    setPending([]);
  }

  // Identity change (login, guest -> employee, logout) always starts from the
  // history that belongs to that identity; the previous identity's Chat and Work
  // history, uploads and model choices are wiped.
  useEffect(() => {
    const previousOwner = prevOwnerRef.current;
    prevOwnerRef.current = ownerId;
    if (previousOwner && previousOwner !== ownerId) {
      // The earlier person's files must not outlive their session on the server.
      const threads = [...storeRef.current.threads, ...workRef.current.threads];
      for (const id of collectAttachmentIds(threads, pendingRef.current)) {
        deleteChatAttachment(id, previousOwner);
      }
      try {
        clearWorkStore(window.sessionStorage, previousOwner);
        resetModelPreference(window.sessionStorage);
      } catch { /* blocked storage */ }
      try { window.sessionStorage.removeItem(WORK_MODEL_KEY); } catch { /* tab-only */ }
      setChatModelId("");
      setWorkModelId("");
    }
    resetTransient();
    setDrawerOpen(false);
    setWorkScope("all");
    setWorkTopic("general_affairs");
    let loaded = emptyStore(ownerId);
    let loadedWork = emptyStore(ownerId);
    try {
      if (ownerId) {
        loaded = loadChatStore(window.sessionStorage, ownerId);
        loadedWork = readWorkStore(window.sessionStorage, ownerId);
      } else {
        clearChatStore(window.sessionStorage);
        clearWorkStore(window.sessionStorage, "");
      }
    } catch {
      // Blocked storage: start empty.
    }
    storeRef.current = loaded;
    workRef.current = loadedWork;
    setStore(loaded);
    setWorkStore(loadedWork);
  }, [ownerId]);

  // Switching Chat <-> Work cancels any running answer and drops unsent input.
  const betaSeenRef = useRef(beta);
  useEffect(() => {
    if (betaSeenRef.current === beta) return;
    betaSeenRef.current = beta;
    for (const item of pendingRef.current) {
      if (item.status === "ready" && item.id) deleteChatAttachment(item.id, ownerRef.current);
    }
    resetTransient();
    setEditingId("");
    setDrawerOpen(false);
  }, [beta]);

  useEffect(() => {
    if (!ownerId) return;
    const restored = takeDraft(window.sessionStorage, ownerId, beta);
    if (restored) {
      setDraft(restored.text);
      if (restored.files) setError(ja ? "ファイルを再添付してください。" : "Vui lòng đính kèm lại tệp trước khi gửi.");
    }
  }, [ownerId, beta]);

  useEffect(() => {
    if (!ownerId || isGuest) return;
    const check = () => onSessionCheck?.(rememberInterrupted);
    window.addEventListener("focus", check);
    return () => window.removeEventListener("focus", check);
  }, [ownerId, beta, onSessionCheck]);

  useEffect(() => () => {
    abortRef.current?.abort();
    window.clearTimeout(saveTimerRef.current);
  }, []);

  useEffect(() => {
    const flush = () => persist();
    window.addEventListener("pagehide", flush);
    return () => window.removeEventListener("pagehide", flush);
  }, [persist]);

  const currentStore = beta ? workStore : store;
  const activeThread = useMemo(
    () => currentStore.threads.find((thread) => thread.id === currentStore.activeId) || null,
    [currentStore.threads, currentStore.activeId],
  );
  const messages = activeThread?.messages || [];
  const filteredThreads = useMemo(() => searchThreads(currentStore.threads, query), [currentStore.threads, query]);
  const groups = useMemo(() => groupThreads(filteredThreads), [filteredThreads]);

  const scrollToEnd = useCallback((behavior = "auto") => {
    const el = scrollRef.current;
    if (el) el.scrollTo({ top: el.scrollHeight, behavior });
  }, []);

  // Auto-scroll while an answer streams: follow the growing bottom, but stop as
  // soon as the user's prompt reaches the top edge of the viewport. From there
  // the rest of the answer grows below while the reader starts at the top.
  const followStream = useCallback(() => {
    const el = scrollRef.current;
    if (!el || !followActiveRef.current) return;
    const users = el.querySelectorAll(".chat-msg-user");
    const prompt = users[users.length - 1];
    if (!prompt) return;
    const box = el.getBoundingClientRect();
    const promptTop = prompt.getBoundingClientRect().top;
    const margin = 12;
    if (promptTop - box.top <= margin) {
      followActiveRef.current = false;
      return;
    }
    const target = anchorFollowTop({
      scrollTop: el.scrollTop,
      clientHeight: el.clientHeight,
      scrollHeight: el.scrollHeight,
      promptTop,
      viewportTop: box.top,
      margin,
    });
    if (target == null) return;
    programmaticTopRef.current = target;
    el.scrollTo({ top: target, behavior: "auto" });
  }, []);

  // A new turn follows the answer from the bottom up to the prompt anchor.
  // One immediate scroll reveals the just-sent prompt; later growth follows.
  const beginFollow = useCallback(() => {
    followActiveRef.current = true;
    jumpShownRef.current = false;
    setShowJump(false);
    requestAnimationFrame(() => {
      scrollToEnd("auto");
      programmaticTopRef.current = scrollRef.current?.scrollTop ?? null;
      followStream();
    });
  }, [scrollToEnd, followStream]);

  // Non-reveal streaming (motion off / reduced motion) grows via token patches.
  useEffect(() => {
    if (streaming) followStream();
  }, [messages, streaming, streamStatus, followStream]);

  // A fresh page (or a different person/surface) opens at the newest turn,
  // exactly once; growth afterwards never scrolls by itself.
  useEffect(() => {
    if (!ownerId) return;
    followActiveRef.current = false;
    requestAnimationFrame(() => {
      scrollToEnd("auto");
      jumpShownRef.current = false;
      setShowJump(false);
    });
  }, [ownerId, beta, scrollToEnd]);

  // The reveal animates height without changing messages, so it reports
  // growth here: follow the bottom until the prompt reaches the top edge,
  // then keep the view still; a manual scroll earlier already disabled follow.
  const onAnswerGrowth = useCallback(() => {
    followStream();
    const el = scrollRef.current;
    if (!el) return;
    const near = isNearBottom({
      scrollTop: el.scrollTop,
      clientHeight: el.clientHeight,
      scrollHeight: el.scrollHeight,
    });
    jumpShownRef.current = !near;
    setShowJump(!near);
  }, [followStream]);

  // Keep the shortcut listener stable: it reads the latest handlers through a
  // ref instead of re-subscribing on every streamed token.
  const keyHandlerRef = useRef({});
  keyHandlerRef.current = { startNewChat };
  useEffect(() => {
    if (!active || !ownerId) return undefined;
    function onKeyDown(event) {
      if (document.querySelector("dialog[open]")) return;
      const mod = event.ctrlKey || event.metaKey;
      if (mod && !event.shiftKey && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setDrawerOpen(true);
        setCollapsed(false);
        window.requestAnimationFrame(() => searchRef.current?.focus());
      } else if (mod && event.shiftKey && event.key.toLowerCase() === "o") {
        event.preventDefault();
        keyHandlerRef.current.startNewChat();
      } else if (event.key === "Escape") {
        setDrawerOpen(false);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [active, ownerId]);

  function handleScroll() {
    const el = scrollRef.current;
    if (!el) return;
    const programmatic = programmaticTopRef.current != null
      && Math.abs(el.scrollTop - programmaticTopRef.current) < 1;
    if (programmatic) {
      programmaticTopRef.current = null;
    } else {
      // A real user scroll during a turn stops auto-follow until the next one.
      programmaticTopRef.current = null;
      followActiveRef.current = false;
    }
    const near = isNearBottom({
      scrollTop: el.scrollTop,
      clientHeight: el.clientHeight,
      scrollHeight: el.scrollHeight,
    });
    jumpShownRef.current = !near;
    setShowJump(!near);
  }

  function startNewChat() {
    if (streaming) return;
    setRevealId("");
    updateActive((s) => ({ ...s, activeId: "" }));
    setError("");
    setDrawerOpen(false);
    window.requestAnimationFrame(() => textareaRef.current?.focus());
  }

  function openThread(id) {
    if (streaming) return;
    setRevealId("");
    updateActive((s) => ({ ...s, activeId: id }));
    setError("");
    setDrawerOpen(false);
    // Switching threads is an explicit navigation: show the newest turn.
    requestAnimationFrame(() => {
      scrollToEnd("auto");
      jumpShownRef.current = false;
      setShowJump(false);
    });
  }

  function patchMessage(threadId, messageId, patch) {
    updateActive((s) => ({
      ...s,
      threads: s.threads.map((thread) => (thread.id === threadId ? updateMessage(thread, messageId, patch) : thread)),
    }));
  }

  function updatePending(fn) {
    const next = fn(pendingRef.current);
    pendingRef.current = next;
    setPending(next);
  }

  function chooseModel(id) {
    if (streaming) return;
    if (beta) {
      setWorkModelId(id);
      try { window.sessionStorage.setItem(WORK_MODEL_KEY, id); } catch { /* tab-only */ }
    } else {
      setChatModelId(id);
      writeModelPreference(window.sessionStorage, id);
    }
  }

  async function addFiles(list) {
    if (!canFiles || !ownerId) return;
    const files = Array.from(list || []);
    if (!files.length) return;
    const queued = [];
    for (const file of files) {
      // Queued files are already in pendingRef (updatePending appends synchronously).
      const existing = pendingRef.current.filter((item) => item.status !== "error").length;
      const verdict = validateFile(file, { vision: canVision, maxMb: capabilities.max_file_mb || 10, existing });
      const localId = newId("f");
      if (!verdict.ok) {
        updatePending((items) => [...items, {
          localId, name: file.name, size: file.size, kind: "document", status: "error",
          error: formatFileError({ code: verdict.code }, language, capabilities.max_file_mb || 10),
        }]);
        continue;
      }
      queued.push({ file, localId, kind: verdict.kind });
      updatePending((items) => [...items, { localId, name: file.name, size: file.size, kind: verdict.kind, status: "uploading" }]);
    }
    for (const { file, localId } of queued) {
      const controller = new AbortController();
      uploadsRef.current.set(localId, controller);
      try {
        const data = await uploadChatAttachment(file, ownerRef.current, undefined, controller.signal);
        updatePending((items) => items.map((item) => (
          item.localId === localId ? { ...item, status: "ready", id: data.id, truncated: data.truncated, ocr: Number(data.ocr_pages) > 0 } : item
        )));
      } catch (err) {
        if (controller.signal.aborted) continue;
        updatePending((items) => items.map((item) => (
          item.localId === localId
            ? { ...item, status: "error", error: formatFileError(err, language, capabilities.max_file_mb || 10) }
            : item
        )));
        if (isSessionExpired(err) || err?.code === "INVALID_EMPLOYEE_ID") await onSessionCheck?.(rememberInterrupted);
      } finally {
        uploadsRef.current.delete(localId);
      }
    }
  }

  function removePending(localId) {
    const item = pendingRef.current.find((entry) => entry.localId === localId);
    uploadsRef.current.get(localId)?.abort();
    uploadsRef.current.delete(localId);
    if (item?.status === "ready" && item.id) deleteChatAttachment(item.id, ownerRef.current);
    updatePending((items) => items.filter((entry) => entry.localId !== localId));
  }

  function hasFiles(event) {
    return Array.from(event.dataTransfer?.types || []).includes("Files");
  }

  function onDragOver(event) {
    if (!canFiles || !hasFiles(event)) return;
    event.preventDefault();
    setDragActive(true);
  }

  function onDragLeave(event) {
    if (!event.currentTarget.contains(event.relatedTarget)) setDragActive(false);
  }

  function onDrop(event) {
    if (!canFiles || !hasFiles(event)) return;
    event.preventDefault();
    setDragActive(false);
    const fileList = event.dataTransfer.files;
    addFiles(fileList);
  }

  function onPaste(event) {
    const files = Array.from(event.clipboardData?.files || []);
    if (!files.length || !canFiles) return;
    event.preventDefault();
    addFiles(files);
  }

  async function run(threadId, aiId, { question, history, attachmentIds = [] }) {
    const controller = new AbortController();
    inFlight.current = { question, files: attachmentIds.length > 0 };
    abortRef.current = controller;
    activeTurnRef.current = aiId;
    setRevealId(aiId);
    setStreaming(true);
    setStreamStatus("");
    setError("");

    let buffer = "";
    let frame = 0;
    const flush = () => {
      frame = 0;
      if (!buffer) return;
      const chunk = buffer;
      buffer = "";
      patchMessage(threadId, aiId, (message) => ({ content: message.content + chunk }));
    };
    const flushNow = () => {
      if (frame) window.cancelAnimationFrame(frame);
      flush();
    };

    const payload = beta
      ? buildWorkPayload({
          question,
          history,
          employeeId: ownerRef.current,
          language,
          attachmentIds,
          modelId: activeModelId,
          researchTopic: isGuest ? "general_affairs" : workScope === "research" ? workTopic : "all",
          researchScopes: isGuest
            ? ["research"]
            : workScope === "company"
              ? ["company"]
              : workScope === "research"
                ? ["research"]
                : ["company", "research"],
        })
      : buildChatPayload({
          question,
          history,
          employeeId: ownerRef.current,
          language,
          attachmentIds,
          webSearch: canWeb,
          modelId: activeModelId,
        });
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
        } else if ((event.type === "meta" || event.type === "model") && typeof event.model === "string" && event.model) {
          patchMessage(threadId, aiId, { model: event.model });
          if (event.type === "meta" && (event.attachments || event.web)) {
            patchMessage(threadId, aiId, { info: { attachments: event.attachments, web: event.web } });
          }
        } else if (event.type === "meta" && (event.attachments || event.web)) {
          patchMessage(threadId, aiId, { info: { attachments: event.attachments, web: event.web } });
        } else if (event.type === "sources" && Array.isArray(event.sources)) {
          const sources = event.sources.filter((source, index, items) =>
            source.type !== "attachment" || items.findIndex(other =>
              other.type === "attachment" && other.title === source.title) === index);
          patchMessage(threadId, aiId, { sources });
        }
      }, controller.signal);
      flushNow();
      patchMessage(threadId, aiId, { status: "done" });
    } catch (err) {
      flushNow();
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
              thread.id === threadId ? { ...thread, messages: markAttachmentsExpired(thread.messages) } : thread
            )),
          }));
        }
        setError(message);
        if (isSessionExpired(err) || err?.code === "INVALID_EMPLOYEE_ID") await onSessionCheck?.(rememberInterrupted);
      }
    } finally {
      if (abortRef.current === controller) {
        inFlight.current = null;
        abortRef.current = null;
        activeTurnRef.current = "";
        setStreaming(false);
        setStreamStatus("");
      }
      persist();
    }
  }

  function send(text) {
    const ready = pendingRef.current.filter((item) => item.status === "ready");
    const uploading = pendingRef.current.some((item) => item.status === "uploading");
    const question = String(text || "").trim() || (ready.length ? copy.defaultFileQuestion : "");
    if (!question || streaming || uploading || !ownerId) return;
    const now = Date.now();
    let thread = activeThread || createThread(now);
    const history = buildChatHistory(thread.messages, beta ? 12 : 8);
    const attachmentIds = [...new Set([...activeAttachmentIds(thread.messages), ...ready.map((item) => item.id)])].slice(-5);
    const aiId = newId("m");
    const userMessage = { id: newId("m"), role: "user", content: question, createdAt: now };
    if (ready.length) userMessage.attachments = ready.map((item) => ({ id: item.id, name: item.name, kind: item.kind, ocr: Boolean(item.ocr) }));
    thread = appendMessages(thread, [
      userMessage,
      { id: aiId, role: "assistant", content: "", status: "streaming", createdAt: now },
    ], now);
    if (!thread.title) thread = { ...thread, title: titleFromQuestion(question) };
    updateActive((s) => ({ ...upsertThread(s, thread), activeId: thread.id }));
    setDraft("");
    recallRef.current = IDLE;
    updatePending(() => []);
    persist();
    beginFollow();
    run(thread.id, aiId, { question, history, attachmentIds });
  }

  function regenerate() {
    if (streaming || !activeThread) return;
    const list = activeThread.messages;
    let index = list.length - 1;
    while (index >= 0 && list[index].role !== "user") index -= 1;
    if (index < 0) return;
    const question = list[index].content;
    const history = buildChatHistory(list.slice(0, index), beta ? 12 : 8);
    const aiId = newId("m");
    const now = Date.now();
    const thread = {
      ...activeThread,
      updatedAt: now,
      messages: [...list.slice(0, index + 1), { id: aiId, role: "assistant", content: "", status: "streaming", createdAt: now }],
    };
    updateActive((s) => ({ ...upsertThread(s, thread), activeId: thread.id }));
    persist();
    beginFollow();
    run(thread.id, aiId, { question, history, attachmentIds: activeAttachmentIds(list.slice(0, index + 1)) });
  }

  function stop() {
    followActiveRef.current = false;
    abortRef.current?.abort();
  }

  async function exportMessage(message, format) {
    if (exportBusy || !message.content || !ownerRef.current) return;
    setExportBusy(`${message.id}:${format}`);
    setExportError("");
    try {
      const { blob, filename } = await exportAnswer({
        format, content: message.content, title: activeThread?.title || "", employeeId: ownerRef.current,
      });
      saveBlob(blob, filename);
    } catch (err) {
      setExportError(formatExportError(err, language));
      if (isSessionExpired(err) || err?.code === "INVALID_EMPLOYEE_ID") await onSessionCheck?.(rememberInterrupted);
    } finally {
      setExportBusy("");
    }
  }

  async function shareWorkThread(thread) {
    if (!beta || !thread) return;
    const history = buildChatHistory(thread.messages);
    try {
      await window.navigator.clipboard.writeText(JSON.stringify(history, null, 2));
    } catch {
      setError(ja ? "履歴をコピーできませんでした。" : "Không sao chép được lịch sử Work.");
    }
  }

  function downloadWorkThread(thread) {
    if (!beta || !thread) return;
    const content = thread.messages
      .map(message => `${message.role === "user" ? copy.workUserLabel : copy.workAssistantLabel}:\n${message.content || ""}`)
      .join("\n\n");
    const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "meibook-work.txt";
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
  }

  async function copyMessage(message) {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopiedId(message.id);
      window.setTimeout(() => setCopiedId((current) => (current === message.id ? "" : current)), 1500);
    } catch {
      // Clipboard can be unavailable on insecure LAN origins.
    }
  }

  function commitRename(id) {
    updateActive((s) => renameThread(s, id, editingTitle));
    setEditingId("");
  }

  function removeThread(id) {
    if (streaming && currentStore.activeId === id) return;
    if (!window.confirm(copy.confirmRemove)) return;
    const doomed = currentStore.threads.filter((thread) => thread.id === id);
    const stillUsed = new Set(collectAttachmentIds(currentStore.threads.filter((thread) => thread.id !== id), []));
    for (const attachmentId of collectAttachmentIds(doomed, [])) {
      if (!stillUsed.has(attachmentId)) deleteChatAttachment(attachmentId, ownerRef.current);
    }
    updateActive((s) => deleteThread(s, id));
  }

  function clearWorkHistory() {
    if (!beta || streaming || !window.confirm(copy.workClear)) return;
    for (const attachmentId of collectAttachmentIds(workRef.current.threads, [])) {
      deleteChatAttachment(attachmentId, ownerRef.current);
    }
    updateWork(() => emptyStore(ownerRef.current));
    try { clearWorkStore(window.sessionStorage, ownerRef.current); } catch { /* blocked storage */ }
    setDraft("");
    setError("");
    setDrawerOpen(false);
  }

  function onComposerKeyDown(event) {
    // Do not act while a Japanese/Vietnamese IME is still composing.
    if (event.nativeEvent?.isComposing || event.keyCode === 229) return;
    if (event.key === "ArrowUp" || event.key === "ArrowDown") {
      const el = event.currentTarget;
      const browsing = recallRef.current.index !== -1;
      if (!wantsRecall({
        key: event.key, value: el.value, start: el.selectionStart, end: el.selectionEnd, browsing,
        shift: event.shiftKey, alt: event.altKey, ctrl: event.ctrlKey, meta: event.metaKey,
      })) return;
      const result = step(
        collectPrompts(currentStore.threads), recallRef.current,
        event.key === "ArrowUp" ? "up" : "down", el.value,
      );
      if (!result) return;
      event.preventDefault();
      recallRef.current = result.state;
      setDraft(result.value);
      window.requestAnimationFrame(() => {
        const box = textareaRef.current;
        if (!box) return;
        box.style.height = "auto";
        box.style.height = `${Math.min(box.scrollHeight, 200)}px`;
        box.setSelectionRange(result.value.length, result.value.length);
      });
      return;
    }
    if (event.key !== "Enter" || event.shiftKey) return;
    event.preventDefault();
    send(draft);
  }

  function onDraftChange(event) {
    recallRef.current = IDLE; // typing ends history browsing
    setDraft(event.target.value);
    const el = event.target;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }

  useEffect(() => {
    if (!draft && textareaRef.current) textareaRef.current.style.height = "auto";
  }, [draft]);

  const authed = Boolean(employee?.id && employee?.name);
  const lastAssistantIndex = (() => {
    for (let i = messages.length - 1; i >= 0; i -= 1) if (messages[i].role === "assistant") return i;
    return -1;
  })();
  const lastAssistant = lastAssistantIndex >= 0 ? messages[lastAssistantIndex] : null;
  const chatPresence = resolveChatPresence({
    streaming,
    streamStatus,
    draft,
    pending,
    error,
    exportError,
    lastAssistant,
    uploadingLabel: copy.uploading,
  });
  const hasVisibleError = Boolean(exportError) || lastAssistant?.status === "error";
  const ThemeIcon = theme === "dark" ? Moon : Sun;
  const hasMessages = messages.length > 0;
  const reveal = shouldReveal({ current: active && revealId === lastAssistant?.id, status: lastAssistant?.status, motion, reduced: prefersReducedMotion() });
  const beat = deriveLiveHeartbeat({ health, state: "ready", language });
  const footNote = beta
    ? [
        capabilities.web_search ? copy.workWebOn : copy.workWebOff,
        mmsReady ? copy.mmsOn : copy.mmsOff,
        copy.workNote,
      ].join(" · ")
    : copy.chatNote;
  const scopeSelectValue = isGuest ? "research" : workScope;
  const topicSelectValue = isGuest ? "general_affairs" : workTopic;
  const showTopic = beta && !isGuest && workScope === "research";
  const showChatModel = !beta && models.length > 1;
  const readyFiles = pending.some((item) => item.status === "ready");
  const uploadingFiles = pending.some((item) => item.status === "uploading");

  const composer = (
    <form className="chat-composer" onSubmit={(event) => { event.preventDefault(); send(draft); }}>
      {pending.length > 0 && (
        <ul className="chat-attach-row" aria-label={copy.attach}>
          {pending.map((item) => (
            <li key={item.localId} className={`chat-chip is-${item.status}`} title={item.error || item.name}>
              {item.status === "uploading"
                ? <Loader2 className="chat-spin" size={14} aria-hidden="true" />
                : item.kind === "image" ? <ImageIcon size={14} aria-hidden="true" /> : <FileText size={14} aria-hidden="true" />}
              <span className="chat-chip-name">{item.name}</span>
              <small>{item.status === "error" ? item.error : item.status === "uploading" ? copy.uploading : `${humanSize(item.size)}${item.ocr ? ` · ${copy.ocrTag}` : ""}`}</small>
              <button type="button" onClick={() => removePending(item.localId)} aria-label={`${copy.removeFile}: ${item.name}`}>
                <X size={13} aria-hidden="true" />
              </button>
            </li>
          ))}
        </ul>
      )}
      <div
        className="chat-composer-box"
        data-composing={String(Boolean(draft.trim()))}
        style={{ "--typing-energy": Math.min(1, draft.length / 120) }}
      >
        <textarea
          ref={textareaRef}
          value={draft}
          rows={1}
          maxLength={4000}
          placeholder={copy.placeholder}
          aria-label={copy.placeholder}
          onChange={onDraftChange}
          onKeyDown={onComposerKeyDown}
          onPaste={onPaste}
          autoFocus
        />
        <div className="chat-composer-bar">
          <div className="chat-composer-options">
            {canFiles && (
              <>
                <input
                  ref={fileInputRef}
                  type="file"
                  multiple
                  hidden
                  accept={acceptAttr({ vision: canVision })}
                  onChange={(event) => { addFiles(event.target.files); event.target.value = ""; }}
                />
                <button type="button" className="chat-icon-btn chat-attach" onClick={() => fileInputRef.current?.click()} aria-label={copy.attach} title={copy.attach}>
                  <Paperclip size={18} aria-hidden="true" />
                </button>
              </>
            )}
            {beta && (
              <select
                className="chat-option-select"
                value={scopeSelectValue}
                disabled={streaming || isGuest}
                aria-label={copy.workScope}
                title={copy.workScope}
                onChange={event => setWorkScope(event.target.value)}
              >
                {!isGuest && <option value="all">{copy.workScopeAll}</option>}
                {!isGuest && <option value="company">{copy.workScopeCompany}</option>}
                <option value="research">{isGuest ? (ja ? "公開資料・ウェブ" : "Tài liệu công khai và web") : copy.workScopeResearch}</option>
              </select>
            )}
            {showTopic && (
              <select
                className="chat-option-select"
                value={topicSelectValue}
                disabled={streaming || isGuest}
                aria-label={copy.workResearchTopic}
                title={copy.workResearchTopic}
                onChange={event => setWorkTopic(event.target.value)}
              >
                {[...RESEARCH_TOPICS, ...(!isGuest ? [["all", "Tất cả tài liệu", "すべての資料"]] : [])].map(([id, vi, jp]) => (
                  <option key={id} value={id}>{ja ? jp : vi}</option>
                ))}
              </select>
            )}
            {beta && workModels.length > 0 && (
              <select
                className="chat-option-select chat-model-select"
                value={activeModelId}
                disabled={streaming}
                aria-label={copy.workModel}
                title={copy.workModel}
                onChange={event => chooseModel(event.target.value)}
              >
                {workModels.map(item => (
                  <option key={item.id} value={item.id}>{item.label}</option>
                ))}
              </select>
            )}
            {showChatModel && (
              <select
                className="chat-option-select chat-model-select"
                value={activeModelId}
                onChange={(event) => chooseModel(event.target.value)}
                disabled={streaming}
                aria-label={copy.modelLabel}
                title={copy.modelLabel}
              >
                {models.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
              </select>
            )}
          </div>
          {streaming ? (
            <button type="button" className="chat-send is-stop" onClick={stop} aria-label={copy.stop} title={copy.stop}>
              <Square size={14} fill="currentColor" aria-hidden="true" />
            </button>
          ) : (
            <button
              type="submit"
              className="chat-send"
              disabled={(!draft.trim() && !readyFiles) || uploadingFiles}
              aria-label={copy.send}
              title={copy.send}
            >
              <ArrowUp size={18} aria-hidden="true" />
            </button>
          )}
        </div>
      </div>
      {exportError && <p className="chat-flag is-error" role="alert">{exportError}</p>}
    </form>
  );

  return (
    <div
      className={`chat-surface ${authed ? "" : "is-signed-out"}`}
      hidden={!active || (isGuest && !beta)}
      data-chat-surface
      data-mode={beta ? "work" : "chat"}
      data-agent-state={chatPresence.state}
      data-motion={String(motion)}
    >
      {authed && <aside className={`chat-sidebar ${collapsed ? "is-collapsed" : ""} ${drawerOpen ? "is-open" : ""}`} aria-label={beta ? copy.work : copy.chat}>
        <div className="chat-sidebar-top">
          <button type="button" className="chat-new" onClick={startNewChat} disabled={streaming} title={`${copy.newChat} (Ctrl Shift O)`}>
            <Plus size={18} aria-hidden="true" />
            <span className="chat-label">{copy.newChat}</span>
          </button>
          <button
            type="button"
            className="chat-icon-btn chat-collapse"
            onClick={() => setCollapsed((value) => !value)}
            aria-label={collapsed ? copy.expand : copy.collapse}
            title={collapsed ? copy.expand : copy.collapse}
          >
            <PanelLeft size={18} aria-hidden="true" />
          </button>
          <button type="button" className="chat-icon-btn chat-drawer-close" onClick={() => setDrawerOpen(false)} aria-label={copy.close}>
            <X size={18} aria-hidden="true" />
          </button>
        </div>

        <label className="chat-search">
          <Search size={15} aria-hidden="true" />
          <input
            ref={searchRef}
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder={copy.search}
            aria-label={copy.search}
          />
          <kbd>{copy.searchHint}</kbd>
        </label>

        <nav className="chat-history" aria-label={beta ? copy.work : copy.chat}>
          {groups.length === 0 ? (
            query ? <p className="chat-empty-note">{copy.noMatch}</p> : null
          ) : groups.map((group) => (
            <section key={group.key}>
              <h2>{copy.groups[group.key]}</h2>
              <ul>
                {group.threads.map((thread) => (
                  <li key={thread.id} className={thread.id === currentStore.activeId ? "is-active" : ""}>
                    {editingId === thread.id ? (
                      <input
                        className="chat-rename"
                        value={editingTitle}
                        autoFocus
                        onChange={(event) => setEditingTitle(event.target.value)}
                        onBlur={() => commitRename(thread.id)}
                        onKeyDown={(event) => {
                          if (event.key === "Enter" && !event.nativeEvent?.isComposing) commitRename(thread.id);
                          if (event.key === "Escape") setEditingId("");
                        }}
                        aria-label={copy.rename}
                      />
                    ) : (
                      <>
                        <button
                          type="button"
                          className="chat-thread"
                          onClick={() => openThread(thread.id)}
                          title={thread.title}
                          aria-current={thread.id === currentStore.activeId ? "true" : undefined}
                        >
                          <MessageSquare size={15} aria-hidden="true" />
                          <span className="chat-label">{thread.title || copy.newChat}</span>
                        </button>
                        <ChatMenu
                          label={copy.threadMenu}
                          className="chat-thread-actions"
                          buttonClassName="chat-thread-more"
                          trigger={<MoreHorizontal size={16} aria-hidden="true" />}
                        >
                          <MenuItem icon={Pencil} onClick={() => { setEditingId(thread.id); setEditingTitle(thread.title); }}>{copy.rename}</MenuItem>
                          {beta && <MenuItem icon={Share2} onClick={() => shareWorkThread(thread)}>{copy.workShare}</MenuItem>}
                          {beta && <MenuItem icon={Download} onClick={() => downloadWorkThread(thread)}>{copy.workExport}</MenuItem>}
                          <MenuItem icon={Trash2} danger onClick={() => removeThread(thread.id)}>{copy.remove}</MenuItem>
                        </ChatMenu>
                      </>
                    )}
                  </li>
                ))}
              </ul>
            </section>
          ))}
        </nav>

        {showPasswordReminder(employee) && onChangePassword && (
          <button type="button" className="password-reminder" title={copy.changePassword}
            aria-label={copy.changePassword} onClick={onChangePassword}>
            <AlertTriangle size={16} aria-hidden="true" />
            <span className="chat-label">{ja ? "初期パスワードを変更してください" : "Hãy đổi mật khẩu"}</span>
          </button>
        )}
        <div className="chat-sidebar-footer">
          {authed && (
            <AccountMenu
              copy={copy}
              language={language}
              employee={employee}
              isGuest={isGuest}
              motion={motion}
              adminAccess={adminAccess}
              canChangePassword={Boolean(onChangePassword) && !isGuest}
              onCycleLanguage={onCycleLanguage}
              onMotionChange={onMotionChange}
              onChangePassword={onChangePassword}
              onLogout={onLogout}
              onClearWork={beta ? clearWorkHistory : undefined}
            />
          )}
        </div>
      </aside>}
      {authed && drawerOpen && <div className="chat-backdrop" role="presentation" onClick={() => setDrawerOpen(false)} />}

      <main
        className="chat-main"
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        onDrop={onDrop}
      >
        {dragActive && canFiles && (
          <div className="chat-drop" aria-hidden="true">
            <Paperclip size={28} />
            <span>{copy.drop}</span>
          </div>
        )}
        <header className="chat-topbar">
          <button type="button" className="chat-icon-btn chat-menu" onClick={() => setDrawerOpen(true)} aria-label={copy.menu}>
            <Menu size={19} aria-hidden="true" />
          </button>
          {health !== "online" && (
            <span className={`chat-health tone-${beat.tone}`} role="status">
              <span className="chat-health-dot" aria-hidden="true" />
              {beat.label}
            </span>
          )}
          <div className="surface-dock">
            {!authed && (
              <button type="button" className="chat-lang-btn" onClick={onCycleLanguage} aria-label={copy.language} title={copy.language}>
                {language === "ja" ? "JA" : "VI"}
              </button>
            )}
            <button
              type="button"
              className="icon-button header-tool theme-toggle"
              onClick={onCycleTheme}
              aria-label={t("common.interfaceAria", { theme: t(`theme.${theme}`) })}
              title={t("common.interfaceTitle", { theme: t(`theme.${theme}`) })}
            >
              <ThemeIcon size={18} aria-hidden="true" />
            </button>
            {authed && (
              <div className="surface-switch" role="group" aria-label="Chat / Work">
                <button
                  type="button"
                  className={!beta ? "is-active" : ""}
                  aria-pressed={!beta}
                  disabled={isGuest}
                  onClick={() => { if (beta) onOpenChat?.(); }}
                >
                  {copy.chat}
                </button>
                <button
                  type="button"
                  className={beta ? "is-active" : ""}
                  aria-pressed={beta}
                  disabled={!beta && !onOpenBeta}
                  onClick={() => { if (!beta) onOpenBeta?.(); }}
                >
                  {copy.work}
                </button>
              </div>
            )}
          </div>
        </header>

        {!authed ? (
          <div className="chat-scroll chat-login">{loginView}</div>
        ) : (
          <div
            className={`chat-stage agent-workspace ${hasMessages ? "has-conversation" : "is-welcome"}`}
            data-motion={String(motion)}
            data-agent-state={chatPresence.state}
          >
            <AgentStatus presence={chatPresence} language={language} />
            {active && (
              <RoamingRobot
                state={chatPresence.state}
                motion={motion}
                hasConversation={hasMessages}
                hasError={hasVisibleError}
                previewOpen={false}
              />
            )}
            <div className="chat-scroll-wrap">
              <div className="chat-scroll" ref={scrollRef} onScroll={handleScroll} data-has-messages={hasMessages}>
                {!hasMessages ? (
                  <div className="chat-welcome">
                    <div className="agent-presence stage agent-mode-chat" data-state={chatPresence.state}>
                      <div className="agent-stage-visual" data-robot-anchor="home" aria-hidden="true">
                        <NeuralCore kind="dock" state={chatPresence.state} motion={motion} />
                        <span className="agent-orbit" />
                      </div>
                      <h1 className="agent-headline">{isGuest ? copy.greeting : fill(copy.greetingNamed, { name: employee.name })}</h1>
                    </div>
                  </div>
                ) : (
                  <div className="chat-thread-view" role="log" aria-live="off">
                    {messages.map((message, index) => (
                      message.role === "user" ? (
                        <div key={message.id} className="chat-msg chat-msg-user">
                          <div className="chat-user-stack">
                            {message.attachments?.length ? (
                              <ul className="chat-attach-row is-sent">
                                {message.attachments.map((file) => (
                                  <li key={file.id} className={`chat-chip ${file.expired ? "is-expired" : ""}`} title={file.name}>
                                    {file.kind === "image" ? <ImageIcon size={14} aria-hidden="true" /> : <FileText size={14} aria-hidden="true" />}
                                    <span className="chat-chip-name">{file.name}</span>
                                    {file.expired ? <small>{copy.expiredFile}</small> : file.ocr ? <small>{copy.ocrTag}</small> : null}
                                  </li>
                                ))}
                              </ul>
                            ) : null}
                            <div className="chat-bubble">{message.content}</div>
                          </div>
                        </div>
                      ) : (
                        <div
                          key={message.id}
                          className="chat-msg chat-msg-ai"
                          data-status={message.status || "done"}
                          data-latest={index === lastAssistantIndex ? "true" : undefined}
                        >
                          <span className="message-avatar chat-ai-avatar" aria-hidden="true">
                            <Bot size={18} aria-hidden="true" />
                          </span>
                          <div className="chat-ai-body">
                            {message.content && message.id === revealId ? (
                              <AnswerReveal content={message.content} enabled={reveal} onGrow={onAnswerGrowth} language={language}>
                                <ChatMarkdown content={message.content} />
                              </AnswerReveal>
                            ) : message.content ? <div className="chat-prose"><ChatMarkdown content={message.content} /></div> : null}
                            {message.status === "streaming" && !message.content && <p className="chat-thinking">{streamStatus || copy.thinking}</p>}
                            {describeMeta(message.info, language).map((line) => (
                              <p key={line} className="chat-info">{line}</p>
                            ))}
                            {message.sources?.length ? (
                              <details className="chat-sources" open={!beta}>
                                <summary className="chat-sources-title"><ExternalLink size={14} aria-hidden="true" /> {copy.sources} ({message.sources.length})</summary>
                                <ol>{message.sources.map((src, number) => (
                                  <li key={`${src.title}-${number}`}>
                                    {beta && src.file ? (
                                      <button type="button" onClick={() => onOpenSource?.(src)}>{src.title}</button>
                                    ) : /^https?:\/\//i.test(src.url || "") ? (
                                      <a href={src.url} target="_blank" rel="noopener noreferrer">{src.title} <em>{sourceHost(src.url)}</em></a>
                                    ) : <span>{src.title}</span>}
                                    {beta && src.preview && <p>{src.preview}</p>}
                                  </li>
                                ))}</ol>
                              </details>
                            ) : null}
                            {message.status === "stopped" && <p className="chat-flag">{copy.stopped}</p>}
                            {message.status === "interrupted" && <p className="chat-flag">{copy.interrupted}</p>}
                            {message.status === "error" && <p className="chat-flag is-error" role="alert">{message.error || error}</p>}
                            {message.status !== "streaming" && (
                              <div className="chat-msg-actions">
                                {message.model ? <span className="chat-model-tag" title={`${copy.modelLabel}: ${message.model}`} aria-label={`${copy.modelLabel}: ${message.model}`}>ⓘ</span> : null}
                                {message.content ? (
                                  <button type="button" className="chat-action-btn" onClick={() => copyMessage(message)} aria-label={copy.copy} title={copy.copy}>
                                    {copiedId === message.id ? <Check size={15} aria-hidden="true" /> : <Copy size={15} aria-hidden="true" />}
                                    <span>{copiedId === message.id ? copy.copied : copy.copy}</span>
                                  </button>
                                ) : null}
                                {canExport && message.content && message.status !== "error" ? (
                                  <ExportMenu
                                    locked={Boolean(exportBusy)}
                                    label={copy.download}
                                    exportingLabel={copy.exporting}
                                    busyFormat={exportBusy.startsWith(`${message.id}:`) ? exportBusy.split(":")[1] : ""}
                                    onSelect={(format) => exportMessage(message, format)}
                                    items={[
                                      { format: "docx", label: copy.exportWord, tip: copy.exportWordTip, Icon: FileText },
                                      { format: "pdf", label: copy.exportPdf, tip: copy.exportPdfTip, Icon: FileType },
                                      { format: "pptx", label: copy.exportPptx, tip: copy.exportPptxTip, Icon: Presentation },
                                      ...(hasMarkdownTable(message.content)
                                        ? [{ format: "xlsx", label: copy.exportExcel, tip: copy.exportExcelTip, Icon: FileSpreadsheet }]
                                        : []),
                                    ]}
                                  />
                                ) : null}
                                {index === lastAssistantIndex && !streaming && (
                                  <button type="button" className="chat-action-btn" onClick={regenerate} aria-label={copy.regenerate} title={copy.regenerate}>
                                    <RefreshCw size={15} aria-hidden="true" />
                                    <span>{copy.regenerate}</span>
                                  </button>
                                )}
                              </div>
                            )}
                          </div>
                        </div>
                      )
                    ))}
                  </div>
                )}
              </div>
              {showJump && hasMessages && (
                <button type="button" className="chat-jump" onClick={() => { jumpShownRef.current = false; scrollToEnd("smooth"); setShowJump(false); }} aria-label={copy.scrollDown} title={copy.scrollDown}>
                  <ArrowDown size={17} aria-hidden="true" />
                </button>
              )}
            </div>

            <div className="chat-dock">
              {composer}
              {!hasMessages && (
                <div className="chat-suggestions" role="group" aria-label={copy.chat}>
                  {copy.suggestions.map((item, idx) => {
                    const SuggestionIcon = SUGGESTION_ICONS[item.key] || MessageSquare;
                    return (
                      <button
                        key={item.label}
                        type="button"
                        className="task-card chat-suggest"
                        data-task-index={idx}
                        onClick={() => { setDraft(item.prompt); textareaRef.current?.focus(); }}
                      >
                        <SuggestionIcon size={15} aria-hidden="true" />
                        <span>{item.label}</span>
                      </button>
                    );
                  })}
                </div>
              )}
              <p className="chat-foot">{footNote}{!beta && canWeb ? ` ${copy.webNote}` : ""}</p>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
