import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  WORK_LEGACY_KEY,
  clearWorkStore,
  readWorkStore,
  splitToolSteps,
  workStoreKey,
  writeWorkStore,
} from "../src/chat/work-helpers.js";

const read = (path) => readFileSync(new URL(path, import.meta.url), "utf8");
const workspace = () => read("../src/chat/ChatWorkspace.jsx");
const css = () => read("../src/chat/chat.css");

function memoryStorage(initial = {}) {
  const data = new Map(Object.entries(initial));
  return {
    getItem: (key) => (data.has(key) ? data.get(key) : null),
    setItem: (key, value) => data.set(key, String(value)),
    removeItem: (key) => data.delete(key),
  };
}

// Guard against the Work model selector referencing an undeclared identifier,
// which makes React unmount the entire app when the user opens Work.
test("Work model selector uses the model catalog", () => {
  const source = workspace();
  assert.match(source, /const workModels\s*=/);
  assert.doesNotMatch(source, /\bworkBetaModels\b/);
  assert.match(source, /workModels\.map\(item\s*=>/);
});

test("Work icons are imported before rendering", () => {
  const source = workspace();
  const lucideImports = source.match(/import\s*\{([\s\S]*?)\}\s*from\s*["']lucide-react["']/)?.[1];
  assert.ok(lucideImports);
  assert.doesNotMatch(source, /workFilesRef|setWorkWeb|work-web-toggle| · CHECKED/);
  assert.match(source, /onOpenSource,/);
  assert.match(source, /buildWorkPayload\(\{[^}]*attachmentIds,/);
  assert.match(lucideImports, /\bExternalLink\b/);
  // Every component rendered in JSX must be imported or declared in the file.
  const imported = new Set();
  for (const match of source.matchAll(/import\s+([\s\S]*?)\s+from\s+["'][^"']+["']/g)) {
    for (const name of match[1].replace(/[{}]/g, ",").split(",")) {
      const alias = name.trim().split(/\s+as\s+/).pop();
      if (alias) imported.add(alias);
    }
  }
  for (const match of source.matchAll(/(?:const|function)\s+([A-Z]\w*)\b/g)) imported.add(match[1]);
  const used = new Set([...source.matchAll(/<([A-Z][A-Za-z0-9]*)\b/g)].map((match) => match[1]));
  for (const name of used) assert.ok(imported.has(name), `${name} must be imported or declared`);
});

test("unified Chat / Work drops the obsolete Work switch, beta label and login coupling", () => {
  const source = workspace();
  assert.doesNotMatch(source, /workModes|onOpenWork|workOpen|chat-work-section|chat-work-list/);
  assert.doesNotMatch(source, /EmployeeLogin|employeeCodeInput|verifyEmployeeCode|googleLogin/);
  assert.doesNotMatch(source, /Work β|work-beta-scope|work-beta-actions/);
  assert.match(source, /\{loginView\}/);
  assert.match(source, /\bloginView = null,/);
  assert.match(source, /beta = false,/);
  assert.match(source, /onOpenBeta,/);
  assert.match(source, /onOpenChat,/);
});

test("header keeps only theme and Chat/Work, language only when signed out", () => {
  const source = workspace();
  assert.match(source, /t\(`theme\.\$\{theme\}`\)/);
  assert.match(source, /className="surface-dock"/);
  assert.match(source, /className="surface-switch"/);
  // Status is shown only when something is wrong, never while online.
  assert.match(source, /health !== "online"/);
  assert.doesNotMatch(source, /<MotionToggle/);
  assert.doesNotMatch(source, /chat-source(?!s)/);
  const header = source.slice(source.indexOf('<header className="chat-topbar"'), source.indexOf("</header>"));
  assert.match(header, /!authed/);
  assert.match(header, /onCycleLanguage/);
});

test("account menu owns language, motion, password, survey and logout", () => {
  const source = workspace();
  assert.match(source, /onSessionCheck,/);
  assert.match(source, /onChangePassword,/);
  assert.match(source, /<AccountMenu/);
  const menu = read("../src/chat/AccountMenu.jsx");
  for (const token of ["onCycleLanguage", "onMotionChange", "onLogout", "onChangePassword", "qaSurveyHref", "canChangePassword"]) {
    assert.match(menu, new RegExp(token));
  }
  // Signed-in password change is independent of mail availability.
  assert.match(source, /canChangePassword=\{Boolean\(onChangePassword\) && !isGuest\}/);
});

test("menus are accessible popovers rendered inside the chat surface", () => {
  const menu = read("../src/chat/ChatMenu.jsx");
  assert.match(menu, /aria-haspopup="menu"/);
  assert.match(menu, /aria-expanded=\{open\}/);
  assert.match(menu, /role="menu"/);
  assert.match(menu, /Escape/);
  assert.match(menu, /createPortal/);
  assert.match(menu, /\.chat-surface/);
  const exportMenu = read("../src/chat/ExportMenu.jsx");
  assert.match(exportMenu, /ChatMenu/);
  assert.match(exportMenu, /data-export=/);
});

test("composer carries Work scope, topic and model; sidebar is history only", () => {
  const source = workspace();
  const composerStart = source.indexOf("const composer = (");
  assert.ok(composerStart > 0);
  const composer = source.slice(composerStart, source.indexOf("return (", composerStart));
  assert.match(composer, /workScope/);
  assert.match(composer, /setWorkTopic/);
  assert.match(composer, /chat-model-select/);
  assert.match(composer, /workModels\.map\(item\s*=>/);
  const sidebar = source.slice(source.indexOf("<aside"), source.indexOf("</aside>"));
  assert.doesNotMatch(sidebar, /workScope|workModels|<select/);
  assert.match(sidebar, /ChatMenu/);
  assert.match(css(), /--chat-sidebar-w:\s*244px/);
});

test("welcome is minimal: robot, composer, four flat chips, no duplicate copy", () => {
  const source = workspace();
  assert.match(source, /RoamingRobot/);
  assert.match(source, /NeuralCore/);
  assert.match(source, /data-robot-anchor="home"/);
  assert.doesNotMatch(source, /trackCardSpotlight|resetCardSpotlight|spotlightVars|onPointerMove/);
  assert.doesNotMatch(source, /attachHint|chat-notice|presenceHint|agent-presence-label/);
  const welcome = source.slice(source.indexOf('className="chat-welcome"'));
  assert.ok(welcome.indexOf("agent-stage-visual") < welcome.indexOf("{composer}"));
  assert.ok(welcome.indexOf("{composer}") < welcome.indexOf("chat-suggestions"));
  assert.match(css(), /\.chat-suggestions \.chat-suggest\.task-card:hover[^{]*,[^{]*\{[^}]*transform:\s*none/);
  // External model / privacy disclosures stay.
  assert.match(source, /webNote/);
  assert.match(source, /className="chat-foot"/);
});

test("answers use an export dropdown and fold completed tool steps", () => {
  const source = workspace();
  assert.match(source, /<ExportMenu/);
  assert.doesNotMatch(source, /data-export=/);
  assert.match(source, /<ToolSteps/);
  const steps = read("../src/chat/ToolSteps.jsx");
  assert.match(steps, /<details/);
  assert.match(steps, /is-warning/);
});

test("Work history is namespaced by employee and cleared on identity change", () => {
  const source = workspace();
  assert.doesNotMatch(source, /["']work-beta["']|meibook-work-beta-v1/);
  assert.match(source, /readWorkStore\(/);
  assert.match(source, /clearWorkStore\(/);
  assert.match(source, /writeWorkStore\(/);
});

test("mobile layout keeps menus and composer reachable", () => {
  const sheet = css();
  assert.match(sheet, /@media \(max-width: 900px\)/);
  assert.match(sheet, /\.chat-composer-bar/);
  assert.match(sheet, /min-height:\s*44px/);
  assert.match(sheet, /env\(safe-area-inset-bottom/);
  assert.doesNotMatch(sheet, /\.work-beta-scope|\.work-beta-actions/);
});

test("work store key is per employee and legacy key is distinct", () => {
  assert.equal(workStoreKey("123456"), "meibook-work-v2:123456");
  assert.equal(workStoreKey(""), "");
  assert.notEqual(workStoreKey("123456"), workStoreKey("654321"));
  assert.notEqual(workStoreKey("123456"), WORK_LEGACY_KEY);
});

test("work history round-trips only for its own employee", () => {
  const storage = memoryStorage();
  const store = {
    version: 1, owner: "123456", activeId: "t1",
    threads: [{ id: "t1", title: "x", createdAt: 1, updatedAt: 2, messages: [{ id: "m", role: "user", content: "hi" }] }],
  };
  writeWorkStore(storage, "123456", store);
  assert.equal(readWorkStore(storage, "123456").threads.length, 1);
  assert.equal(readWorkStore(storage, "123456").activeId, "t1");
  // Another employee never sees it, and an empty owner reads nothing.
  assert.equal(readWorkStore(storage, "654321").threads.length, 0);
  assert.equal(readWorkStore(storage, "").threads.length, 0);
  // A payload whose embedded owner does not match its key is rejected and removed.
  storage.setItem(workStoreKey("777777"), JSON.stringify({ ...store, owner: "123456" }));
  assert.equal(readWorkStore(storage, "777777").threads.length, 0);
  assert.equal(storage.getItem(workStoreKey("777777")), null);
});

test("work history marks interrupted streams and is wiped on logout", () => {
  const storage = memoryStorage({ [WORK_LEGACY_KEY]: "{}" });
  writeWorkStore(storage, "123456", {
    version: 1, owner: "123456", activeId: "t1",
    threads: [{ id: "t1", messages: [{ id: "a", role: "assistant", content: "x", status: "streaming" }] }],
  });
  assert.equal(readWorkStore(storage, "123456").threads[0].messages[0].status, "interrupted");
  clearWorkStore(storage, "123456");
  assert.equal(storage.getItem(workStoreKey("123456")), null);
  assert.equal(storage.getItem(WORK_LEGACY_KEY), null);
  assert.equal(readWorkStore(storage, "123456").threads.length, 0);
  // Corrupt JSON is dropped; blocked storage never throws.
  storage.setItem(workStoreKey("1"), "{oops");
  assert.equal(readWorkStore(storage, "1").threads.length, 0);
  assert.doesNotThrow(() => readWorkStore(null, "1"));
  assert.doesNotThrow(() => writeWorkStore(null, "1", {}));
  assert.doesNotThrow(() => clearWorkStore(null, "1"));
});

test("tool steps: completed ones fold, anything else stays a warning", () => {
  const { done, warnings } = splitToolSteps([
    { name: "hr_directory", status: "VERIFIED" },
    { name: "mes_data", status: "NOT_FOUND" },
    { name: "wms_inventory", status: "ERROR" },
    { name: "web_search", status: "VERIFIED" },
    { name: "research_docs" },
  ]);
  assert.deepEqual(done.map((item) => item.name), ["hr_directory", "web_search"]);
  assert.deepEqual(warnings.map((item) => item.name), ["mes_data", "wms_inventory", "research_docs"]);
  assert.deepEqual(splitToolSteps(undefined), { done: [], warnings: [] });
});
