import assert from "node:assert/strict";
import test from "node:test";
import {
  changePassword, isSessionExpired, normalizeCode, passwordError, showPasswordReminder, confirmPasswordReset, insecureLanOrigin, isInitialPassword, requestPasswordReset, secureLanUrl, loginWithPassword, logoutPasswordSession, validateNewPassword,
} from "../src/password-login.js";

test("initial password is exactly six digits", () => {
  assert.equal(isInitialPassword(" 123456 "), true);
  for (const v of ["", "12345", "1234567", "12a456"]) assert.equal(isInitialPassword(v), false);
});

test("new password rules", () => {
  assert.equal(validateNewPassword("short", "short"), "TOO_SHORT");
  assert.equal(validateNewPassword("a-long-password-1", "different-long-1"), "MISMATCH");
  assert.equal(validateNewPassword("a-long-password-1", "a-long-password-1"), "");
});

test("login posts credentials with the CSRF-safe header and cookie mode", async () => {
  let request;
  const data = await loginWithPassword(" a@meiko.vn ", "secret", async (url, options) => {
    request = { url, options };
    return { ok: true, json: async () => ({ employee: { id: "1" } }) };
  });
  assert.equal(request.url, "/auth/password/login");
  assert.equal(request.options.credentials, "same-origin");
  assert.equal(request.options.headers["X-Requested-With"], "employee-password-auth");
  assert.deepEqual(JSON.parse(request.options.body), { identifier: "a@meiko.vn", password: "secret" });
  assert.equal(data.employee.id, "1");
});

test("failed login exposes only status", async () => {
  await assert.rejects(
    loginWithPassword("a@meiko.vn", "x", async () => ({ ok: false, status: 401, json: async () => ({ detail: "private" }) })),
    (error) => error.status === 401 && !String(error.message).includes("private"),
  );
});

test("only employees still using the initial password get the sidebar reminder", () => {
  assert.equal(showPasswordReminder({ id: "001234", initial_password: true }), true);
  assert.equal(showPasswordReminder({ id: "001234", initial_password: false }), false);
  assert.equal(showPasswordReminder({ id: "000000", initial_password: true }), false);
  assert.equal(showPasswordReminder(null), false);
});

test("logout refreshes CSRF then posts it", async () => {
  const calls = [];
  await logoutPasswordSession(async (url, options) => {
    calls.push([url, options?.headers?.["X-CSRF-Token"]]);
    return { ok: true, json: async () => ({ csrf_token: "tok" }) };
  });
  assert.deepEqual(calls, [["/auth/password/session", undefined], ["/auth/password/logout", "tok"]]);
});

test("reset request and confirm post the expected bodies", async () => {
  const bodies = [];
  const fake = async (url, options) => { bodies.push([url, JSON.parse(options.body)]); return { ok: true, json: async () => ({}) }; };
  await requestPasswordReset(" a@meiko.vn ", fake);
  await confirmPasswordReset("a@meiko.vn", " 123 456 ", "a-long-password-1", fake);
  assert.deepEqual(bodies, [
    ["/auth/password/reset/request", { identifier: "a@meiko.vn" }],
    ["/auth/password/reset/confirm", { identifier: "a@meiko.vn", code: "123456", new_password: "a-long-password-1" }],
  ]);
});

test("plain HTTP on a LAN host is flagged and gets an https URL", () => {
  assert.equal(insecureLanOrigin({ protocol: "http:", hostname: "192.168.10.20" }), true);
  assert.equal(insecureLanOrigin({ protocol: "http:", hostname: "localhost" }), false);
  assert.equal(insecureLanOrigin({ protocol: "https:", hostname: "192.168.10.20" }), false);
  assert.equal(secureLanUrl({ hostname: "192.168.10.20", pathname: "/" }), "https://192.168.10.20:8443/");
});

test("login errors never start a required password change", () => {
  assert.equal(passwordError({status:401}), "failed");
  assert.equal(passwordError({status:403}), "origin");
  assert.equal(passwordError({status:429}), "limited");
  assert.equal(passwordError(new TypeError()), "network");
});

test("login rejects employee IDs and non-company domains before sending credentials", async () => {
  for (const id of ["001234", "name@meiko.vn.example", "a@other.vn"]) {
    await assert.rejects(loginWithPassword(id, "x", () => assert.fail("unexpected request")), {code:"INVALID_EMAIL"});
  }
  let body;
  await loginWithPassword(" a@meiko.vn ", "x", async (_url, options) => {
    body = JSON.parse(options.body); return { ok: true, json: async () => ({}) };
  });
  assert.equal(body.identifier, "a@meiko.vn");
  assert.equal(normalizeCode("12 34-56"), "123456");
});

test("reset errors expose actionable states and wait time", async () => {
  assert.equal(passwordError({ status: 400, code: "CODE_EXPIRED" }), "codeExpired");
  assert.equal(passwordError({ status: 503, code: "RESET_MAIL_FAILED" }), "mailFailed");
  await assert.rejects(
    loginWithPassword("a@meiko.vn", "b", async () => ({ ok: false, status: 429, json: async () => ({ detail: { retry_after: 31 } }) })),
    (error) => error.retryAfter === 31 && passwordError(error) === "limited",
  );
});

test("signed-in password change uses CSRF and only expired sessions request sign-in", async () => {
  const calls = [];
  await changePassword("old", "new-long-password", async (url, options) => {
    calls.push([url, options?.headers?.["X-CSRF-Token"], options?.body && JSON.parse(options.body)]);
    return { ok: true, json: async () => ({ csrf_token: "tok" }) };
  });
  assert.deepEqual(calls, [
    ["/auth/password/session", undefined, undefined],
    ["/auth/password/change", "tok", { password: "old", new_password: "new-long-password" }],
  ]);
  assert.equal(isSessionExpired({ status: 401 }), true);
  assert.equal(isSessionExpired({ status: 401, code: "AUTH_REQUIRED" }), true);
  assert.equal(isSessionExpired({ status: 403, code: "INVALID_EMPLOYEE_ID" }), false);
});

test("expired drafts survive only for the same employee and surface", async () => {
  const { saveDraft, takeDraft } = await import("../src/session-draft.js");
  const data = new Map();
  const storage = { getItem:k=>data.get(k), setItem:(k,v)=>data.set(k,v), removeItem:k=>data.delete(k) };
  saveDraft(storage,"one",true,"demo",true);
  assert.equal(takeDraft(storage,"one",false),null);
  assert.deepEqual(takeDraft(storage,"one",true),{text:"demo", files:true});
  assert.equal(takeDraft(storage,"one",true),null);
  saveDraft(storage,"one",true,"demo",false);
  assert.equal(takeDraft(storage,"two",true),null);
  assert.equal(takeDraft(storage,"one",true),null);
  saveDraft(storage,"one",false,"demo",false);
  assert.equal(takeDraft(storage,"000000",false),null);
  assert.equal(takeDraft(storage,"one",false),null);
});
