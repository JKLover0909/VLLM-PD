# MMS Agent API Contract (Frontend Integration)

**Audience:** Backend developer implementing the MMS agent API for the Meibook Dev UI.

**Status:** Frontend shell and mocked end-to-end behavior exist. The real MMS backend does not yet exist in Meibook. This document specifies only the contract the current UI consumes; it does not prescribe MMS database tables, business rules, or upstream agent internals.

## 1. Scope

The MMS mode is a new maintenance-management Q&A module, separate from the existing `msm` mode (measurement-device calibration / MSA). The frontend exposes four starter questions:

1. List equipment needing maintenance this week.
2. Open equipment incidents requiring action.
3. This month's periodic maintenance schedule by production line.
4. Repair history and replacement parts.

The UI supports Vietnamese and Japanese. Starter questions and UI labels are already localized. The backend receives the user's submitted question and `ui_language`; it should answer in the requested UI language unless the MMS product owner specifies otherwise.

**Not in this initial contract:** create/update work orders, approve requests, change equipment records, upload documents, structured confirmation cards, or direct SQL access from the frontend. This is read-only Q&A. Any future write action must have a separately reviewed preview/confirm contract and must not be inferred from ordinary Q&A.

## 2. Base URL and routes

The frontend calls these same-origin routes on the Meibook API:

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Advertise MMS readiness using the response field below. |
| `POST` | `/mms/query/stream` | Submit a question and stream status, answer tokens, and completion. |
| `POST` | `/mms/query/stop` | Ask the upstream MMS agent to stop the active generation for a session. |

The backend should mount the MMS router under `/mms`, following the existing `/msm` and `/abnormal` router pattern. No new public credential or direct browser-to-MMS-host connection is intended.

## 3. `GET /health`

Add a safe, non-secret status object to the existing response:

```json
{
  "mms": {
    "enabled": true,
    "configured": true,
    "available": true,
    "state": "ONLINE"
  }
}
```

Suggested meanings:

- `enabled`: MMS integration is enabled by configuration.
- `configured`: required URL and credentials are present.
- `available`: the backend's bounded liveness probe to MMS succeeds.
- `state`: stable enum such as `ONLINE`, `UNAVAILABLE`, `DISABLED`, or `MISCONFIGURED`.

Never return a token, password, full upstream error body, or sensitive host configuration in `/health`.

The current UI displays a non-blocking banner when `mms.available` is false. It does not hide the MMS mode. The initial UI shell still permits submission so the backend can return a useful configuration error; it does not assume a successful health check is an authorization decision.

## 4. `POST /mms/query/stream`

### Request

Content type: `application/json`

```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "question": "Danh sách thiết bị cần bảo trì trong tuần này",
  "employee_id": "000000"
}
```

Fields:

| Field | Type | Required | Contract |
|---|---|---:|---|
| `session_id` | UUID string | yes | Stable for a chat while the page remains mounted. The frontend creates it with `crypto.randomUUID()` (or a fallback). The same value is sent to `/mms/query/stop`. Validate UUID format and bound the session/thread mapping. A page reload may create a new value. |
| `question` | string | yes | User's free text or selected/edited starter question, trimmed by the frontend. Reject empty or oversized input with a clear 4xx error. |
| `employee_id` | string | yes | Current Meibook employee gate identity. The frontend requires a logged-in employee before send. Backend must verify it with the existing employee verifier, as MSM and Abnormal do; do not trust this field merely because it came from the UI. |

Do not require undocumented fields such as a Meibook `model`, `mode`, or client-supplied conversation history in this first contract. If the MMS agent requires context, keep it server-side by mapping the verified `session_id` to an upstream thread, following the existing agent proxy patterns.

### Success response

Return HTTP `200` with:

```http
Content-Type: text/event-stream
Cache-Control: no-cache
X-Accel-Buffering: no
```

Use standard SSE framing: one JSON object per `data:` event, followed by a blank line. Flush events as they are produced; do not buffer the full answer. Example:

```text
data: {"type":"meta","label":"Đang tra cứu kế hoạch bảo trì"}

data: {"type":"token","content":"Có **2 thiết bị** cần bảo trì tuần này:\n\n"}

data: {"type":"token","content":"| Mã thiết bị | Hạng mục | Hạn |\n|---|---|---|\n| MC-01 | Kiểm tra dầu | 12/12 |\n"}

data: {"type":"token","content":"| MC-08 | Thay lọc | 14/12 |"}

data: {"type":"done","result":{"answer":"Có **2 thiết bị** cần bảo trì tuần này: ...","pills":["Xem lịch sử bảo trì MC-01"]}}

```

Event fields consumed by the current frontend:

| `type` | Required payload | UI behavior |
|---|---|---|
| `meta` | `label: string` | Sets the real progress/status text while processing. |
| `token` | `content: string` | Appends streamed Markdown to the answer. Emit text chunks, not HTML. |
| `done` | `result: { answer?: string, pills?: string[] }` | Marks the turn complete; `answer` is a fallback if no tokens were sent; `pills` become follow-up question buttons. **Required terminal event on every successful stream.** |
| `stopped` | optional | Marks the answer as stopped when the client/server confirms cancellation. |
| `error` | `code: string`, `message: string` | Ends the turn with a localized, safe user-facing error. Do not include credentials, stack traces, or raw upstream bodies. |

`result.pills` must contain strings that are themselves safe, answerable follow-up questions. The UI does not currently consume structured `views`, `forms`, arbitrary HTML, or file attachment payloads.

### Error behavior

Before response headers are committed, use an appropriate HTTP status and FastAPI-style JSON detail:

```json
{"detail":{"code":"MMS_NOT_CONFIGURED","message":"MMS backend chưa được cấu hình."}}
```

Recommended mappings:

- `401`/`403`: invalid/unauthorized employee; use the existing employee verifier and its established `INVALID_EMPLOYEE_ID` error shape.
- `404`, `501`, or `503` before the stream starts: integration is not configured/available. The UI maps these (and `MMS_NOT_CONFIGURED`) to an explicit "backend chưa được cấu hình/chưa sẵn sàng" message.
- `429`: rate limit, preferably with `Retry-After`.
- `4xx` validation errors: clear `detail.code` and `detail.message`.
- During an established SSE response, emit one `error` event with a stable code and safe localized message, then end the stream. Do not attempt to change the HTTP status after streaming has started.

Do not return HTTP `200` with a closed/empty stream on failure: the UI requires `done`, `stopped`, or `error` and otherwise reports `MMS_INCOMPLETE_STREAM`.

## 5. `POST /mms/query/stop`

Request:

```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "employee_id": "000000"
}
```

Requirements:

- Verify `employee_id` with the same employee verifier.
- Stop only the in-flight MMS generation associated with that verified session; never stop another user's thread based on an untrusted ID alone.
- Return `204 No Content` when stopped or when there is no active thread. The UI treats any 2xx as success and safely ignores stop-network failures.
- If upstream cancellation is unavailable, return a documented `501`/`503`; do not claim a generation stopped if it is still running.

## 6. Upstream agent proxy expectations

The existing MSM / Abnormal agents are the implementation pattern, not a mandated MMS business design. If MMS uses an upstream SSE thread agent:

1. Load endpoint and credentials from server-side environment/config only.
2. Verify employee identity before creating or using an upstream thread.
3. Keep a bounded `session_id -> upstream_thread_id` map; protect its updates against concurrent requests.
4. Refresh upstream service credentials on `401` at most once, then fail safely.
5. Forward only supported events and map the upstream vocabulary to `meta` / `token` / `done` / `error` / `stopped`.
6. Propagate client disconnect/cancel to the upstream request and `/mms/query/stop` to the upstream stop endpoint.
7. Apply upstream timeout, response-size and concurrency limits; log request IDs/status/latency but not raw prompts, personnel data, credentials, or full provider responses.

The backend team must supply the actual upstream login, query and stop endpoint details; this document intentionally does not invent them.

## 7. Acceptance checklist

- [ ] `/health` has an MMS status object and exposes no secrets.
- [ ] `/mms/query/stream` validates the UUID, question size, and employee identity.
- [ ] A successful stream emits tokens incrementally and one terminal `done`/`stopped`/`error` event.
- [ ] `result.answer` fallback works when no token event was emitted; follow-up `pills` are string arrays.
- [ ] An unavailable/misconfigured MMS endpoint produces a clear 4xx/5xx response, not an empty 200.
- [ ] `/mms/query/stop` stops only the caller's active session and returns 204 when there is nothing to stop.
- [ ] Tests cover employee rejection, timeout, upstream 401 refresh-once, disconnect/stop, SSE mapping, non-200 upstream responses, and two independent sessions.
- [ ] One authorized Dev question is smoke-tested against the real MMS upstream before setting `mms.available=true`.

## 8. Current Dev frontend implementation

- Mode key: `mms` (separate from `msm`). It is registered as employee-protected and visible in the mode selector.
- UI: `frontend/src/components/MmsMode.jsx`; pure request/state helpers: `frontend/src/mms-mode.js`.
- Expected health field: `health.mms.available`.
- Current starter prompts, in both Vietnamese and Japanese, are examples about equipment maintenance, incidents, scheduled maintenance and repair history. Replace them if the MMS product scope differs.
- Until the backend is connected, the UI shows a setup banner and mock-based tests cover the route and SSE contract. No backend endpoint is implemented by this document.

## 9. Dev verification commands

```bash
scripts/meibook-python -m pytest tests/test_mms_agent.py -q
npm --prefix frontend test
curl -fsS http://localhost:8002/health
```

Before a live smoke test, verify Dev target, compose, binds, employee identity policy and MMS upstream. Use synthetic/non-sensitive questions only.
