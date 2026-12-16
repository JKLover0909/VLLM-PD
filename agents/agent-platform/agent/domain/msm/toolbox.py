"""Trạng thái runtime của tool: quyền, file tải lên, thao tác chờ, audit."""
from __future__ import annotations

import json
from typing import Any

from . import actions, config, rules
from .client import MsmApiError, MsmAuthError, MsmClient
from .kb import KB
from .trace import log
from .tools import registry
from .tools.resolution import near_machine_ids, norm_id

# Tool có tham số machine_id trỏ tới máy ĐÃ tồn tại (005 Q-D).
MACHINE_ARG_TOOLS = frozenset({
    "get_machine_detail",
    "get_msa_plan",
    "propose_calibration_from_certificate",
    "propose_record_calibration",
    "propose_judge",
    "propose_change_status",
    "propose_activate",
    "propose_msa_period",
    "propose_archive",
    "propose_update_machine",
})
WRITE_MACHINE_TOOLS = frozenset({
    "propose_calibration_from_certificate",
    "propose_record_calibration",
    "propose_judge",
    "propose_change_status",
    "propose_activate",
    "propose_msa_period",
    "propose_archive",
    "propose_update_machine",
})


def _clarify(asked: str, options: list[str], message: str, next_step: str) -> dict:
    out = {"error": "NOT_FOUND", "message": message}
    if options:                               # không có ứng viên → bỏ `clarify`, hỏi lại mã đúng
        out["clarify"] = {"field": "machine_id", "asked": asked, "options": options}
    out["next"] = next_step
    return out


def audit(user: str, pa, res: dict) -> None:
    """Audit log thao tác ghi đã xác nhận (append-only JSONL). G2: chuyển sang bảng MES_QMS.AUDIT_LOG."""
    import datetime as _dt
    path = config.LOG_DIR / "audit.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"ts": _dt.datetime.now().isoformat(timespec="seconds"), "user": user, "channel": "AGENT",
           "action_id": pa.id, "kind": pa.kind, "machineId": pa.machine_id, "summary": pa.summary,
           "steps": [{"api": s.api, "verb": s.verb, "payload": s.payload} for s in pa.steps],
           "requestIds": [d.get("requestId") for d in res.get("steps", [])],
           "ok": res.get("ok"), "failed_step": res.get("failed_step"),
           "verified": (res.get("verification") or {}).get("ok")}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _audit_safe(user: str, pa, res: dict) -> None:
    """Audit không bao giờ được làm hỏng kết quả đã ghi."""
    try:
        audit(user, pa, res)
    except Exception as e:  # noqa: BLE001
        log("audit.failed", id=getattr(pa, "id", None), error=str(e)[:200])


class Toolbox:
    def __init__(self, client: MsmClient, kb: KB | None = None):
        self.c = client
        self.kb = kb or KB()
        self.pending: dict[str, actions.PendingAction] = {}
        self.inflight: dict[str, actions.PendingAction] = {}   # đã rời pending, đang/đã ghi dở
        self.uploads: list[dict] = []
        self.llm = None                        # gắn bởi Agent (dùng cho vision)          # file người dùng tải lên chat, chưa gắn vào thao tác nào
        self._users: list[dict] | None = None
        self.turn_loose_ids: set[str] = set()   # mã liên kết mờ trong lượt hiện tại (005 Q2)

    # ---------------- dispatch
    def call(self, name: str, args: dict) -> Any:
        log("tool.call", tool=name, args=args)
        if name not in registry.REGISTRY:
            out = {"error": "BAD_ARGS", "message": f"unknown tool {name}"}
            log("tool.result", tool=name, preview=json.dumps(out, ensure_ascii=False, default=str)[:300])
            return out
        typed_mid = args.get("machine_id")
        clarify = self.resolve_machine(name, args)
        if clarify is not None:
            out = clarify
        else:
            try:
                out = registry.REGISTRY[name].fn(self, **args)
            except actions.ValidationError as e:
                out = {"error": "VALIDATION", "message": str(e),
                       "args": args, "field": e.field,
                       "next": "Nếu câu của người dùng đã có giá trị còn thiếu → GỌI LẠI tool ngay với giá trị đó; "
                               "nếu không → hỏi người dùng đúng trường còn thiếu."}
            except MsmAuthError:
                raise                          # phiên hết hạn/giả mạo → để server trả 401, không nuốt lỗi
            except MsmApiError as e:
                out = {"error": "API", "message": str(e)}
            except ValueError as e:                # vd ngày không tồn tại 31/02 (B2, doc 13) → không sập request
                out = {"error": "VALIDATION", "message": str(e),
                       "args": args, "field": None,
                       "next": "Hỏi người dùng nhập lại giá trị hợp lệ (ngày dạng YYYY-MM-DD có thật)."}
            except TypeError as e:
                out = {"error": "BAD_ARGS", "message": str(e)}
            if isinstance(out, dict) and args.get("machine_id") != typed_mid:
                out = {**out, "resolved": {"from": typed_mid, "to": args["machine_id"]}}
        log("tool.result", tool=name, preview=json.dumps(out, ensure_ascii=False, default=str)[:300])
        return out

    def resolve_machine(self, name: str, args: dict) -> dict | None:
        """005 Q-D: trả payload clarify/NOT_FOUND (không chạy tool) hoặc None (chạy bình thường).

        A write tool never adopts a candidate; only the user's exact id reaches a planner.
        """
        if name not in MACHINE_ARG_TOOLS or not args.get("machine_id"):
            return None
        try:
            ids = self.machine_ids()
        except MsmApiError:
            return None                            # danh mục lỗi → chạy như cũ
        if not ids:
            return None
        typed = str(args["machine_id"])
        if typed not in ids and not any(norm_id(i) == norm_id(typed) for i in ids):
            try:
                self._ids = None
                ids = self.machine_ids()
            except MsmApiError:
                pass                               # danh mục lỗi → dùng danh sách cũ
        loose = self.turn_loose_ids
        if typed in ids:
            if name not in WRITE_MACHINE_TOOLS or typed not in loose:
                return None
            return _clarify(typed, [typed], f"Cần xác nhận mã máy {typed}",
                            f"Hỏi lại người dùng có phải máy {typed} không")
        matches = [i for i in ids if norm_id(i) == norm_id(typed)]
        if len(matches) == 1:
            real = matches[0]
            if name not in WRITE_MACHINE_TOOLS:
                args["machine_id"] = real
                return None
            return _clarify(typed, [real], f"Cần xác nhận mã máy {typed}",
                            f"Hỏi lại người dùng có phải máy {real} không")
        cands = near_machine_ids(typed, ids, limit=3)
        if cands:
            return _clarify(typed, cands, f"Không tìm thấy thiết bị {typed}",
                            "Hỏi lại người dùng đúng một câu nêu các lựa chọn")
        return _clarify(typed, [], f"Không tìm thấy thiết bị {typed}. Vui lòng cho biết mã máy đúng.",
                        "Hỏi lại người dùng mã máy đúng")

    # ---------------- helpers
    def users(self) -> list[dict]:
        if self._users is None:
            self._users = self.c.rows("SLM_USER_GET_001")
        return self._users

    def _name(self, uid: str | None) -> str | None:
        if not uid:
            return uid
        names = []
        for u in str(uid).split(","):
            hit = next((x for x in self.users() if (x.get("userName") or "").lower() == u.strip().lower()), None)
            names.append(f"{u.strip()} ({hit.get('fullName')})" if hit else u.strip())
        return ", ".join(names)

    def machine_ids(self) -> list[str]:
        if getattr(self, "_ids", None) is None:
            self._ids = [r["machineId"] for r in self.c.rows("MSM_MACHINE_GET_ALL_MACHINE_ID_001") if r.get("machineId")]
        return self._ids

    def link_entities(self, text: str) -> list[str]:
        """Entity linking deterministic: mã máy có thật xuất hiện trong câu (ưu tiên mã dài, không phân biệt hoa thường)."""
        import re
        found, low = [], text.lower()
        for mid in sorted(self.machine_ids(), key=len, reverse=True):
            if re.search(r"(?<![\w-])" + re.escape(mid.lower()) + r"(?![\w-])", low) and \
                    not any(mid.lower() in f.lower() for f in found):
                found.append(mid)
        return found

    def has_permission(self) -> tuple[bool, str]:
        u = self.c.username or ""
        if u.lower() in config.BYPASS_ADMIN:
            return True, "bypassAdminAccounts"
        rows = self.c.rows("MSM_USER_PERMISSION_CHECK_001", {"userName": u})
        ok = bool(rows) and rows[0].get("hasPermission") == "Y"
        return ok, f"MSM_USER_PERMISSION_CHECK_001 hasPermission={rows[0].get('hasPermission') if rows else 'none'}"

    def _propose(self, pa_factory):
        ok, why = self.has_permission()
        if not ok:
            log("guardrail.deny", user=self.c.username, evidence=why)
            return {"error": "FORBIDDEN", "message": f"Tài khoản {self.c.username} không có quyền thao tác ({why}). "
                    "Agent không soạn thao tác ghi."}
        pa = pa_factory()
        self.pending[pa.id] = pa
        log("action.proposed", id=pa.id, kind=pa.kind, machine=pa.machine_id)
        preview = pa.preview()
        # 015: LLM thấy bản không có api_chain (tránh rò kỹ thuật); thẻ UI vẫn đọc pa.preview()
        return {**preview, "_llm": {k: v for k, v in preview.items() if k != "api_chain"}}

    def add_upload(self, name: str, url: str, data: bytes | None = None, mime: str | None = None) -> dict:
        self.uploads.append({"name": name, "url": url, "data": data, "mime": mime or "", "age": 0})
        log("upload.registered", name=name, url=url)
        return {"name": name, "url": url, "pending_uploads": len(self.uploads)}

    def tick_uploads(self, max_age: int = 3) -> None:
        """Gọi mỗi lượt hỏi: file không được dùng sau max_age lượt thì bỏ (tránh dính vào yêu cầu khác)."""
        for u in self.uploads:
            u["age"] += 1
        dropped = [u["name"] for u in self.uploads if u["age"] > max_age]
        self.uploads = [u for u in self.uploads if u["age"] <= max_age]
        if dropped:
            log("upload.expired", files=dropped)

    def _take_uploads(self) -> str:
        """Lấy (và tiêu thụ) các file chưa gắn → chuỗi URL nối dấu phẩy như FE lưu trong DB."""
        urls = ",".join(u["url"] for u in self.uploads)
        self.uploads = []
        return urls

    def _attach_note(self, pa, label: str, urls: str):
        if urls:
            suffix = f" | Đính kèm {label}: {len(urls.split(','))} file"
            pa.summary += suffix
            pa.note_suffix += suffix
        return pa

    def _cert_for(self, machine_id: str, serial: str | None = None) -> dict | None:
        """Fields của chứng chỉ vừa tải khớp máy (002 A8, dùng bởi B8/D1b).

        Chỉ xét upload đã có `fields`; khi có `serial` → ưu tiên file khớp serial
        (không phân biệt hoa thường), rồi mới đến khớp `machine_id`.
        > 1 chứng chỉ khớp cùng máy → `{"_ambiguous": [tên file…]}` (hỏi người dùng chọn);
        0 khớp → None.
        """
        cands = [u for u in self.uploads if u.get("fields")]
        pool = cands
        if serial:
            hits = [u for u in cands
                    if (u["fields"].get("serial") or "").strip().casefold() == str(serial).strip().casefold()]
            if hits:
                pool = hits
        matches = [u for u in pool
                   if (u["fields"].get("machine_id") or "").strip().casefold()
                   == (machine_id or "").strip().casefold()]
        if len(matches) > 1:
            return {"_ambiguous": [u.get("name") for u in matches]}
        return matches[0]["fields"] if matches else None

    # ---------------- runtime (không phải tool của LLM)
    def confirm(self, action_id: str) -> dict:
        pa = self.pending.pop(action_id, None)
        if not pa:
            return {"ok": False, "error": f"Không có thao tác chờ {action_id}"}
        log("action.confirmed", id=pa.id, kind=pa.kind, by=self.c.username)
        try:
            fresh = actions.replan(self.c, pa)
        except MsmAuthError:
            self.pending[pa.id] = pa
            raise
        except MsmApiError as e:
            self.pending[pa.id] = pa
            return {"ok": False, "error": "API", "message": str(e), "retry": True}
        except (actions.ValidationError, ValueError) as e:
            _audit_safe(self.c.username, pa, {"ok": False, "steps": []})
            return {"ok": False, "error": "STALE", "message": str(e)}
        if actions.fingerprint(fresh) != actions.fingerprint(pa):
            fresh.id = actions.new_id()
            fresh.created = rules.now().isoformat(timespec="seconds")   # thẻ mới: hạn tính lại từ lúc đổi
            self.pending[fresh.id] = fresh
            log("action.changed", id=pa.id, new_id=fresh.id, kind=pa.kind)
            return {"ok": False, "error": "CHANGED",
                    "message": "Dữ liệu đã thay đổi kể từ lúc soạn — cần xác nhận lại",
                    "pending": fresh.preview()}
        res = actions.execute(self.c, fresh)
        _audit_safe(self.c.username, fresh, res)
        return res
