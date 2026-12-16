"""Read-only service API: insight runners and, below, the `/service` routes.

No chat module, no LLM, no write path. Every MSM read goes through the read-only
client built by :func:`get_client`; the module deliberately imports neither
``deps`` nor ``chainlit``.
"""
from __future__ import annotations

import copy
import hmac
import os
import threading
import time
from typing import Literal

import requests
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from domain.msm import trace
from domain.msm.client import MsmApiError
from domain.msm.insight.service_insights import (
    InsightAuthError, baseline_check, run_pic_load, run_stuck,
    status_rows as compute_status_rows)


class Busy(RuntimeError):
    """A run for this insight is already in progress."""


class Deadline(RuntimeError):
    """A run passed its maximum duration."""


class InsightRunner:
    """One insight behind a non-blocking busy guard, a deadline and a last-good snapshot."""

    def __init__(self, name: str, fn, *, max_s: float, min_machines: int, max_drop: float):
        self.name = name
        self.fn = fn
        self.max_s = max_s
        self.min_machines = min_machines
        self.max_drop = max_drop
        self._run_lock = threading.Lock()
        self._metrics_lock = threading.Lock()
        self._metrics = {"runs": 0, "failures": 0, "busy": 0,
                         "last_duration_s": None, "last_source_calls": None}
        self._state = "idle"
        self._generation = 0
        self.last_good: dict | None = None
        self.last_complete_count: int | None = None

    @property
    def state(self) -> str:
        return self._state

    @property
    def metrics(self) -> dict:
        with self._metrics_lock:
            return dict(self._metrics)

    def run(self, client) -> dict:
        if not self._run_lock.acquire(blocking=False):
            with self._metrics_lock:
                self._metrics["busy"] += 1
            raise Busy(f"{self.name} đang chạy")
        with self._metrics_lock:
            self._generation += 1
            generation = self._generation
        self._state = "running"
        event = threading.Event()
        holder: dict = {}
        started = time.perf_counter()

        def work():
            try:
                holder["result"] = self.fn(client)
            except BaseException as e:  # noqa: BLE001 — every failure is reported, never hidden
                holder["error"] = e
            finally:
                with self._metrics_lock:
                    event.set()
                    if generation != self._generation:
                        self._run_lock.release()   # abandoned run: unlock only now

        threading.Thread(target=work, daemon=True, name=f"insight-{self.name}").start()

        if not event.wait(self.max_s):
            with self._metrics_lock:
                self._state = "failed"
                self._metrics["failures"] += 1
                self._generation += 1               # late result of this run is ignored
                if event.is_set():                  # thread already passed its finally
                    self._run_lock.release()
            raise Deadline(f"{self.name} quá thời gian {self.max_s}s")

        elapsed = round(time.perf_counter() - started, 3)
        if "error" in holder:
            with self._metrics_lock:
                self._state = "failed"
                self._metrics["failures"] += 1
            self._run_lock.release()
            raise holder["error"]

        result = holder["result"]
        result["baseline"] = baseline_check(
            result["coverage"]["machines_seen"], self.last_complete_count,
            minimum=self.min_machines, max_drop=self.max_drop)
        with self._metrics_lock:
            self._state = "idle"
            self.last_good = result
            if not result["partial"]:
                self.last_complete_count = result["coverage"]["machines_seen"]
            self._metrics["runs"] += 1
            self._metrics["last_duration_s"] = elapsed
            self._metrics["last_source_calls"] = result.get("source_calls")
        self._run_lock.release()
        return result

    def snapshot(self) -> dict | None:
        if self.last_good is None:
            return None
        out = copy.deepcopy(self.last_good)
        out["stale"] = True
        return out


RUNNERS: dict[str, InsightRunner] = {}

_INSIGHT_FNS = {"pic_load": run_pic_load, "stuck": run_stuck}


def get_runner(name: str) -> InsightRunner:
    runner = RUNNERS.get(name)
    if runner is None:
        runner = RUNNERS[name] = InsightRunner(
            name, _INSIGHT_FNS[name],
            max_s=float(os.getenv("SERVICE_RUN_MAX_S", "30")),
            min_machines=int(os.getenv("SERVICE_BASELINE_MIN_MACHINES", "10")),
            max_drop=float(os.getenv("SERVICE_BASELINE_MAX_DROP", "0.20")))
    return runner


def reset_runners() -> None:
    RUNNERS.clear()


_BEARER = HTTPBearer(auto_error=False)


def service_auth(cred: HTTPAuthorizationCredentials | None = Depends(_BEARER)) -> None:
    """Bearer token of this domain only. Empty config disables every /service route."""
    token = os.environ.get("MSM_SERVICE_TOKEN", "")
    if not token:
        raise HTTPException(503, "service_disabled")
    if cred is None:
        raise HTTPException(401, "service token required")
    given = cred.credentials
    if not hmac.compare_digest(given.encode("utf-8"), token.encode("utf-8")):
        raise HTTPException(401, "service token required")


router = APIRouter(prefix="/service", dependencies=[Depends(service_auth)])
metrics_router = APIRouter(dependencies=[Depends(service_auth)])

_client = None
_client_lock = threading.Lock()


def get_client():
    """Read-only MSM client, built once (tests monkeypatch this name)."""
    global _client
    with _client_lock:
        if _client is None:
            from domain.msm.readonly import readonly_msm_client
            _client = readonly_msm_client()
    return _client


def _log_call(route: str, ok: bool) -> None:
    trace.log("service.call", route=route, ok=ok, client="svc-read")


def _upstream_auth():
    return JSONResponse({"detail": "upstream_auth"}, status_code=401)


def _last_good_fail(status: int, code: str, last_good) -> JSONResponse:
    return JSONResponse({"detail": code, "last_good": last_good}, status_code=status)


@router.get("/insights")
def insights(name: Literal["pic_load", "stuck"] | None = None):
    client = get_client()
    if name is not None:
        runner = get_runner(name)
        try:
            result = runner.run(client)
        except InsightAuthError:
            _log_call("/service/insights", False)
            return _upstream_auth()
        except Busy:
            _log_call("/service/insights", False)
            return _last_good_fail(503, "busy", runner.snapshot())
        except Deadline:
            _log_call("/service/insights", False)
            return _last_good_fail(504, "deadline", runner.snapshot())
        except (MsmApiError, requests.RequestException):
            _log_call("/service/insights", False)
            return _last_good_fail(502, "upstream", runner.snapshot())
        _log_call("/service/insights", True)
        return result

    results, errors = [], []
    try:
        for name_ in ("pic_load", "stuck"):
            runner = get_runner(name_)
            try:
                results.append(runner.run(client))
            except Busy:
                errors.append({"insight": name_, "error": "busy",
                               "last_good": runner.snapshot()})
            except Deadline:
                errors.append({"insight": name_, "error": "deadline",
                               "last_good": runner.snapshot()})
            except (MsmApiError, requests.RequestException):
                errors.append({"insight": name_, "error": "upstream",
                               "last_good": runner.snapshot()})
    except InsightAuthError:
        _log_call("/service/insights", False)
        return _upstream_auth()
    _log_call("/service/insights", not errors)
    return {"results": results, "errors": errors}


@router.get("/status-rows")
def service_status_rows():
    try:
        out = compute_status_rows(get_client())
    except InsightAuthError:
        _log_call("/service/status-rows", False)
        return _upstream_auth()
    except (MsmApiError, requests.RequestException):
        _log_call("/service/status-rows", False)
        return JSONResponse({"detail": "upstream", "last_good": None}, status_code=502)
    _log_call("/service/status-rows", True)
    return out


def _metrics_payload() -> dict:
    insights = {}
    for name in ("pic_load", "stuck"):
        runner = RUNNERS.get(name)
        if runner is None:
            insights[name] = {"runs": 0, "failures": 0, "busy": 0,
                              "last_duration_s": None, "last_source_calls": None,
                              "state": "idle"}
        else:
            insights[name] = {**runner.metrics, "state": runner.state}
    return {"insights": insights}


@router.get("/metrics")
def service_metrics():
    _log_call("/service/metrics", True)
    return _metrics_payload()


@metrics_router.get("/metrics")
def metrics_root():
    _log_call("/metrics", True)
    return _metrics_payload()


CARD = {
    "id": "msm",
    "display_name": "MSM",
    "version": "0.1",
    "experimental": True,
    "summary_vi": (
        "MSM quản lý thiết bị đo: danh mục máy, lịch và kết quả hiệu chuẩn, "
        "đánh giá MSA, người phụ trách (PIC). Trạng thái hiệu chuẩn tính theo "
        "quy tắc của web MSM."),
    "summary_en": (
        "MSM manages measuring equipment: machine registry, calibration schedule "
        "and results, MSA assessment and the person in charge (PIC). Calibration "
        "status follows the MSM web rules."),
    "entities": ["thiết bị đo", "hiệu chuẩn", "MSA", "phán định", "PIC"],
    "join_keys": [],
    "example_questions": [
        "Máy nào đang quá hạn hiệu chuẩn?",
        "Ai phụ trách máy May11?",
        "Kế hoạch MSA năm nay thế nào?",
        "Có hạng mục nào đang bị kẹt không?",
        "Tuần này PIC nào có nhiều máy đến hạn nhất?",
    ],
    "insights": ["pic_load", "stuck"],
    "guidance": [
        "Trạng thái hiển thị tính theo quy tắc của web MSM.",
        "Số liệu luôn lấy từ hệ thống MSM, không suy đoán.",
    ],
    "answer_mode": "agent",
}


@router.get("/card")
def card():
    _log_call("/service/card", True)
    return CARD
