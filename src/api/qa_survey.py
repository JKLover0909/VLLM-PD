"""Bilingual (VI/JA) QA AI Agent needs survey storage, analytics, and admin gate.

Persists QA survey submissions strictly locally in a dedicated SQLite database
(`data/qa_survey.sqlite`), isolated from HR/MES databases and with zero outbound
network or LLM gateway calls so confidential QA survey answers never leave the
local server.

Results and exports are fail-closed behind a dual-factor gate:
1. Verified MKAC employee ID explicitly allowlisted for survey administration.
2. Secret admin access key verified in constant time (PBKDF2-HMAC-SHA256 or SHA-256).
"""

from __future__ import annotations

from collections import defaultdict, deque
import csv
from datetime import datetime, timezone
import hashlib
import hmac
import io
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import time
import threading
from typing import Any, Callable, Deque, Literal, Mapping, Optional

from starlette.concurrency import run_in_threadpool
from fastapi import APIRouter, Header, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field, field_validator, model_validator

from src.auth.employee_directory import GUEST_EMPLOYEE_ID

SurveyLanguage = Literal["vi", "ja"]
RespondentRole = Literal["manager", "leader", "engineer", "qc_staff", "other"]

PBKDF2_ITERATIONS = 200_000
EMPLOYEE_CODE_RE = re.compile(r"^\d{6}$")

ROLE_LABELS: dict[str, dict[str, str]] = {
    "manager": {"vi": "Quản lý QA", "ja": "QAマネージャー・管理職"},
    "leader": {"vi": "Trưởng nhóm / Giám sát QA", "ja": "QAリーダー・監督者"},
    "engineer": {"vi": "Kỹ sư QA", "ja": "QAエンジニア"},
    "qc_staff": {"vi": "Nhân viên QC / Kiểm tra", "ja": "QC・検査担当者"},
    "other": {"vi": "Khác", "ja": "その他"},
}

OPTION_SETS: dict[str, dict[str, dict[str, str]]] = {
    "A1": {
        "5m1e": {"vi": "Quản lý điểm thay đổi (5M1E)", "ja": "変化点管理（5M1E）"},
        "msm": {"vi": "Thiết bị đo, hiệu chuẩn, MSA (MSM)", "ja": "計測機器・校正・MSA管理（MSM）"},
        "checksheet": {"vi": "Phiếu kiểm tra (checksheet)", "ja": "チェックシート管理"},
        "abnormal": {"vi": "Xử lý bất thường, khiếu nại khách hàng", "ja": "異常処置・顧客クレーム対応"},
        "spc": {"vi": "Kiểm soát quá trình (SPC)", "ja": "工程管理（SPC）"},
        "iqc_oqc": {"vi": "Kiểm tra đầu vào / xuất hàng (IQC / OQC)", "ja": "受入検査・出荷検査（IQC / OQC）"},
        "audit_docs": {"vi": "Audit, hồ sơ chất lượng", "ja": "監査対応・品質記録管理"},
        "other": {"vi": "Khác", "ja": "その他"},
    },
    "A3": {
        "manual_entry": {"vi": "Nhập liệu / chép lại dữ liệu", "ja": "データ入力・転記作業"},
        "multi_source_agg": {"vi": "Tổng hợp số liệu từ nhiều nguồn", "ja": "複数ソースからのデータ集計"},
        "periodic_reports": {"vi": "Làm báo cáo định kỳ", "ja": "定期報告書の作成"},
        "doc_lookup": {"vi": "Tra cứu hồ sơ, tài liệu", "ja": "過去記録・社内文書の検索"},
        "follow_up": {"vi": "Nhắc việc, theo dõi tiến độ người khác", "ja": "関係者へのリマインド・進捗フォロー"},
        "other": {"vi": "Khác", "ja": "その他"},
    },
    "A4_sources": {
        "qa_websites": {"vi": "Các website QA (MSM, 5M1E…)", "ja": "QA系Webシステム（MSM、5M1Eなど）"},
        "mes": {"vi": "MES", "ja": "MES"},
        "excel_shared": {"vi": "Excel / file chia sẻ", "ja": "Excel・共有フォルダ"},
        "paper": {"vi": "Hồ sơ giấy", "ja": "紙帳票"},
        "other": {"vi": "Khác", "ja": "その他"},
    },
    "A8": {
        "iso_9001": {"vi": "ISO 9001", "ja": "ISO 9001"},
        "iatf_16949": {"vi": "IATF 16949", "ja": "IATF 16949"},
        "customer_specific": {"vi": "Yêu cầu riêng của khách hàng", "ja": "顧客固有要求事項"},
        "internal_group_audit": {"vi": "Audit nội bộ / tập đoàn", "ja": "内部監査・グループ監査"},
        "other": {"vi": "Khác", "ja": "その他"},
    },
    "C1": {
        "qa_manager": {"vi": "Quản lý QA", "ja": "QA管理職・マネージャー"},
        "qa_engineer": {"vi": "Kỹ sư QA", "ja": "QAエンジニア"},
        "qc_inspector": {"vi": "Nhân viên QC / kiểm tra", "ja": "QC・検査担当者"},
        "executive": {"vi": "Ban lãnh đạo", "ja": "経営層"},
        "other_dept": {"vi": "Bộ phận khác (sản xuất, kỹ thuật…)", "ja": "他部門（製造・技術など）"},
    },
    "C2": {
        "meibook_chat": {"vi": "Hỏi đáp trên Meibook", "ja": "Meibook上での対話（Q&A）"},
        "qa_web_widget": {"vi": "Khung hỏi đáp trong website QA", "ja": "QA系Webサイト内のチャット枠"},
        "scheduled_report": {"vi": "Báo cáo tự động gửi định kỳ", "ja": "定期レポートの自動配信"},
        "email_chat_alert": {"vi": "Cảnh báo qua email / ứng dụng chat", "ja": "メール・チャットツールでのアラート通知"},
        "shopfloor_tablet": {"vi": "Dùng trên tablet tại xưởng", "ja": "現場タブレットでの利用"},
    },
    "C3": {
        "vi": {"vi": "Tiếng Việt", "ja": "ベトナム語"},
        "ja": {"vi": "Tiếng Nhật", "ja": "日本語"},
        "en": {"vi": "Tiếng Anh", "ja": "英語"},
        "bilingual_vi_ja": {"vi": "Báo cáo song ngữ Việt – Nhật", "ja": "日越バイリンガルレポート"},
    },
    "C4": {
        "read_only_qa": {"vi": "Chỉ tra cứu và trả lời", "ja": "検索・回答のみ（参照専用）"},
        "draft_confirm": {"vi": "Soạn nháp, người dùng xác nhận mới lưu", "ja": "下書き作成まで（担当者の承認後に保存）"},
        "auto_notify": {"vi": "Tự gửi thông báo / nhắc việc", "ja": "通知・リマインドの自動送信"},
        "other": {"vi": "Khác", "ja": "その他"},
    },
    "C6": {
        "cite_source_time": {
            "vi": "Bắt buộc kèm nguồn dữ liệu và thời điểm cập nhật",
            "ja": "データの出典と更新日時の明記が必須",
        },
        "approx_reference_ok": {
            "vi": "Chấp nhận câu trả lời gần đúng để tham khảo",
            "ja": "参考情報として概算・要約回答も許容",
        },
        "exact_100_match": {
            "vi": "Số liệu phải khớp 100% với hệ thống gốc",
            "ja": "元システムの数値と100%一致することが必須",
        },
    },
    "C7": {
        "reduce_report_hours": {"vi": "Giảm giờ làm báo cáo", "ja": "報告書作成工数の削減"},
        "earlier_detection": {"vi": "Phát hiện vấn đề sớm hơn", "ja": "品質問題の早期発見"},
        "faster_incident_resolution": {"vi": "Rút ngắn thời gian xử lý sự cố", "ja": "異常・トラブル対応時間の短縮"},
        "reduce_repeat_defects": {"vi": "Giảm lỗi lặp lại", "ja": "再発不良の削減"},
        "other": {"vi": "Khác", "ja": "その他"},
    },
}

B_ITEMS: dict[str, dict[str, str]] = {
    "B1": {
        "vi": "Hỏi đáp nhanh số liệu, tình trạng công việc bằng câu hỏi thông thường (tiếng Việt / Nhật)",
        "ja": "日常の言葉（日本語・ベトナム語）での数値・業務進捗の即時照会",
        "readiness": "ready",
    },
    "B2": {
        "vi": "Tra cứu quy định, tiêu chuẩn, tài liệu nội bộ của QA",
        "ja": "QA社内規定・基準書・手順書の検索・照会",
        "readiness": "ready",
    },
    "B3": {
        "vi": "Tự tổng hợp báo cáo định kỳ (tuần / tháng), song ngữ Việt – Nhật",
        "ja": "定期報告書（週報・月報）の日越バイリンガル自動集計",
        "readiness": "ready",
    },
    "B4": {
        "vi": "Cảnh báo sớm khi có dấu hiệu bất thường; nhắc việc sắp / đã quá hạn",
        "ja": "異常兆候の早期アラート・期限間近／超過タスクのリマインド",
        "readiness": "partial",
    },
    "B5": {
        "vi": "Phân tích xu hướng và gợi ý nguyên nhân khả nghi khi có sự cố chất lượng",
        "ja": "品質トラブル発生時の傾向分析・推定原因のサジェスト",
        "readiness": "expansion",
    },
    "B6": {
        "vi": "Tìm các sự cố, bài học tương tự trong quá khứ và cách đã xử lý",
        "ja": "類似の過去トラブル事例・再発防止策（過去トラ）の検索",
        "readiness": "ready",
    },
    "B7": {
        "vi": "Soạn nháp báo cáo, tài liệu (ví dụ báo cáo khách hàng) để người phụ trách duyệt",
        "ja": "顧客向け報告書・品質文書の下書き作成（担当者レビュー用）",
        "readiness": "ready",
    },
    "B8": {
        "vi": "Hỗ trợ chuẩn bị hồ sơ cho các đợt kiểm tra (audit)",
        "ja": "各種監査（内部・顧客・規格）に向けた記録・エビデンス準備支援",
        "readiness": "partial",
    },
    "B9": {
        "vi": "Số hóa phiếu giấy (đọc từ ảnh chụp / bản quét)",
        "ja": "紙帳票のデジタル化（写真・スキャン画像からの読み取り）",
        "readiness": "expansion",
    },
    "B10": {
        "vi": "Kết nối dữ liệu giữa các mảng (thay đổi, thiết bị đo, bất thường, SPC) để nhìn bức tranh chung",
        "ja": "複数領域（変化点・計測器・異常・SPC）のデータ横断連携と全体可視化",
        "readiness": "expansion",
    },
}


def _clean_str(value: Any, *, max_len: int = 1500) -> str:
    text = str(value or "").strip()
    if len(text) > max_len:
        raise ValueError(f"Text exceeds maximum length of {max_len} characters.")
    return text


def _validate_choices(field_name: str, values: list[str]) -> list[str]:
    allowed = OPTION_SETS[field_name]
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in values:
        code = str(raw or "").strip()
        if code not in allowed:
            raise ValueError(f"Invalid option '{code}' for {field_name}.")
        if code not in seen:
            seen.add(code)
            cleaned.append(code)
    return cleaned


class QaSurveyAnswersIn(BaseModel):
    A1: list[str] = Field(default_factory=list)
    A1_other: str = ""
    A2_items: list[str] = Field(default_factory=list)
    A3: list[str] = Field(default_factory=list)
    A3_other: str = ""
    A4_sources: list[str] = Field(default_factory=list)
    A4_sources_other: str = ""
    A4_difficulty: str = ""
    A5: str = ""
    A6: str = ""
    A7: str = ""
    A8: list[str] = Field(default_factory=list)
    A8_other: str = ""
    B_ratings: dict[str, int]
    B_top3: list[str] = Field(default_factory=list)
    C1: list[str] = Field(default_factory=list)
    C2: list[str] = Field(default_factory=list)
    C3: list[str] = Field(default_factory=list)
    C4: list[str] = Field(default_factory=list)
    C4_other: str = ""
    C5: str = ""
    C6: list[str] = Field(default_factory=list)
    C7: list[str] = Field(default_factory=list)
    C7_other: str = ""
    extra_notes: str = ""

    @field_validator("A1", "A3", "A4_sources", "A8", "C1", "C2", "C3", "C4", "C6", "C7")
    @classmethod
    def _check_option_lists(cls, value: list[str], info) -> list[str]:
        return _validate_choices(info.field_name, value)

    @field_validator(
        "A1_other",
        "A3_other",
        "A4_sources_other",
        "A8_other",
        "C4_other",
        "C7_other",
    )
    @classmethod
    def _check_short_other(cls, value: str) -> str:
        return _clean_str(value, max_len=300)

    @field_validator("A4_difficulty", "A5", "A6", "A7", "C5", "extra_notes")
    @classmethod
    def _check_free_text(cls, value: str) -> str:
        return _clean_str(value, max_len=1500)

    @field_validator("A2_items")
    @classmethod
    def _check_a2_items(cls, value: list[str]) -> list[str]:
        cleaned = [_clean_str(item, max_len=400) for item in value if str(item or "").strip()]
        if len(cleaned) > 3:
            raise ValueError("A2_items accepts at most 3 items.")
        return cleaned

    @field_validator("B_ratings")
    @classmethod
    def _check_b_ratings(cls, value: dict[str, int]) -> dict[str, int]:
        expected = set(B_ITEMS.keys())
        if set(value.keys()) != expected:
            raise ValueError("B_ratings must provide ratings for all items B1..B10.")
        normalized: dict[str, int] = {}
        for key in B_ITEMS:
            score = int(value[key])
            if score < 1 or score > 5:
                raise ValueError(f"Rating for {key} must be between 1 and 5.")
            normalized[key] = score
        return normalized

    @field_validator("B_top3")
    @classmethod
    def _check_b_top3(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in value:
            code = str(raw or "").strip()
            if code not in B_ITEMS:
                raise ValueError(f"Invalid B_top3 item '{code}'.")
            if code not in seen:
                seen.add(code)
                cleaned.append(code)
        if not (1 <= len(cleaned) <= 3):
            raise ValueError("B_top3 must contain between 1 and 3 items.")
        return cleaned

    @model_validator(mode="after")
    def _check_minimum_answers(self) -> "QaSurveyAnswersIn":
        if not self.A1:
            raise ValueError("A1 requires at least one selected work scope.")
        if not self.A2_items:
            raise ValueError("A2 requires at least one time-consuming task.")
        return self


class QaSurveySubmissionIn(BaseModel):
    ui_language: SurveyLanguage = "vi"
    respondent_name: str
    respondent_employee_id: str = ""
    respondent_role: RespondentRole = "engineer"
    respondent_role_other: str = ""
    respondent_area: str = ""
    answers: QaSurveyAnswersIn

    @field_validator("respondent_name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        cleaned = _clean_str(value, max_len=120)
        if not cleaned:
            raise ValueError("respondent_name is required.")
        return cleaned

    @field_validator("respondent_employee_id")
    @classmethod
    def _check_emp_id(cls, value: str) -> str:
        cleaned = str(value or "").strip()
        if not cleaned:
            return ""
        if not EMPLOYEE_CODE_RE.fullmatch(cleaned):
            raise ValueError("respondent_employee_id must be 6 digits when provided.")
        return cleaned

    @field_validator("respondent_role_other", "respondent_area")
    @classmethod
    def _check_meta_short(cls, value: str) -> str:
        return _clean_str(value, max_len=200)


class QaSurveyAdminVerifyIn(BaseModel):
    employee_id: str
    admin_key: str


class QaSurveyAdminNoteIn(BaseModel):
    admin_note: str = ""

    @field_validator("admin_note")
    @classmethod
    def _check_note(cls, value: str) -> str:
        return _clean_str(value, max_len=3000)


def _pbkdf2_hex(secret: str, salt_hex: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256",
        secret.encode("utf-8"),
        bytes.fromhex(salt_hex),
        PBKDF2_ITERATIONS,
    ).hex()


def configure_admin_access_in_db(
    db_path: Path | str,
    *,
    allowed_employee_ids: list[str],
    admin_key: str,
) -> None:
    """Persist salted PBKDF2-HMAC-SHA256 admin credentials in runtime SQLite."""
    normalized_ids: list[str] = []
    for raw in allowed_employee_ids:
        code = str(raw or "").strip()
        if not EMPLOYEE_CODE_RE.fullmatch(code) or code == GUEST_EMPLOYEE_ID:
            raise ValueError("Allowed admin employee IDs must be valid non-guest 6-digit codes.")
        if code not in normalized_ids:
            normalized_ids.append(code)
    if not normalized_ids:
        raise ValueError("At least one allowed employee ID is required.")
    clean_key = (admin_key or "").strip()
    if len(clean_key) < 8:
        raise ValueError("Admin key must be at least 8 characters.")

    store = QaSurveyStore(db_path)
    store.ensure_schema()
    salt_hex = secrets.token_hex(16)
    key_hash = _pbkdf2_hex(clean_key, salt_hex)
    now_iso = datetime.now(timezone.utc).isoformat()
    with store._connect() as conn:
        conn.execute(
            """
            INSERT INTO qa_survey_admin_config (
                id, allowed_employee_ids_json, key_salt, key_hash_sha256, updated_at
            ) VALUES (1, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                allowed_employee_ids_json = excluded.allowed_employee_ids_json,
                key_salt = excluded.key_salt,
                key_hash_sha256 = excluded.key_hash_sha256,
                updated_at = excluded.updated_at
            """,
            (json.dumps(normalized_ids), salt_hex, key_hash, now_iso),
        )


class QaSurveyStore:
    """SQLite persistence for QA survey submissions and runtime admin gate config."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS qa_survey_submissions (
                    id TEXT PRIMARY KEY,
                    submitted_at TEXT NOT NULL,
                    ui_language TEXT NOT NULL,
                    respondent_name TEXT NOT NULL,
                    respondent_employee_id TEXT NOT NULL DEFAULT '',
                    respondent_role TEXT NOT NULL,
                    respondent_role_other TEXT NOT NULL DEFAULT '',
                    respondent_area TEXT NOT NULL DEFAULT '',
                    answers_json TEXT NOT NULL,
                    admin_note TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_qa_survey_submitted_at
                    ON qa_survey_submissions(submitted_at DESC);

                CREATE TABLE IF NOT EXISTS qa_survey_admin_config (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    allowed_employee_ids_json TEXT NOT NULL,
                    key_salt TEXT NOT NULL,
                    key_hash_sha256 TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def insert_submission(self, payload: QaSurveySubmissionIn) -> dict[str, str]:
        self.ensure_schema()
        submission_id = secrets.token_hex(16)
        submitted_at = datetime.now(timezone.utc).isoformat()
        answers_json = json.dumps(payload.answers.model_dump(), ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO qa_survey_submissions (
                    id, submitted_at, ui_language, respondent_name,
                    respondent_employee_id, respondent_role,
                    respondent_role_other, respondent_area,
                    answers_json, admin_note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '')
                """,
                (
                    submission_id,
                    submitted_at,
                    payload.ui_language,
                    payload.respondent_name,
                    payload.respondent_employee_id,
                    payload.respondent_role,
                    payload.respondent_role_other,
                    payload.respondent_area,
                    answers_json,
                ),
            )
        return {"submission_id": submission_id, "submitted_at": submitted_at}

    def list_submissions(self) -> list[dict[str, Any]]:
        if not self.db_path.is_file():
            return []
        self.ensure_schema()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, submitted_at, ui_language, respondent_name,
                       respondent_employee_id, respondent_role,
                       respondent_role_other, respondent_area,
                       answers_json, admin_note
                FROM qa_survey_submissions
                ORDER BY submitted_at DESC
                """
            ).fetchall()
        items: list[dict[str, Any]] = []
        for row in rows:
            items.append(
                {
                    "id": row["id"],
                    "submitted_at": row["submitted_at"],
                    "ui_language": row["ui_language"],
                    "respondent_name": row["respondent_name"],
                    "respondent_employee_id": row["respondent_employee_id"],
                    "respondent_role": row["respondent_role"],
                    "respondent_role_other": row["respondent_role_other"],
                    "respondent_area": row["respondent_area"],
                    "answers": json.loads(row["answers_json"] or "{}"),
                    "admin_note": row["admin_note"] or "",
                }
            )
        return items

    def update_admin_note(self, submission_id: str, admin_note: str) -> bool:
        if not self.db_path.is_file():
            return False
        self.ensure_schema()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE qa_survey_submissions SET admin_note = ? WHERE id = ?",
                (admin_note, submission_id),
            )
            return cur.rowcount > 0

    def load_admin_config(self) -> Optional[dict[str, Any]]:
        if not self.db_path.is_file():
            return None
        self.ensure_schema()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT allowed_employee_ids_json, key_salt, key_hash_sha256
                FROM qa_survey_admin_config
                WHERE id = 1
                """
            ).fetchone()
        if not row:
            return None
        return {
            "allowed_employee_ids": set(json.loads(row["allowed_employee_ids_json"] or "[]")),
            "key_salt": row["key_salt"],
            "key_hash_sha256": row["key_hash_sha256"],
        }


def build_qa_survey_summary(submissions: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute deterministic priority rankings, option tallies, and roadmap buckets."""
    total = len(submissions)
    by_language: dict[str, int] = {"vi": 0, "ja": 0}
    by_role: dict[str, int] = defaultdict(int)

    for sub in submissions:
        lang = "ja" if sub.get("ui_language") == "ja" else "vi"
        by_language[lang] = by_language.get(lang, 0) + 1
        role = sub.get("respondent_role") or "other"
        by_role[role] += 1

    b_ranking: list[dict[str, Any]] = []
    for code, meta in B_ITEMS.items():
        scores: list[int] = []
        dist = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        top3_count = 0
        for sub in submissions:
            ans = sub.get("answers") or {}
            ratings = ans.get("B_ratings") or {}
            if code in ratings:
                score = int(ratings[code])
                if 1 <= score <= 5:
                    scores.append(score)
                    dist[score] += 1
            if code in (ans.get("B_top3") or []):
                top3_count += 1
        count = len(scores)
        mean = round(sum(scores) / count, 2) if count else 0.0
        high_need_count = dist[4] + dist[5]
        high_need_pct = round((high_need_count / count) * 100, 1) if count else 0.0
        top3_pct = round((top3_count / total) * 100, 1) if total else 0.0
        priority_index = (
            round(((mean / 5.0) * 65.0) + ((top3_count / total) * 35.0), 1)
            if total and count
            else 0.0
        )
        b_ranking.append(
            {
                "code": code,
                "label_vi": meta["vi"],
                "label_ja": meta["ja"],
                "readiness": meta["readiness"],
                "count": count,
                "mean": mean,
                "high_need_count": high_need_count,
                "high_need_pct": high_need_pct,
                "top3_count": top3_count,
                "top3_pct": top3_pct,
                "priority_index": priority_index,
                "distribution": [dist[1], dist[2], dist[3], dist[4], dist[5]],
            }
        )

    b_ranking.sort(
        key=lambda item: (item["priority_index"], item["top3_count"], item["mean"]),
        reverse=True,
    )

    option_tallies: dict[str, list[dict[str, Any]]] = {}
    other_entries: dict[str, list[dict[str, str]]] = {}
    other_field_map = {
        "A1": "A1_other",
        "A3": "A3_other",
        "A4_sources": "A4_sources_other",
        "A8": "A8_other",
        "C4": "C4_other",
        "C7": "C7_other",
    }
    for field_name, choices in OPTION_SETS.items():
        counts: dict[str, int] = {code: 0 for code in choices}
        for sub in submissions:
            selected = (sub.get("answers") or {}).get(field_name) or []
            for code in selected:
                if code in counts:
                    counts[code] += 1
        rows = [
            {
                "code": code,
                "label_vi": labels["vi"],
                "label_ja": labels["ja"],
                "count": counts[code],
                "pct": round((counts[code] / total) * 100, 1) if total else 0.0,
            }
            for code, labels in choices.items()
        ]
        rows.sort(key=lambda item: item["count"], reverse=True)
        option_tallies[field_name] = rows

        other_key = other_field_map.get(field_name)
        if other_key:
            collected: list[dict[str, str]] = []
            for sub in submissions:
                val = ((sub.get("answers") or {}).get(other_key) or "").strip()
                if val:
                    collected.append(
                        {
                            "submission_id": sub["id"],
                            "respondent_name": sub["respondent_name"],
                            "text": val,
                        }
                    )
            other_entries[field_name] = collected

    quick_wins = [
        item["code"]
        for item in b_ranking
        if item["readiness"] == "ready" and (item["mean"] >= 3.5 or item["top3_count"] > 0)
    ][:4]
    strategic_next = [
        item["code"]
        for item in b_ranking
        if item["readiness"] in {"partial", "expansion"}
        and (item["mean"] >= 3.5 or item["top3_count"] > 0)
    ][:4]

    return {
        "total_submissions": total,
        "latest_submitted_at": submissions[0]["submitted_at"] if submissions else None,
        "by_language": by_language,
        "by_role": dict(by_role),
        "b_priority_ranking": b_ranking,
        "option_tallies": option_tallies,
        "other_entries": other_entries,
        "direction_recommendations": {
            "quick_wins": quick_wins,
            "strategic_next": strategic_next,
        },
        "submissions": submissions,
    }


def _csv_safe_cell(value: Any) -> str:
    text = "" if value is None else str(value)
    if text and text[0] in {"=", "+", "-", "@", "\t", "\r"}:
        return "'" + text
    return text


def render_csv_export(submissions: list[dict[str, Any]], *, lang: SurveyLanguage = "vi") -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    b_codes = list(B_ITEMS.keys())
    headers = [
        "id",
        "submitted_at",
        "ui_language",
        "respondent_name",
        "respondent_employee_id",
        "respondent_role",
        "respondent_area",
        "A1",
        "A2_top_time_tasks",
        "A3_manual_tasks",
        "A4_data_sources",
        "A4_difficulty",
        "A5_periodic_reports",
        "A6_frequent_questions",
        "A7_late_detected_issues",
        "A8_audit_pressures",
        *b_codes,
        "B_top3",
        "C1_primary_users",
        "C2_usage_channels",
        "C3_languages",
        "C4_autonomy_level",
        "C5_data_restrictions",
        "C6_reliability_rules",
        "C7_success_kpis",
        "extra_notes",
        "admin_note",
    ]
    writer.writerow(headers)

    def _fmt_opts(field_name: str, codes: list[str], other_text: str = "") -> str:
        labels = [
            OPTION_SETS[field_name].get(c, {}).get(lang, c)
            for c in (codes or [])
        ]
        if other_text:
            labels.append(f"({other_text})")
        return "; ".join(labels)

    for sub in submissions:
        ans = sub.get("answers") or {}
        a2_joined = " | ".join(ans.get("A2_items") or [])
        role_code = sub.get("respondent_role") or "other"
        role_label = ROLE_LABELS.get(role_code, {}).get(lang, role_code)
        if sub.get("respondent_role_other"):
            role_label = f"{role_label} ({sub['respondent_role_other']})"

        ratings = ans.get("B_ratings") or {}
        row = [
            sub["id"],
            sub["submitted_at"],
            sub["ui_language"],
            sub["respondent_name"],
            sub.get("respondent_employee_id", ""),
            role_label,
            sub.get("respondent_area", ""),
            _fmt_opts("A1", ans.get("A1") or [], ans.get("A1_other", "")),
            a2_joined,
            _fmt_opts("A3", ans.get("A3") or [], ans.get("A3_other", "")),
            _fmt_opts("A4_sources", ans.get("A4_sources") or [], ans.get("A4_sources_other", "")),
            ans.get("A4_difficulty", ""),
            ans.get("A5", ""),
            ans.get("A6", ""),
            ans.get("A7", ""),
            _fmt_opts("A8", ans.get("A8") or [], ans.get("A8_other", "")),
            *[ratings.get(code, "") for code in b_codes],
            ", ".join(ans.get("B_top3") or []),
            _fmt_opts("C1", ans.get("C1") or []),
            _fmt_opts("C2", ans.get("C2") or []),
            _fmt_opts("C3", ans.get("C3") or []),
            _fmt_opts("C4", ans.get("C4") or [], ans.get("C4_other", "")),
            ans.get("C5", ""),
            _fmt_opts("C6", ans.get("C6") or []),
            _fmt_opts("C7", ans.get("C7") or [], ans.get("C7_other", "")),
            ans.get("extra_notes", ""),
            sub.get("admin_note", ""),
        ]
        writer.writerow([_csv_safe_cell(cell) for cell in row])

    return ("﻿" + buf.getvalue()).encode("utf-8")


def render_markdown_report(summary: dict[str, Any], *, lang: SurveyLanguage = "vi") -> str:
    total = summary["total_submissions"]
    lines: list[str] = []
    if lang == "ja":
        lines.append("# QA部門 AIエージェント活用ニーズ調査 — 集計レポート")
        lines.append(
            f"- 回答総数: **{total}件** (日本語: {summary['by_language']['ja']} / ベトナム語: {summary['by_language']['vi']})"
        )
        lines.append("")
        lines.append("## 1. 支援テーマ優先度ランキング（B1〜B10）")
        lines.append("| 順位 | コード | テーマ | 平均 (1-5) | Top 3選択数 | 優先指数 |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
    else:
        lines.append("# Báo cáo tổng hợp khảo sát nhu cầu AI Agent – Bộ phận QA")
        lines.append(
            f"- Tổng số phiếu: **{total}** (Tiếng Nhật: {summary['by_language']['ja']} / Tiếng Việt: {summary['by_language']['vi']})"
        )
        lines.append("")
        lines.append("## 1. Bảng xếp hạng ưu tiên nhu cầu hỗ trợ (B1–B10)")
        lines.append("| Hạng | Mã | Hạng mục hỗ trợ | Điểm TB (1-5) | Lượt chọn Top 3 | Chỉ số ưu tiên |")
        lines.append("| --- | --- | --- | --- | --- | --- |")

    for idx, item in enumerate(summary["b_priority_ranking"], start=1):
        label = item["label_ja"] if lang == "ja" else item["label_vi"]
        lines.append(
            f"| {idx} | **{item['code']}** | {label} | {item['mean']:.2f} | {item['top3_count']}/{total} ({item['top3_pct']}%) | {item['priority_index']} |"
        )

    rec = summary["direction_recommendations"]
    lines.append("")
    if lang == "ja":
        lines.append("## 2. 推奨ロードマップ方向性")
        lines.append(f"- **即時着手候補（Meibook既存基盤あり）:** {', '.join(rec['quick_wins']) or '—'}")
        lines.append(f"- **次期拡張テーマ（データ連携・OCR等）:** {', '.join(rec['strategic_next']) or '—'}")
    else:
        lines.append("## 2. Đề xuất hướng triển khai")
        lines.append(f"- **Ưu tiên làm ngay (Meibook đã sẵn nền tảng):** {', '.join(rec['quick_wins']) or '—'}")
        lines.append(
            f"- **Mở rộng giai đoạn tiếp theo (cần tích hợp dữ liệu / OCR):** {', '.join(rec['strategic_next']) or '—'}"
        )

    return "\n".join(lines) + "\n"


def create_qa_survey_router(
    *,
    store: QaSurveyStore,
    employee_verifier: Callable[[Optional[str]], Any],
    env: Optional[Mapping[str, str]] = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/surveys/qa", tags=["qa-survey"])
    submit_windows: dict[str, Deque[float]] = defaultdict(deque)
    auth_fail_windows: dict[str, Deque[float]] = defaultdict(deque)

    def _client_ip(request: Request) -> str:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    def _check_rate(
        buckets: dict[str, Deque[float]],
        key: str,
        *,
        limit: int,
        window_s: float,
        code: str,
    ) -> None:
        now = time.monotonic()
        dq = buckets[key]
        while dq and now - dq[0] > window_s:
            dq.popleft()
        if len(dq) >= limit:
            raise HTTPException(
                status_code=429,
                detail={"code": code, "message": "Too many requests. Please wait before retrying."},
            )

    def _resolve_admin_policy() -> Optional[dict[str, Any]]:
        source = os.environ if env is None else env
        env_ids_raw = (source.get("QA_SURVEY_ADMIN_EMPLOYEE_IDS") or "").strip()
        env_key = (source.get("QA_SURVEY_ADMIN_KEY") or "").strip()
        if env_ids_raw and env_key:
            allowed = {
                part.strip()
                for part in env_ids_raw.split(",")
                if EMPLOYEE_CODE_RE.fullmatch(part.strip()) and part.strip() != GUEST_EMPLOYEE_ID
            }
            if allowed:
                return {"mode": "env", "allowed_employee_ids": allowed, "env_key": env_key}
        db_cfg = store.load_admin_config()
        if db_cfg and db_cfg.get("allowed_employee_ids") and db_cfg.get("key_hash_sha256"):
            return {"mode": "db", **db_cfg}
        return None

    auth_lock = threading.Lock()

    def _authorize_admin(request: Request, employee_id: Optional[str], admin_key: Optional[str]):
        # Keep the rate check and failure accounting atomic across worker threads.
        with auth_lock:
            return _check_admin(request, employee_id, admin_key)

    def _check_admin(
        request: Request,
        employee_id: Optional[str],
        admin_key: Optional[str],
    ) -> Any:
        ip = _client_ip(request)
        _check_rate(auth_fail_windows, ip, limit=8, window_s=300.0, code="TOO_MANY_AUTH_ATTEMPTS")

        policy = _resolve_admin_policy()
        if policy is None:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "QA_SURVEY_RESULTS_NOT_CONFIGURED",
                    "message": "Trang kết quả khảo sát chưa được cấu hình khóa quản trị.",
                },
            )

        clean_emp = (employee_id or "").strip()
        clean_key = (admin_key or "").strip()
        if not clean_emp or not clean_key or clean_emp == GUEST_EMPLOYEE_ID:
            auth_fail_windows[ip].append(time.monotonic())
            raise HTTPException(
                status_code=403,
                detail={
                    "code": "SURVEY_ADMIN_FORBIDDEN",
                    "message": "Mã nhân viên hoặc mã khóa riêng không hợp lệ.",
                },
            )

        if policy["mode"] == "env":
            expected_digest = hashlib.sha256(policy["env_key"].encode("utf-8")).digest()
            given_digest = hashlib.sha256(clean_key.encode("utf-8")).digest()
            key_ok = hmac.compare_digest(given_digest, expected_digest)
        else:
            computed = _pbkdf2_hex(clean_key, policy["key_salt"])
            key_ok = hmac.compare_digest(computed, policy["key_hash_sha256"])

        emp_allowed = clean_emp in policy["allowed_employee_ids"]
        employee = None
        if emp_allowed:
            try:
                employee = employee_verifier(clean_emp)
            except HTTPException:
                employee = None

        if not (key_ok and emp_allowed and employee is not None and employee.id != GUEST_EMPLOYEE_ID):
            auth_fail_windows[ip].append(time.monotonic())
            raise HTTPException(
                status_code=403,
                detail={
                    "code": "SURVEY_ADMIN_FORBIDDEN",
                    "message": "Mã nhân viên được cấp quyền hoặc mã khóa riêng không đúng.",
                },
            )
        return employee

    @router.get("/meta")
    def survey_meta() -> dict[str, Any]:
        return {
            "enabled": True,
            "supported_languages": ["vi", "ja"],
            "admin_configured": _resolve_admin_policy() is not None,
        }

    @router.post("/submissions", status_code=201)
    async def submit_survey(payload: QaSurveySubmissionIn, request: Request) -> dict[str, str]:
        ip = _client_ip(request)
        _check_rate(submit_windows, ip, limit=20, window_s=600.0, code="TOO_MANY_SUBMISSIONS")
        submit_windows[ip].append(time.monotonic())
        return await run_in_threadpool(store.insert_submission, payload)

    @router.post("/admin/verify")
    def verify_admin(body: QaSurveyAdminVerifyIn, request: Request) -> dict[str, Any]:
        employee = _authorize_admin(request, body.employee_id, body.admin_key)
        return {
            "authorized": True,
            "employee_id": employee.id,
            "employee_name": employee.name,
            "department": getattr(employee, "department", ""),
        }

    @router.get("/results")
    def get_results(
        request: Request,
        x_survey_employee_id: Optional[str] = Header(default=None),
        x_survey_admin_key: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        employee = _authorize_admin(request, x_survey_employee_id, x_survey_admin_key)
        submissions = store.list_submissions()
        summary = build_qa_survey_summary(submissions)
        summary["viewer"] = {
            "employee_id": employee.id,
            "employee_name": employee.name,
        }
        return summary

    @router.put("/submissions/{submission_id}/notes")
    def save_submission_note(
        submission_id: str,
        body: QaSurveyAdminNoteIn,
        request: Request,
        x_survey_employee_id: Optional[str] = Header(default=None),
        x_survey_admin_key: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        _authorize_admin(request, x_survey_employee_id, x_survey_admin_key)
        updated = store.update_admin_note(submission_id, body.admin_note)
        if not updated:
            raise HTTPException(status_code=404, detail="Submission not found.")
        return {"submission_id": submission_id, "admin_note": body.admin_note}

    @router.get("/export")
    def export_results(
        request: Request,
        format: Literal["csv", "json", "markdown"] = Query(default="csv"),
        lang: SurveyLanguage = Query(default="vi"),
        x_survey_employee_id: Optional[str] = Header(default=None),
        x_survey_admin_key: Optional[str] = Header(default=None),
    ) -> Response:
        _authorize_admin(request, x_survey_employee_id, x_survey_admin_key)
        submissions = store.list_submissions()
        date_tag = datetime.now(timezone.utc).strftime("%Y%m%d")

        if format == "csv":
            content = render_csv_export(submissions, lang=lang)
            return Response(
                content=content,
                media_type="text/csv; charset=utf-8",
                headers={
                    "Content-Disposition": f'attachment; filename="qa_ai_survey_{lang}_{date_tag}.csv"'
                },
            )
        summary = build_qa_survey_summary(submissions)
        if format == "markdown":
            md = render_markdown_report(summary, lang=lang)
            return Response(
                content=md.encode("utf-8"),
                media_type="text/markdown; charset=utf-8",
                headers={
                    "Content-Disposition": f'attachment; filename="qa_ai_survey_report_{lang}_{date_tag}.md"'
                },
            )
        return Response(
            content=json.dumps(summary, ensure_ascii=False, indent=2).encode("utf-8"),
            media_type="application/json; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="qa_ai_survey_{date_tag}.json"'
            },
        )

    return router
