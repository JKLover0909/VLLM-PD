"""Retrieve scoped context and image references before answer generation."""

import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.rag.embedder import Embedder
from src.rag.upload_versions import active_versions, document_path
from src.rag.vector_store import SearchResult, VectorStore
from src.rag.web_search import WebSearcher

logger = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
MKAC_WEB_CONTEXT_MARKERS = (
    "mkac", "meiko", "công ty", "doanh nghiệp", "website", "trang web",
    "lĩnh vực hoạt động", "ngành nghề", "hồ sơ đăng ký", "đăng ký đầu tư",
    "dự án đầu tư", "business", "company", "corporate", "事業", "会社",
    "企業", "公式サイト",
)


def _has_mkac_web_context(question: str) -> bool:
    normalized = (question or "").lower()
    return any(marker in normalized for marker in MKAC_WEB_CONTEXT_MARKERS)


def env_int(name: str, default: int, *, minimum: int = 1, maximum: int = 4096) -> int:
    """Read a bounded integer environment setting."""
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


class DocumentRetrieval:
    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        mkac_vector_store: VectorStore | None,
        docjp_vector_store: VectorStore | None,
        web_searcher: WebSearcher | None,
        top_k: int,
        score_threshold: float,
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.mkac_vector_store = mkac_vector_store
        self.docjp_vector_store = docjp_vector_store
        self.web_searcher = web_searcher
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.mkac_score_threshold = float(os.getenv("MKAC_SCORE_THRESHOLD", "0.38"))

    def _retrieve(
        self,
        session_id: str,
        question: str,
        top_k: int | None = None,
    ) -> List[SearchResult]:
        """
        Tìm kiếm ngữ nghĩa từ Vector Store.
        """
        query_embedding = self.embedder.embed_query(question)
        results = self.vector_store.search(
            session_id=session_id,
            query_embedding=query_embedding,
            top_k=top_k or self.top_k,
            score_threshold=self.score_threshold
        )
        logger.info("Retrieved %s session chunks", len(results))
        return results

    def _prepare_query_context(
        self,
        session_id: str,
        question: str,
        mode: str,
        research_topic: str | None = None,
        research_scope: str | None = None,
    ) -> Tuple[List[SearchResult], List[Path], str]:
        resolved_research_scope = research_scope or (
            "topic" if research_topic else "upload"
        )
        if mode == "research" and resolved_research_scope == "topic" and research_topic:
            return self._prepare_research_query_context(
                session_id=session_id,
                question=question,
                research_topic=research_topic,
            )
        if mode == "mkac":
            if self.mkac_vector_store is None:
                logger.warning("MKAC vector store is not configured.")
                return self._web_or_general(question)
            retrieval_question = self._mkac_retrieval_question(question)
            retrieval_threshold = self._mkac_retrieval_threshold(question)
            query_embedding = self.embedder.embed_query(retrieval_question)
            results = self.mkac_vector_store.search(
                session_id="mkac",
                query_embedding=query_embedding,
                top_k=self.top_k,
                score_threshold=retrieval_threshold,
            )
            results = [
                result
                for result in results
                if result.score >= retrieval_threshold
            ]
            results = self._filter_mkac_results_by_intent(question, results)
            results = self._filter_relative_results(results)
            logger.info(
                "Retrieved %s MKAC chunks with scores=%s",
                len(results),
                [round(result.score, 4) for result in results],
            )
            if not results:
                return self._web_or_general(question)
            images = (
                self._result_image_paths(results)
                if self._question_needs_vision(question)
                else []
            )
            return results, images, "mkac"

        results = self._retrieve(
            session_id,
            question,
            env_int("RESEARCH_TOP_K", 5, minimum=3, maximum=8),
        )
        images = self._session_image_paths(session_id)
        if self._question_needs_vision(question):
            images = list(
                dict.fromkeys([*images, *self._result_image_paths(results)])
            )[:2]
        return results, images, "research"

    def _prepare_research_query_context(
        self,
        *,
        session_id: str,
        question: str,
        research_topic: str,
    ) -> Tuple[List[SearchResult], List[Path], str]:
        """Retrieve từ kho DocJP theo nhóm chủ đề đã chọn.

        ``research_topic`` là topic id đã được validate ở tầng API. Session của
        request chỉ là phiên hội thoại; retrieval luôn dùng session cố định của
        collection DocJP, thu hẹp thêm bằng ``metadata.category`` trừ khi chọn
        ``all``.
        """
        from src.api.research_topics import research_topic_category

        store = self.docjp_vector_store
        if store is None:
            logger.warning(
                "DocJP vector store is not configured; research topic %r "
                "falls back to session documents.",
                research_topic,
            )
            results = self._retrieve(
                session_id,
                question,
                env_int("RESEARCH_TOP_K", 5, minimum=3, maximum=8),
            )
            return results, [], "research"

        category = research_topic_category(research_topic)
        metadata_filters = {"category": category} if category else None
        docjp_session_id = os.getenv("DOCJP_SESSION_ID", "docjp")
        query_embedding = self.embedder.embed_query(question)
        results = store.search(
            session_id=docjp_session_id,
            query_embedding=query_embedding,
            top_k=env_int("RESEARCH_TOP_K", 6, minimum=3, maximum=12),
            score_threshold=float(os.getenv("RESEARCH_SCORE_THRESHOLD", "0.35")),
            metadata_filters=metadata_filters,
        )
        logger.info(
            "Retrieved %s DocJP chunks for topic=%s with scores=%s",
            len(results),
            research_topic,
            [round(result.score, 4) for result in results],
        )
        return results, [], "research"

    def _web_or_general(
        self,
        question: str,
    ) -> Tuple[List[SearchResult], List[Path], str]:
        if (
            self.web_searcher is not None
            and _has_mkac_web_context(question)
        ):
            web_results = self.web_searcher.search(question)
            if web_results:
                return web_results, [], "web"
        return [], [], "general"

    @staticmethod
    def _mkac_retrieval_question(question: str) -> str:
        """Keep company identity terms only when the question is about identity."""
        normalized = question.lower()
        if DocumentRetrieval._is_employee_statistics_question(question):
            return (
                f"{question}\n"
                "Thống kê nhân sự MKAC, danh sách khám sức khỏe 2026, "
                "số nhân sự có mã ID, số phòng ban, mỗi phòng ban có bao nhiêu người, "
                "thông tin lãnh đạo, giám đốc, phó tổng giám đốc, tổng giám đốc."
            )
        identity_keywords = {
            "viết tắt",
            "tên công ty",
            "tên pháp lý",
            "tên doanh nghiệp",
            "mã số doanh nghiệp",
            "mã số thuế",
            "enterprise id",
            "legal name",
            "abbreviation",
        }
        if any(keyword in normalized for keyword in identity_keywords):
            return question

        cleaned = re.sub(
            r"\b(công ty cổ phần meiko automation|meiko automation joint stock company|mkac)\b",
            " ",
            question,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.-")
        return cleaned or question

    def _mkac_retrieval_threshold(self, question: str) -> float:
        if self._is_employee_statistics_question(question):
            return min(self.mkac_score_threshold, 0.34)
        if self._is_company_profile_question(question):
            return 0.42
        return self.mkac_score_threshold

    @classmethod
    def _filter_mkac_results_by_intent(
        cls,
        question: str,
        results: List[SearchResult],
    ) -> List[SearchResult]:
        if cls._is_employee_statistics_question(question):
            employee_categories = {"employee_statistics", "employee_directory"}
            employee_results = [
                result
                for result in results
                if (result.chunk.metadata or {}).get("category") in employee_categories
            ]
            return employee_results or results
        if not cls._is_company_profile_question(question):
            return results
        legal_categories = {"corporate_identity", "investment_registration"}
        legal_results = [
            result
            for result in results
            if (result.chunk.metadata or {}).get("category") in legal_categories
        ]
        return legal_results or results

    @staticmethod
    def _is_company_profile_question(question: str) -> bool:
        normalized = question.lower()
        keywords = {
            "lĩnh vực hoạt động",
            "ngành nghề",
            "hồ sơ đăng ký",
            "đăng ký đầu tư",
            "dự án đầu tư",
            "business activities",
            "business lines",
        }
        return any(keyword in normalized for keyword in keywords)

    @staticmethod
    def _is_employee_statistics_question(question: str) -> bool:
        normalized = question.lower()
        keywords = {
            "nhân sự",
            "bao nhiêu nhân viên",
            "số nhân viên",
            "danh sách nhân viên",
            "bao nhiêu người",
            "số người",
            "phòng ban",
            "bộ phận",
            "mỗi phòng",
            "mỗi phòng ban",
            "trưởng phòng",
            "phó phòng",
            "giám đốc",
            "tổng giám đốc",
            "phó tổng giám đốc",
            "mã nhân viên",
            "employee count",
            "employee list",
            "department",
            "director",
        }
        return any(keyword in normalized for keyword in keywords)

    @staticmethod
    def _is_current_user_question(question: str) -> bool:
        normalized = question.lower()
        personal_markers = {
            "tôi",
            "mình",
            "của tôi",
            "của mình",
            "tên tôi",
            "tôi tên",
            "tôi là ai",
            "mã nhân viên của tôi",
            "bộ phận của tôi",
            "phòng ban của tôi",
            "tôi làm bộ phận",
            "tôi thuộc bộ phận",
            "tôi làm phòng",
            "công ty của tôi",
            "công ty của mình",
            "my name",
            "my company",
            "my department",
        }
        if not any(marker in normalized for marker in personal_markers):
            return False
        topics = {
            "tên",
            "họ tên",
            "bộ phận",
            "phòng ban",
            "chức danh",
            "vị trí",
            "trưởng phòng",
            "phó phòng",
            "bao nhiêu người",
            "số người",
            "name",
            "department",
            "position",
            "manager",
        }
        return any(topic in normalized for topic in topics)

    @staticmethod
    def _is_current_company_question(question: str) -> bool:
        normalized = question.lower()
        personal_company_markers = {
            "công ty của tôi",
            "công ty của mình",
            "tên công ty tôi",
            "tên công ty của tôi",
            "tôi làm công ty nào",
            "tôi thuộc công ty nào",
            "my company",
        }
        name_markers = {
            "tên gì",
            "tên là gì",
            "tên công ty",
            "công ty nào",
            "company name",
            "what company",
        }
        return any(marker in normalized for marker in personal_company_markers) and any(
            marker in normalized for marker in name_markers
        )

    @staticmethod
    def _has_employee_directory_context(current_user: Dict[str, Any]) -> bool:
        return bool(
            current_user.get("queried_departments")
            or current_user.get("queried_people")
        )

    @staticmethod
    def _question_needs_vision(question: str) -> bool:
        normalized = question.lower()
        keywords = {
            "ảnh",
            "hình",
            "sơ đồ",
            "biểu đồ",
            "bảng",
            "chart",
            "image",
            "diagram",
            "table",
        }
        return any(keyword in normalized for keyword in keywords)

    @staticmethod
    def _filter_relative_results(
        results: List[SearchResult],
        relative_floor: float = 0.85,
    ) -> List[SearchResult]:
        """Drop weak tail matches that are far below the best MKAC result."""
        if not results:
            return []
        minimum = results[0].score * relative_floor
        return [result for result in results if result.score >= minimum]

    @staticmethod
    def _result_image_paths(results: List[SearchResult]) -> List[Path]:
        paths: List[Path] = []
        seen = set()
        for result in results:
            image_path = (result.chunk.metadata or {}).get("image_path")
            if not image_path or image_path in seen:
                continue
            path = Path(image_path)
            if path.exists():
                paths.append(path)
                seen.add(image_path)
            if len(paths) >= 2:
                break
        return paths

    def _session_image_paths(self, session_id: str) -> List[Path]:
        """Return uploaded image paths for a session, if any."""
        upload_dir = getattr(self.vector_store, "upload_root", None) or Path(os.getenv("UPLOAD_DIR", "./uploads"))
        session_dir = upload_dir / session_id
        if not session_dir.is_dir():
            return []
        versions = active_versions(session_dir)
        candidates = {name for name in versions if Path(name).suffix.lower() in IMAGE_EXTENSIONS}
        candidates.update(
            path.name for path in session_dir.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file()
        )
        # Most sessions contain documents only. Avoid scrolling all of their
        # chunks just to learn that there are no standalone images.
        if not candidates:
            return []
        info = self.vector_store.get_session_info(session_id) or {}
        paths = []
        for filename in info.get("files", []):
            if filename in candidates:
                path = document_path(session_dir, filename, versions)
                if path.is_file():
                    paths.append(path.resolve())
        return paths
