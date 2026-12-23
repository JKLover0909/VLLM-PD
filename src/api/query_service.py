"""Shared JSON and SSE routing after hardware and access checks."""

import inspect
from typing import Any, Dict

from fastapi import HTTPException

from src.api.research_topics import validate_research_topic
from src.api.schemas import QueryRequest
from src.integrations.mes_query_service import MesQueryOutcome, MesQueryStreamOutcome


def _mes_method_kwargs(method: Any, req: QueryRequest, question: str) -> Dict[str, Any]:
    """Call legacy tuple services without masking TypeError raised inside them."""
    parameters = inspect.signature(method).parameters
    kwargs: Dict[str, Any] = {"question": question, "model": req.model}
    if "language" in parameters:
        kwargs["language"] = req.ui_language
    return kwargs


async def dispatch_query(
    req: QueryRequest, question: str, current_user: dict | None, *,
    streaming: bool, rag, mes, cctvai,
) -> MesQueryOutcome | MesQueryStreamOutcome:
    outcome = MesQueryStreamOutcome if streaming else MesQueryOutcome
    if req.mode in {"mkac", "research"}:
        query = rag.query_stream if streaming else rag.query
        result = await query(
            session_id=req.session_id,
            question=question,
            model=req.model,
            mode=req.mode,
            current_user=current_user,
            conversation_context=req.conversation_context,
            research_topic=validate_research_topic(req.research_topic),
            research_scope=req.research_scope,
        )
        return outcome(*result)

    if req.mode == "mes":
        method = getattr(mes, "query_stream_outcome" if streaming else "query_outcome", None)
        if method is None:
            legacy = mes.query_stream if streaming else mes.query
            result = await legacy(**_mes_method_kwargs(legacy, req, question))
            return outcome(*result)
    elif req.mode == "wms":
        method = getattr(mes, "query_wms_stream_outcome" if streaming else "query_wms_outcome", None)
    elif req.mode == "cctvai":
        method = getattr(cctvai, "query_cctvai_stream_outcome" if streaming else "query_cctvai_outcome", None)
    else:
        raise HTTPException(400, f"Unsupported query mode: {req.mode}")

    if not callable(method):
        label = "CCTVAI" if req.mode == "cctvai" else req.mode.upper()
        channel = "streaming " if streaming else ""
        raise HTTPException(503, f"{label} {channel}query service is not available.")
    return await method(question=question, model=req.model, language=req.ui_language)
