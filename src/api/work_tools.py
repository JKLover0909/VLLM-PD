"""Read-only adapters; resolve live services lazily after FastAPI startup."""

import asyncio
import re
from pathlib import Path

from src.api import chat_stream, chat_web, config
from src.api.chat_files import build_context
from src.api.research_topics import (
    research_topic_category,
    research_topic_ids,
)
from src.api.work_agent import MAX_TOOL_CHARS, ToolResult
from src.integrations.mes_wms_contract import REASON_SQL_AGENT_UNVERIFIED


def _fact(text, title, unverified=False, sources=None):
    if not text:
        return ToolResult('Không tìm thấy thông tin phù hợp.', status='NOT_FOUND')
    return ToolResult(text, sources or [{'title': title}], unverified)


def _documents(
    rag, question, *, research, guest, topic=None, public_only=False
):
    # Never fall back to an upload session or an external web search here.
    store = rag.docjp_vector_store if research else rag.mkac_vector_store
    if store is None:
        return ToolResult('Kho tài liệu không khả dụng.', status='UNAVAILABLE')
    if guest and not public_only:
        return ToolResult('Tài liệu này chưa được xác nhận là public.')
    if research and topic != 'all':
        topic = topic or 'general_affairs'
        if topic not in research_topic_ids():
            return ToolResult('Nhóm tài liệu không hợp lệ.')
    elif research and 'all' not in research_topic_ids():
        return ToolResult('Không được phép tìm trên toàn bộ kho tài liệu.')
    query = question if research else rag._mkac_retrieval_question(question)
    threshold = (
        config.RESEARCH_SCORE_THRESHOLD
        if research
        else rag._mkac_retrieval_threshold(question)
    )
    filters = {}
    if research:
        category = research_topic_category(topic)
        if category:
            filters['category'] = category
        if guest:
            filters['visibility'] = 'public'
    elif guest:
        filters['visibility'] = 'public'
    hits = store.search(
        session_id=config.DOCJP_SESSION_ID if research else 'mkac',
        query_embedding=rag.embedder.embed_query(query), top_k=6,
        score_threshold=threshold,
        metadata_filters=filters or None,
    )
    if not research:
        hits = rag._filter_relative_results(
            rag._filter_mkac_results_by_intent(question, hits)
        )
    excerpts, sources = [], []
    remaining = MAX_TOOL_CHARS
    for hit in hits:
        chunk = hit.chunk
        if guest and (chunk.metadata or {}).get('visibility') != 'public':
            continue
        if not chunk.text.strip() or remaining < 160:
            continue
        filename = Path(chunk.source_file).name[:140]
        title = f'{filename} · p. {chunk.page_number}'
        source = {
            'title': title,
            'file': filename,
            'page': chunk.page_number,
            'score': round(hit.score, 4),
            'type': chunk.content_type,
            'preview': chunk.text[:200],
            'source_scope': 'topic' if research else 'topic',
            'mode': 'research' if research else 'mkac',
        }
        part = f'[{title}] {chunk.text.strip()}'[:min(1600, remaining)]
        excerpts.append(part)
        sources.append(source)
        remaining -= len(part) + 2
    topic_label = topic or 'company'
    if guest:
        topic_label += ' · public-only'
    return ToolResult(
        '\n\n'.join(excerpts) or 'Không tìm thấy tài liệu phù hợp.',
        sources,
        details={'retrieval_scope': topic_label},
        status='VERIFIED' if sources else 'NOT_FOUND',
    )


_LIST_REQUEST = re.compile(
    r'danh sách|liệt kê|thành viên|ai là|những ai|名簿|一覧|メンバー', re.IGNORECASE
)


def _department_profiles_text(profiles, question):
    """Compact roster facts; names only when the user asked for a list, never IDs."""
    lines = []
    for profile in profiles or []:
        lines.append(
            f"Phòng {profile.get('department')}: {profile.get('size', 0)} nhân sự."
        )
        if profile.get('heads'):
            lines.append('Trưởng phòng: ' + ', '.join(profile['heads']))
        if profile.get('deputies'):
            lines.append('Phó phòng: ' + ', '.join(profile['deputies']))
        if _LIST_REQUEST.search(question or ''):
            members = [
                f"{m.get('name')} ({m.get('position')})"
                for m in profile.get('members', [])[:60]
            ]
            if members:
                lines.append('Thành viên: ' + '; '.join(members))
    return '\n'.join(lines)


def build_backends(directory, service, pipeline):
    async def web(args, ctx):
        if not chat_stream.CHAT_WEB_SEARCH_ENABLED:
            return ToolResult('Tìm web hiện không được bật.', status='UNAVAILABLE')
        if not chat_stream.web_search_ready():
            return ToolResult('Tìm web hiện không được cấu hình.', status='UNAVAILABLE')
        query = chat_web.clean_query(args['question'])
        results = await asyncio.to_thread(
            chat_stream._web_search,
            query,
            max_results=4,
            timeout=chat_stream.CHAT_WEB_TIMEOUT,
            region=chat_web.region_for(ctx.language),
        )
        sources = [
            {'title': item.title, 'url': item.url}
            for item in results
        ]
        text = chat_web.format_results(results, MAX_TOOL_CHARS)
        return ToolResult(text or 'Tìm web không có kết quả.', sources,
                          status='UNVERIFIED' if sources else 'NOT_FOUND')

    async def attachments(args, ctx):
        files = chat_stream.STORE.get_many(
            ctx.employee.id, args['attachment_ids']
        )
        doc = await asyncio.to_thread(
            build_context, files, args['question'], MAX_TOOL_CHARS,
            chat_stream._embedder_getter(),
        )
        sources = [
            {
                'title': item.get('name', 'Tệp đính kèm'),
                'type': 'attachment',
                'preview': f"{item.get('used', 0)}/{item.get('total', 0)} chunks",
            }
            for item in doc.used
        ]
        return ToolResult(doc.text or 'Không trích được văn bản từ tệp.', sources,
                          status='PARTIAL' if doc.partial else 'VERIFIED' if doc.text else 'NOT_FOUND')

    async def hr(args, ctx):
        question = args['question']
        text = await asyncio.to_thread(
            directory().structured_answer_for_question, question,
            current_department=ctx.employee.department, language=ctx.language,
        )
        if not text:
            # Same department context the legacy HR route gives its model.
            profiles = await asyncio.to_thread(
                directory().department_context_for_question, question,
                current_department=ctx.employee.department,
            )
            text = _department_profiles_text(profiles, question)
        return _fact(text, 'HR · SQLite')

    async def mes(args, ctx):
        outcome = await service().query_outcome(
            args['question'], 'auto', language=ctx.language
        )
        title = (
            'MES · snapshot'
            if outcome.answer_scope == 'mes_database'
            else 'MES'
        )
        # MES currently returns generated prose even for a database route.
        return _fact(outcome.answer, title, unverified=True)

    async def wms(args, ctx):
        result = await service().query_wms_outcome(
            args['question'], 'auto', language=ctx.language
        )
        meta = result.wms_metadata or {}
        reasons = meta.get('reason_codes') or []
        inferred = meta.get('intent') == 'wms_sql_agent_answer' or REASON_SQL_AGENT_UNVERIFIED in reasons
        uncertain = inferred or meta.get('status') != 'AVAILABLE'
        title = f"WMS · {meta.get('status', 'UNKNOWN')} · {meta.get('source_as_of') or 'snapshot'}"
        fact = _fact(
            f'{title}\n{result.answer}',
            title,
            uncertain,
            [{
                'title': title,
                'page': None,
                'score': None,
                'type': 'database',
                'preview': f"{meta.get('status')} {meta.get('source_as_of')}",
                'sql_unverified': inferred,
            }],
        )

        if meta.get('intent') in {'wms_disabled', 'wms_unavailable', 'wms_incompatible', 'wms_query_error'}:
            return ToolResult(fact.text, fact.sources, status='UNAVAILABLE')
        state = meta.get('status')
        if state in {'PARTIAL', 'UNAVAILABLE', 'NOT_FOUND', 'ERROR'}:
            return ToolResult(fact.text, fact.sources, status=state)
        return fact

    async def policy(args, ctx):
        public_only = bool(args.get('public_only', False))
        if ctx.is_guest and not public_only:
            return ToolResult("Không tìm thấy tài liệu public trong snapshot này.")
        return await asyncio.to_thread(
            _documents,
            pipeline(),
            args['question'],
            research=False,
            guest=ctx.is_guest,
            public_only=public_only,
        )

    async def research(args, ctx):
        public_only = bool(args.get('public_only', False))
        if ctx.is_guest and not public_only:
            return ToolResult(
                "Không tìm thấy tài liệu public trong topic được phép."
            )
        return await asyncio.to_thread(
            _documents,
            pipeline(),
            args['question'],
            research=True,
            guest=ctx.is_guest,
            topic=args['topic'],
            public_only=public_only,
        )

    return dict(
        hr_directory=hr,
        mes_data=mes,
        wms_inventory=wms,
        company_docs=policy,
        research_docs=research,
        web_search=web,
        chat_attachments=attachments,
    )
