import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

from src.api.work_agent import Context
from src.api.work_tools import build_backends
from src.auth.employee_directory import GUEST_EMPLOYEE_ID


def test_cross_domain_read_only_adapters():
    directory = NS(
        structured_answer_for_question=Mock(return_value='Team A: 12')
    )
    service = NS(
        query_outcome=AsyncMock(
            return_value=NS(answer='9 lots', answer_scope='mes_database')
        ),
        query_wms_outcome=AsyncMock(
            return_value=NS(
                answer='5 parts',
                wms_metadata={
                    'intent': 'wms_sql_agent_answer',
                    'status': 'PARTIAL',
                    'source_as_of': '2025-01-01',
                },
            )
        ),
    )
    backends = build_backends(lambda: directory, lambda: service, lambda: None)
    ctx = Context(NS(id='synthetic', department='A'), 'vi')
    hr, mes, wms = [
        asyncio.run(backends[name]({'question': 'test'}, ctx))
        for name in ('hr_directory', 'mes_data', 'wms_inventory')
    ]
    assert '12' in hr.text and '9 lots' in mes.text
    assert wms.unverified and '2025-01-01' in wms.text
    assert wms.sources[0]['sql_unverified'] is True
    assert all(result.sources for result in (hr, mes, wms))
    assert set(backends) == {
        'hr_directory', 'company_docs', 'research_docs',
        'chat_attachments', 'web_search', 'mes_data', 'wms_inventory',
    }


def test_guest_retrieval_filters_before_search_and_never_uses_private_chunks():
    chunk = NS(
        source_file='private.pdf',
        text='restricted',
        page_number=1,
        content_type="text",
        metadata={},
    )
    search = Mock(return_value=[NS(chunk=chunk, score=0.9)])
    rag = NS(
        docjp_vector_store=NS(search=search),
        embedder=NS(embed_query=lambda q: [1]),
    )
    tools = build_backends(lambda: None, lambda: None, lambda: rag)
    ctx = Context(NS(id=GUEST_EMPLOYEE_ID), 'vi')
    answer = asyncio.run(
        tools['research_docs'](
            {'question': 'demo', 'topic': 'general_affairs'}, ctx
        )
    )
    assert answer.text == 'Không tìm thấy tài liệu public trong topic được phép.'
    assert search.call_count == 0
    answer = asyncio.run(
        tools['research_docs'](
            {'question': 'demo', 'topic': 'all'}, ctx
        )
    )
    assert answer.text == 'Không tìm thấy tài liệu public trong topic được phép.'

    # Public documents are searched only within the approved guest category.
    answer = asyncio.run(
        tools['research_docs'](
            {
                'question': 'demo',
                'topic': 'general_affairs',
                'public_only': True,
            },
            ctx,
        )
    )
    assert search.call_args.kwargs['metadata_filters'] == {
        'category': 'general_affairs',
        'visibility': 'public',
    }
    assert 'restricted' not in answer.text and not answer.sources
    chunk.metadata = {'visibility': 'public'}
    chunk.text = 'approved sample'
    answer = asyncio.run(
        tools['research_docs'](
            {
                'question': 'demo',
                'topic': 'general_affairs',
                'public_only': True,
            },
            ctx,
        )
    )
    assert 'approved sample' in answer.text and answer.sources


def test_attachment_backend_reads_owner_files_and_reports_usage(monkeypatch):
    from src.api import chat_stream

    seen = {}
    attachment = NS(kind='document', filename='note.txt', chunks=['Mã ZEBRA-9042'],
                    image_b64=None)

    def get_many(owner, ids):
        seen['owner'], seen['ids'] = owner, list(ids)
        return [attachment]

    monkeypatch.setattr(chat_stream, 'STORE', NS(get_many=get_many))
    tools = build_backends(lambda: None, lambda: None, lambda: None)
    ctx = Context(NS(id='emp1'), 'vi')
    result = asyncio.run(tools['chat_attachments'](
        {'question': 'mã là gì', 'attachment_ids': ['a1']}, ctx
    ))
    assert seen == {'owner': 'emp1', 'ids': ['a1']}
    assert 'ZEBRA-9042' in result.text
    assert result.sources[0]['title'] == 'note.txt'
    assert result.sources[0]['type'] == 'attachment'


def test_hr_falls_back_to_department_profile_without_ids_unless_list_requested():
    profile = {
        'department': 'ICT', 'size': 3, 'heads': ['Head A'], 'deputies': [],
        'members': [{'id': 'SECRET1', 'name': 'Member B', 'position': 'Engineer'}],
    }
    directory = NS(
        structured_answer_for_question=Mock(return_value=None),
        department_context_for_question=Mock(return_value=[profile]),
    )
    tools = build_backends(lambda: directory, lambda: None, lambda: None)
    ctx = Context(NS(id='e1', department='ICT'), 'vi')
    count = asyncio.run(tools['hr_directory']({'question': 'Phòng ICT có bao nhiêu người?'}, ctx))
    assert 'Phòng ICT: 3 nhân sự' in count.text and 'Head A' in count.text
    assert 'Member B' not in count.text and 'SECRET1' not in count.text
    listing = asyncio.run(tools['hr_directory']({'question': 'Liệt kê thành viên phòng ICT'}, ctx))
    assert 'Member B (Engineer)' in listing.text and 'SECRET1' not in listing.text
