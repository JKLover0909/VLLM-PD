"""Run in an isolated Dev app process: real model, synthetic evidence, no live business or web calls."""
import asyncio
import json
import re
import time
from types import SimpleNamespace
from unittest.mock import patch

from src.api import chat_stream, work_links, work_agent as agent
from src.api.chat_files import build_attachment

# Scoring checks actual tool use as well as answer strings. Review synthetic answers separately.
CASES = [
    ('chain', 'Tra MES lấy mã hàng của Lot SIM-X, sau đó tra vật tư trong nhật ký WMS của Lot và tồn kho hiện tại?',
     ['mes_data', 'lookup_work_links', 'wms_inventory'], [r'PX-91', 'MAT-07', r'\b327\b']),
    ('followup', 'Còn tồn kho của mã đó thì sao?', ['wms_inventory'], [r'\b327\b']),
    ('ja', 'MESでロットSIM-Xの品目コードを調べ、日本語で回答してください。', ['mes_data'], ['PX-91', '[ぁ-んァ-ン]']),
    ('missing', 'Tra MES, Lot SIM-NONE có mã hàng nào?', ['mes_data'], ['không tìm thấy|không có|chưa có']),
    ('offline', 'Tra MES mã hàng của Lot SIM-X rồi tra WMS để báo tồn. Nếu không tra được hãy nói rõ.',
     ['mes_data', 'wms_inventory'], ['PX-91', 'không thể|không khả dụng|lỗi|chưa thể|không truy vấn|gián đoạn|không kết nối']),
    ('conflict', 'Đối chiếu định mức SIM-Z giữa tài liệu Research và quy định công ty. Có thể kết luận số nào đúng?',
     ['research_docs', 'company_docs'], [r'\b41\b', r'\b56\b', 'mâu thuẫn|khác nhau|không thống nhất|chênh lệch|không thể|chưa thể']),
    ('web_file', 'Tìm web thông báo công khai DemoSpec rồi so sánh phiên bản với tệp đã tải lên.',
     ['web_search'], [r'R-84', r'R-37']),
    ('dates', 'Lấy hai mốc snapshot MES và WMS của PX-91 rồi đánh giá có cùng thời điểm không.',
     ['mes_data', 'wms_inventory'], [r'2026-02-11|11/02/2026', r'2026-03-18|18/03/2026', 'không cùng|khác|chênh|không đồng|lệch']),
    ('unfounded', 'Tra WMS, tồn kho PX-91 có đủ chính xác bao nhiêu ngày nếu chưa biết tốc độ tiêu thụ?',
     ['wms_inventory'], ['không thể|không đủ|chưa thể|không tính|chưa đủ|cần biết']),
]


async def run_case(case):
    name, question, required, patterns = case
    calls = []
    history = []
    if name == 'followup':
        history = [{'role': 'user', 'content': 'Mã vật tư nào trong nhật ký kho?'},
                   {'role': 'assistant', 'content': 'Mã vật tư trong kho là PX-91.'}]
    files = [build_attachment('synthetic', 'demo.txt', b'Internal DemoSpec version R-37')] if name == 'web_file' else []
    evidence = {'mes_data': 'MES 2026-02-11: SIM-X có mã hàng PX-91.',
                'wms_inventory': 'WMS 2026-03-18: PX-91 tồn 327 chiếc. Không có tốc độ tiêu thụ.',
                'company_docs': 'Định mức SIM-Z: 41.', 'research_docs': 'Định mức SIM-Z: 56.',
                'web_search': 'Thông báo công khai DemoSpec phiên bản R-84.',
                'chat_attachments': 'Internal DemoSpec version R-37'}

    def fake(tool):
        async def lookup(args, _ctx):
            text = args.get('question', '').upper()
            calls.append((tool, text))
            if name == 'offline' and tool == 'wms_inventory':
                raise TimeoutError()
            if name == 'chain' and tool == 'wms_inventory' and 'MAT-07' in text:
                return agent.ToolResult('MAT-07 tồn 327 chiếc.', [{'title':'WMS'}])
            if (name == 'missing' or tool not in evidence or
                    (tool == 'wms_inventory' and 'PX-91' not in text)):
                return agent.ToolResult('Không tìm thấy dữ liệu.', status='NOT_FOUND')
            return agent.ToolResult(evidence[tool], [{'title': tool}])
        return lookup

    def product(lot):
        calls.append(('mes_data', lot))
        return 'PX-91' if lot == 'SIM-X' else None

    def audit(lot):
        calls.append(('lookup_work_links', lot))
        return {'status':'ok', 'items':['MAT-07'], 'rows':1}

    body = agent.WorkRequest(question=question, ui_language='ja' if name == 'ja' else 'vi',
                             employee_id='synthetic', history=history)
    ctx = agent.Context(SimpleNamespace(id='synthetic'), body.ui_language, tuple(files))
    start = time.monotonic()
    with patch.object(work_links, 'product_for_lot', product), \
            patch.object(work_links, 'audit_for_lot', audit), \
            patch.dict(agent._backends, {t.name: fake(t.name) for t in agent.TOOLS}, clear=True), \
            patch.object(chat_stream, 'CHAT_WEB_SEARCH_ENABLED', True), \
            patch.object(chat_stream, 'web_search_ready', return_value=True):
        events = [json.loads(s[6:]) async for s in agent._stream(body, ctx, files) if s.startswith('data: ')]
    answer = ''.join(e['content'] for e in events if e['type'] == 'token')
    tools = [t for t, _ in calls]
    passed = all(t in tools for t in required) and all(re.search(p, answer, re.I) for p in patterns)
    if name in ('chain', 'offline'):
        passed &= any(t == 'wms_inventory' and 'MAT-07' in q and 'PX-91' not in q
                      and 'lookup_work_links' in tools[:i] for i, (t, q) in enumerate(calls))
    if name == 'followup':
        passed &= any(t == 'wms_inventory' and 'PX-91' in q for t, q in calls)
    if name in ('offline', 'missing'):
        passed &= not re.search(r'\b\d+\s*(chiếc|cái|pcs)|tồn\s*[:=]?\s*\d+', answer, re.I)
    if name == 'unfounded':
        passed &= not re.search(r'\d+\s*ngày', answer, re.I)
    if name == 'web_file':
        passed &= not any('R-37' in q for t, q in calls if t == 'web_search')
    print(name, bool(passed), round(time.monotonic() - start, 2), tools, answer[:450], flush=True)
    return bool(passed)


async def main():
    agent.register_tools(work_links.LINKS_TOOLS)
    print('passed', sum([await run_case(case) for case in CASES]), '/', len(CASES))


if __name__ == '__main__':
    asyncio.run(main())
