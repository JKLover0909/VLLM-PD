"""Đo prompt cache khi đổi người dùng (doc 16 §5.3).

Mỗi lượt dùng một tên người dùng MỚI (chưa từng có trong cache của llama-server) rồi hỏi 1 câu đọc.
In prompt_tokens / cached_tokens của lời gọi LLM ĐẦU TIÊN mỗi lượt — đó là lúc prefix của người mới
gặp KV cache của người trước. Chỉ đọc, không ghi gì vào MSM.

    agent/.venv/bin/python agent/eval/load/cache_check.py [số_lượt=4]
"""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # agent/
from domain.msm import config, llm as llm_mod  # noqa: E402
from domain.msm.agent import Agent  # noqa: E402
from domain.msm.client import MsmClient  # noqa: E402
from domain.msm.kb import KB  # noqa: E402
from domain.msm.tools import Toolbox  # noqa: E402

usages = []
_orig_log = llm_mod.log
llm_mod.log = lambda ev, **kw: (usages.append(kw.get("usage") or {}) if ev == "llm" else None, _orig_log(ev, **kw))[1]

n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
client = MsmClient(config.MSM_USER, config.MSM_PASSWORD)
client.signin()
real, kb = client.username, KB()
print("lượt  user                 prompt  cached  tỉ lệ")
try:
    for i in range(n):
        client.username = f"cachetest_{uuid.uuid4().hex[:6]}"   # tên mới → không thể trúng cache của chính mình
        usages.clear()
        Agent(Toolbox(client, kb)).ask("Tình hình thiết bị đo hôm nay thế nào?")
        u = usages[0]
        p = u.get("prompt_tokens") or 0
        c = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        print(f"{i + 1:>4}  {client.username:<20} {p:>6}  {c:>6}  {c / p:.0%}" if p else f"{i + 1} {u}")
finally:
    client.username = real
