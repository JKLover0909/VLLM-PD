"""A/B test: Vietnamese vs English system prompt on the old eval (read-only scenarios only).

Only the system prompt changes; nudges, tool descriptions and answers stay Vietnamese.
Write scenarios (W*, M2) are skipped so the test makes no write to DB 96.

    agent/.venv/bin/python agent/eval/prompt_lang/ab_prompt.py vi run1
    agent/.venv/bin/python agent/eval/prompt_lang/ab_prompt.py en run1
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                  # agent/eval/msm
sys.path.insert(0, str(HERE.parent.parent))    # agent/

import run_eval  # noqa: E402
from domain.msm import agent as legacy_agent, prompts  # noqa: E402
from domain.msm.graph import nodes  # noqa: E402
from system_en import SYSTEM_EN  # noqa: E402

lang, tag = sys.argv[1], sys.argv[2]
if lang == "en":
    for mod in (prompts, legacy_agent, nodes):
        mod.SYSTEM = SYSTEM_EN
assert nodes.SYSTEM is (SYSTEM_EN if lang == "en" else prompts.SYSTEM)

ids = {s[0] for s in run_eval.SCENARIOS if not s[0].startswith("W") and s[0] != "M2"}
run_eval.main(ids)
src = run_eval.ROOT / "eval" / "msm" / "results" / "latest.json"
dst = HERE / "results" / f"{lang}_{tag}.json"
dst.parent.mkdir(exist_ok=True)
shutil.copy(src, dst)
d = json.loads(dst.read_text(encoding="utf-8"))
print(f"{lang} {tag}: {d['passed']}/{d['total']} -> {dst}")
