from pathlib import Path
import pytest

from domain.msm import prompts
from panel_bundle import panel_bundle

RUN_LLM_SH = Path(__file__).resolve().parents[3] / "scripts" / "run_llm.sh"


def test_prefix_stable_prompt():
    """Verify that static rules are at the beginning of SYSTEM and dynamic variables at the end."""
    assert "Bạn là MSM Agent" in prompts.SYSTEM
    assert "Nguyên tắc bắt buộc:" in prompts.SYSTEM
    # Ensure rules are placed BEFORE dynamic context
    rules_idx = prompts.SYSTEM.find("Nguyên tắc bắt buộc:")
    user_idx = prompts.SYSTEM.find("{user}")
    today_idx = prompts.SYSTEM.find("{today}")
    assert rules_idx < user_idx, "Static rules must precede {user} for KV cache prefix stability"
    assert rules_idx < today_idx, "Static rules must precede {today} for KV cache prefix stability"


def test_run_llm_server_flags():
    """run_llm.sh keeps the flags the agents rely on: a fixed context, the chat template and one slot.

    The old --cache-reuse check was dropped on purpose: the Swift 27B runtime runs with one slot,
    --no-context-shift and --cache-ram 0, and prompt caching comes from llama-server's default
    --cache-prompt, so --cache-reuse no longer applies.
    """
    content = RUN_LLM_SH.read_text("utf-8")
    assert "-c 98304" in content
    assert "--parallel 1" in content
    assert "--jinja" in content


def test_panel_stop_button_contract():
    """Verify stop streaming button elements in panel widget."""
    content = panel_bundle()
    assert "ICON_STOP" in content
    assert "abortCtrl" in content
    assert "stopRequested" in content
    assert "Đã dừng phản hồi" in content
    assert "AbortController" in content
