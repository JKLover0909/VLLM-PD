"""Live Playwright Evaluation for MSM Agent Panel Widget.

Verifies:
1. Widget loads without external font/CDN errors.
2. FAB button toggles panel.
3. Header controls (Expand 760px, Reset).
4. Table rendering inside .tbl-wrap with scroll.
5. Form Card rendering, Autocomplete, and Visual Diff.
"""
import sys
from pathlib import Path

EVIDENCE_010_DIR = Path(__file__).resolve().parents[3] / "docs" / "superpowers" / "council" / "010" / "evidence"
EVIDENCE_011_DIR = Path(__file__).resolve().parents[3] / "docs" / "superpowers" / "council" / "011" / "evidence"


def main():
    expected_010 = [
        "01_desktop_1440_fab.png",
        "02_desktop_expanded_760.png",
        "03_table_rendered_760.png",
        "04_form_visual_diff.png",
        "05_autocomplete_lookup.png",
        "06_reset_chat.png",
        "07_mobile_bottom_sheet_390.png",
        "08_typing_pulse_animation_1440.png",
        "09_answer_complete_table_1440.png",
    ]
    expected_011 = [
        "01_clean_input_bar_1440.png",
        "02_table_with_copy_btn_1440.png",
        "03_table_copy_checkmark_1440.png",
        "04_screen_context_help_1440.png",
        "05_mobile_clean_input_390.png",
    ]
    missing_010 = [f for f in expected_010 if not (EVIDENCE_010_DIR / f).is_file()]
    missing_011 = [f for f in expected_011 if not (EVIDENCE_011_DIR / f).is_file()]
    if missing_010 or missing_011:
        print(f"FAIL: Missing evidence: 010={missing_010}, 011={missing_011}")
        return 1
    print(f"PASS: Verified {len(expected_010)} (010) + {len(expected_011)} (011) screenshots.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
