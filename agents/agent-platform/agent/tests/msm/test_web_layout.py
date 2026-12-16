from pathlib import Path


def test_web_files_live_under_domain_folders():
    web = Path(__file__).resolve().parents[2] / "web"
    assert (web / "msm" / "msm-agent-panel.js").is_file()
    assert (web / "msm" / "demo.html").is_file()
    assert not (web / "msm-agent-panel.js").exists()
