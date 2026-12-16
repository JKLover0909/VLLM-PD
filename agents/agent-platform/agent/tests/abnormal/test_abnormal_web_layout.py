from pathlib import Path


def test_web_files_live_under_domain_folders():
    web = Path(__file__).resolve().parents[2] / "web"
    assert (web / "abnormal" / "abnormal-agent-panel.js").is_file()
    assert (web / "abnormal" / "abnormal-demo.html").is_file()
    assert not (web / "abnormal-agent-panel.js").exists()
