from pathlib import Path

from domain.msm import kb


def _write(root: Path, rel: str, meta: dict, body: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    fm = "\n".join(f"{k}: [{', '.join(v)}]" if isinstance(v, list) else f"{k}: {v}" for k, v in meta.items())
    p.write_text(f"---\n{fm}\n---\n{body}", encoding="utf-8")


def _topic(id_, title, aliases=(), url="/app/x", chat="none", body="## A\n" + "Nội dung mục A. " * 5):
    return f"topics/{id_}.md", {"id": id_, "title": title, "aliases": list(aliases), "url": url, "chat": chat,
                                "tools": [], "sources": ["doc"], "verified_at": "2026-11-05"}, body


def test_kb_dir_points_to_knowledge():
    from domain.msm import config
    assert config.KB_DIR == config.PROJECT / "knowledge" / "msm"


def test_missing_root_gives_empty_kb(tmp_path):
    k = kb.KB(tmp_path / "nope")
    assert k.chunks == [] and k.search("bất kỳ") == []


def test_chunk_schema_and_h2_split(tmp_path):
    body = "Mở đầu chủ đề dài hơn bốn mươi ký tự để giữ lại.\n## Màn hình\n" + "Câu một. " * 10 + "\n## Ngắn\nít"
    _write(tmp_path, *_topic("t1", "Chủ đề", ["bí danh"], body=body))
    k = kb.KB(tmp_path)
    by_sec = {c["section"]: c for c in k.chunks}
    assert set(by_sec) == {"Chủ đề", "Chủ đề > Màn hình"}          # "## Ngắn" < 40 chars dropped
    c = by_sec["Chủ đề > Màn hình"]
    assert {"id", "topic", "source", "section", "text", "chat", "url", "aliases"} <= set(c)
    assert c["id"] == c["topic"] == "t1" and c["source"] == "topics/t1.md"
    assert not c["text"].startswith("##") and c["aliases"] == ["bí danh"] and c["url"] == "/app/x"


def test_long_paragraph_split_at_sentence_end(tmp_path):
    body = "## Dài\n" + "Đây là một câu khá dài để kiểm tra việc cắt. " * 60   # ~2,700 chars, one paragraph
    _write(tmp_path, *_topic("t1", "T", body=body))
    texts = [c["text"] for c in kb.KB(tmp_path).chunks]
    assert len(texts) >= 3 and all(len(t) <= 1200 for t in texts)
    assert all(t.rstrip().endswith(".") for t in texts)


def test_table_not_split_under_2000(tmp_path):
    rows = "\n".join(f"| m{i} | giá trị {i} |" for i in range(70))     # ~1,450 chars
    _write(tmp_path, *_topic("t1", "T", body="## Bảng\n| a | b |\n|---|---|\n" + rows))
    texts = [c["text"] for c in kb.KB(tmp_path).chunks]
    assert len(texts) == 1 and len(texts[0]) > 1200 and "m0" in texts[0] and "m69" in texts[0]


def test_table_over_2000_split_by_rows_with_header(tmp_path):
    rows = "\n".join(f"| m{i} | giá trị khá dài số {i} |" for i in range(120))   # > 2,000 chars
    _write(tmp_path, *_topic("t1", "T", body="## Bảng\n| a | b |\n|---|---|\n" + rows))
    texts = [c["text"] for c in kb.KB(tmp_path).chunks]
    assert len(texts) >= 2 and all(t.startswith("| a | b |\n|---|---|") for t in texts)


def test_faq_is_one_chunk_with_topic_url(tmp_path):
    _write(tmp_path, *_topic("machine-list", "Danh sách", url="/app/msm-machine/msm-machine-list", chat="write"))
    _write(tmp_path, "faq/expiring-soon-rule.md",
           {"id": "expiring-soon-rule", "topic": "machine-list", "title": "Khi nào sắp đến hạn", "aliases": [],
            "url": "", "chat": "none", "tools": [], "sources": ["doc"], "verified_at": "2026-11-05"},
           "Sắp đến hạn khi còn 45 ngày trở xuống. " * 40)               # > 1,200 chars, still one chunk
    faq = [c for c in kb.KB(tmp_path).chunks if c["id"] == "expiring-soon-rule"]
    assert len(faq) == 1
    assert faq[0]["topic"] == "machine-list" and faq[0]["section"] == "Hỏi đáp > Khi nào sắp đến hạn"
    assert faq[0]["chat"] == "none" and faq[0]["url"] == "/app/msm-machine/msm-machine-list"


def test_bad_frontmatter_file_skipped(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(kb, "log", lambda event, **kw: seen.append(event))
    (tmp_path / "topics").mkdir()
    (tmp_path / "topics" / "bad.md").write_text("no fence", encoding="utf-8")
    _write(tmp_path, *_topic("ok", "Tốt"))
    k = kb.KB(tmp_path)
    assert {c["id"] for c in k.chunks} == {"ok"} and "kb.bad_file" in seen


def test_redaction_on_load(tmp_path):
    _write(tmp_path, *_topic("t1", "T", body="## A\nTài khoản thử, mật khẩu: Abc12345xyz dùng cho môi trường test."))
    assert "Abc12345xyz" not in kb.KB(tmp_path).chunks[0]["text"]


def _corpus(tmp_path):
    _write(tmp_path, *_topic("trace", "Sơ đồ dẫn chuẩn", ["năng lực hiệu chuẩn", "calibration capability"],
                             body="## Thêm\nBấm nút Thêm, nhập tên đơn vị hiệu chuẩn và đính kèm chứng chỉ."))
    _write(tmp_path, *_topic("plan", "Kế hoạch hiệu chuẩn", ["lịch hiệu chuẩn"], chat="read",
                             body="## Lịch\nLịch theo tháng, lọc theo năm và bộ phận, xuất Excel."))
    return kb.KB(tmp_path)


def test_unaccented_and_english_queries_hit(tmp_path):
    k = _corpus(tmp_path)
    for q in ("thêm năng lực hiệu chuẩn", "them nang luc hieu chuan", "add calibration capability"):
        hits = k.search(q)
        assert hits[0]["topic"] == "trace", q
        assert {"score", "coverage", "matched"} <= set(hits[0])


def test_coverage_and_matched(tmp_path):
    k = _corpus(tmp_path)
    full = k.search("sơ đồ dẫn chuẩn")[0]
    assert full["coverage"] == 1.0 and full["matched"] == 4
    part = k.search("sơ đồ zzzqqq")[0]                      # unknown token gets the max in-corpus idf
    assert 0.0 < part["coverage"] < 1.0 and part["matched"] == 2


def test_dedup_per_section_then_k(tmp_path):
    body = "## Một\n" + "Hiệu chuẩn. " * 150                # several chunks, same section
    _write(tmp_path, *_topic("t1", "T", body=body))
    hits = kb.KB(tmp_path).search("hiệu chuẩn", k=5)
    assert len({h["section"] for h in hits}) == len(hits)


def test_no_token_query():
    assert kb.confident([]) is False


def test_confident_rule():
    h = {"matched": 2, "coverage": kb.COVERAGE_MIN}
    assert kb.confident([h]) is True
    assert kb.confident([{**h, "matched": 1}]) is False
    assert kb.confident([{**h, "coverage": kb.COVERAGE_MIN - 0.01}]) is False
    assert kb.confident([h], threshold=1.01) is False
    assert kb.confident([{"matched": 3, "coverage": kb.COVERAGE_MIN_MULTI}]) is True
    assert kb.confident([{"matched": 2, "coverage": kb.COVERAGE_MIN_MULTI}]) is False
    assert kb.confident([{"matched": 3, "coverage": kb.COVERAGE_MIN_MULTI - 0.01}]) is False


import json

from domain.msm import config
from domain.msm.tools.read import docs_payload


def _h(i, url="/app/msm-machine/msm-calib-trace-diagram"):
    return {"id": f"t{i}", "topic": f"t{i}", "source": "x", "section": f"S{i}", "text": "x" * 2000, "chat": "none",
            "url": url, "aliases": ["a"], "score": 1.0, "coverage": 1.0, "matched": 3}


def test_docs_payload_shape_and_limits():
    out = docs_payload([_h(i) for i in range(5)])
    assert len(json.dumps(out, ensure_ascii=False)) <= 7000
    first = out["chunks"][0]
    assert set(first) == {"topic", "section", "url", "chat", "text"}
    assert first["url"] == config.WEB_URL + "/app/msm-machine/msm-calib-trace-diagram"
    assert len(first["text"]) == 1200 and [c["topic"] for c in out["chunks"]] == ["t0", "t1", "t2", "t3", "t4"][:len(out["chunks"])]


def test_docs_payload_empty_url_and_no_hits():
    assert docs_payload([_h(0, url="")])["chunks"][0]["url"] == ""
    assert docs_payload([]) == {"chunks": []}


def test_search_docs_tool_uses_payload(tmp_path):
    from fakes import FakeClient
    from domain.msm.tools import Toolbox
    _write(tmp_path, *_topic("trace", "Sơ đồ dẫn chuẩn", ["năng lực hiệu chuẩn"]))
    tb = Toolbox(FakeClient({}), kb=kb.KB(tmp_path))
    out = tb.call("search_docs", {"query": "năng lực hiệu chuẩn"})
    assert out["found"] is True
    assert out["chunks"][0]["topic"] == "trace" and "score" not in out["chunks"][0]

