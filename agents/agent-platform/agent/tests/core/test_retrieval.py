"""Retrieval primitives: frontmatter, BM25 scoring and the in-memory store."""
import pytest

from agent_core.retrieval import BM25Index, Document, DocumentStore, parse, tokenize
from agent_core.retrieval import frontmatter

DOC = ("---\nid: trace-diagram-capability\ntitle: Sơ đồ dẫn chuẩn & Năng lực hiệu chuẩn\n"
       "aliases: [năng lực hiệu chuẩn, calib trace]\nurl:\ntools: []\n---\n## Mục\nNội dung.\n")


def test_frontmatter_parse_keys_lists_and_body():
    meta, body = parse(DOC)
    assert meta == {"id": "trace-diagram-capability", "title": "Sơ đồ dẫn chuẩn & Năng lực hiệu chuẩn",
                    "aliases": ["năng lực hiệu chuẩn", "calib trace"], "url": "", "tools": []}
    assert body == "## Mục\nNội dung.\n"


def test_frontmatter_value_with_colon_kept():
    meta, _ = frontmatter.parse("---\nsources: doc 04 §2.6: dòng 172\n---\n")
    assert meta["sources"] == "doc 04 §2.6: dòng 172"


@pytest.mark.parametrize("text,reason", [
    ("id: x\n---\n", "missing opening fence"),
    ("---\nid: x\n", "missing closing fence"),
    ("---\nno colon here\n---\n", "line without ':'"),
])
def test_frontmatter_rejects_bad_input(text, reason):
    with pytest.raises(ValueError, match=r"^bad frontmatter: "):
        parse(text)


def test_tokenize_drops_short_tokens_and_casefolds():
    assert tokenize("Máy A11 đang chạy") == ["máy", "a11", "đang", "chạy"]


def test_bm25_ranks_matching_document_first():
    index = BM25Index().fit([tokenize("calibration overdue machine"), tokenize("revenue report")])
    hits = index.score(tokenize("calibration overdue"))

    assert hits[0].index == 0
    assert hits[0].matched == 2
    assert hits[0].coverage == 1.0
    assert hits[0].score > 0


def test_bm25_empty_inputs():
    assert BM25Index().fit([]).score(["calibration"]) == []
    index = BM25Index().fit([tokenize("calibration")])
    assert index.score([]) == []
    assert index.score(["unknown"]) == []


def test_document_store_search():
    store = DocumentStore()
    store.extend([Document("m1", "calibration overdue machine"),
                  Document("m2", "revenue report")])

    hits = store.search("calibration", k=1)
    assert len(hits) == 1
    assert hits[0]["id"] == "m1"
    assert hits[0]["matched"] == 1
    assert hits[0]["score"] > 0


def test_document_store_accepts_custom_tokenizer():
    store = DocumentStore(tokenizer=lambda text: text.lower().split())
    store.add(Document("m1", "Hiệu chuẩn quá hạn"))
    assert store.search("hiệu chuẩn")[0]["id"] == "m1"
