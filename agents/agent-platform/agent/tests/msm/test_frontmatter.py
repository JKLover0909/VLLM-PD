import pytest

from domain.msm import frontmatter

DOC = ("---\nid: trace-diagram-capability\ntitle: Sơ đồ dẫn chuẩn & Năng lực hiệu chuẩn\n"
       "aliases: [năng lực hiệu chuẩn, calib trace]\nurl:\ntools: []\n---\n## Mục\nNội dung.\n")

def test_parse_keys_lists_and_body():
    meta, body = frontmatter.parse(DOC)
    assert meta == {"id": "trace-diagram-capability", "title": "Sơ đồ dẫn chuẩn & Năng lực hiệu chuẩn",
                    "aliases": ["năng lực hiệu chuẩn", "calib trace"], "url": "", "tools": []}
    assert body == "## Mục\nNội dung.\n"

def test_value_with_colon_kept():
    meta, _ = frontmatter.parse("---\nsources: doc 04 §2.6: dòng 172\n---\n")
    assert meta["sources"] == "doc 04 §2.6: dòng 172"

@pytest.mark.parametrize("text,reason", [
    ("id: x\n---\n", "missing opening fence"),
    ("---\nid: x\n", "missing closing fence"),
    ("---\nno colon here\n---\n", "line without ':'"),
])
def test_bad_frontmatter_raises(text, reason):
    with pytest.raises(ValueError, match=r"^bad frontmatter: "):
        frontmatter.parse(text)
