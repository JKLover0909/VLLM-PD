"""SC1: retrieval gates on the real knowledge/ folder (offline)."""
import json
from pathlib import Path

import pytest

from domain.msm import kb

DATA = Path(__file__).resolve().parents[2] / "eval" / "msm" / "retrieval"
K = kb.KB()


def _load(name):
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def _hit(item, hits):
    return any(h["topic"] in item["gold"] or h["id"] in item["gold"] for h in hits)


@pytest.mark.parametrize("name,minimum", [("tune", 30), ("faq", 13), ("locked", 15)])
def test_hit_at_5(name, minimum):
    items = _load(name)
    got = sum(_hit(it, K.search(it["q"], k=5)) for it in items)
    assert got >= minimum, f"{name}: {got}/{len(items)}"


@pytest.mark.parametrize("q", ["thêm năng lực hiệu chuẩn", "thêm năng lực hiệu chỉnh",
                               "them nang luc hieu chuan", "add calibration capability"])
def test_trace_diagram_top1(q):
    assert K.search(q)[0]["topic"] == "trace-diagram-capability"


def test_confident_on_every_labelled_hit():
    bad = [it["q"] for n in ("tune", "faq") for it in _load(n)
           if _hit(it, K.search(it["q"], k=5)) and not kb.confident(K.search(it["q"], k=5))]
    assert bad == []


def test_negatives():
    neg = _load("negatives")
    small = [it["q"] for it in neg if it["kind"] == "smalltalk" and kb.confident(K.search(it["q"]))]
    data = [it["q"] for it in neg if it["kind"] == "data"
            and kb.confident(hits := K.search(it["q"])) and hits[0]["chat"] == "none"]
    assert small == [] and data == []


def test_ood_sets_shape():
    neg, lock, stress = _load("negatives"), _load("ood_locked"), _load("ood_stress")
    tune = [it["q"] for it in neg if it["kind"] == "ood"]
    assert (len(tune), len(lock), len(stress)) == (12, 12, 20)
    assert {it["kind"] for it in lock} == {"ood"} and {it["kind"] for it in stress} == {"stress"}
    allq = tune + [it["q"] for it in lock] + [it["q"] for it in stress]
    pos = {it["q"] for n in ("tune", "faq", "locked") for it in _load(n)}
    other = {it["q"] for it in neg if it["kind"] != "ood"}
    assert len(set(allq)) == 44 and not set(allq) & pos and not set(allq) & other
    assert "kho dầu ở đâu" in tune


def test_kho_dau_rejected_in_bm25_mode():
    q = "kho dầu ở đâu"
    assert not any(kb.relevant(x, q) for x in K.search(q, k=5))

