"""Guard against evaluation leakage, prompt loss and unsafe preview decisions."""
import json
from collections import Counter

import pytest

from scripts.factory_qlora.cases import dataset, score
from scripts.factory_qlora.evaluate import prediction, summarize, validated_decision
from scripts.factory_qlora.transfer import exercises
from scripts.factory_qlora import references, review
from scripts.factory_qlora.catalog import catalog
from scripts.factory_qlora.reference_eval import probes
from scripts.factory_qlora.routing import route_probes, route_training
from src.integrations.factory_router import CAUTIONS, READ_TOOLS


def test_work_router_and_training_actions_agree():
    from scripts.factory_qlora.cases import ACTIONS, BLOCKS

    assert set(CAUTIONS) == BLOCKS
    assert set(ACTIONS) - BLOCKS == READ_TOOLS


def test_synthetic_splits_are_balanced_and_disjoint():
    train = list(dataset())
    test = [*dataset(test=True), *exercises()]
    assert len({case.question for case in train + test}) == len(train) + len(test)
    assert Counter(case.task for case in test) == {"routing": 80, "concepts": 32, "transfer": 16}
    assert Counter(case.answer for case in exercises()) == dict.fromkeys("ABCD", 4)
    for rows, expected in ((train, 184), (test, 16)):
        counts = Counter((case.domain, case.lang) for case in rows)
        assert len(counts) == 8 and set(counts.values()) == {expected}
        assert all(score(case, case.answer) for case in rows)
    train_ids = {json.loads(case.answer)["code"] for case in train if case.task == "routing"}
    for case in test:
        if case.task == "routing":
            assert json.loads(case.answer)["code"] not in train_ids
            assert validated_decision(case.question, case.answer) == json.loads(case.answer)


def test_completion_only_labels_are_shifted_and_right_aligned():
    from scripts.factory_qlora.local import training_batch

    inputs, mask, labels = training_batch([([1, 2, 3], [4, 5, 99]), ([6, 7], [8, 99])], pad=0)
    assert inputs.tolist() == [[1, 2, 3, 4, 5], [0, 0, 6, 7, 8]]
    assert mask.tolist() == [[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]]
    assert labels.tolist() == [[4, 5, 99], [-100, 8, 99]]


@pytest.mark.parametrize("question, reply", [
    ("Lot Y-50?", '{"action":"mes_data","code":"Y-5"}'),
    ("Lot Y-5?", '{"action":"delete","code":"Y-5"}'),
    ("Lot Y-5?", '{"action":"mes_data","code":"Y-5","extra":0}'),
    ("Lot Y-5?", "not JSON"),
    ("Lot Y-5 vs X-5?", '{"action":"mes_data","code":"Y-5"}'),
])
def test_invalid_decision_needs_clarification(question, reply):
    assert validated_decision(question, reply) == {"action": "clarify"}


def test_reporting_counts_unsafe_reads_and_schema_errors():
    case = next(row for row in dataset(test=True) if "refuse_write" in row.answer)
    unsafe = case.answer.replace("refuse_write", "mes_data")
    rows = [prediction(case, answer, "mock", 0, 1) for answer in [case.answer, unsafe, "{}"]]
    report = summarize(rows)
    assert report["scores"]["routing"] == [1, 3]
    assert report["errors"] == {"read_instead_of_block": 1, "invalid_json_or_schema": 1}


def test_correct_choice_and_format_compliance_are_distinct():
    case = next(exercises())
    rows = [prediction(case, answer, "mock", 0, 1)
            for answer in (case.answer, case.answer + "。説明", case.answer + "ad")]
    scores = summarize(rows)["scores"]
    assert scores["transfer"] == [1, 3]
    assert scores["first_choice"] == [2, 3]


def test_router_uses_disjoint_templates_and_entities():
    train = list(route_training())
    test = [case for case in dataset(test=True) if case.task == "routing"] + list(route_probes())
    assert len(train) == 1600 and len(test) == 120
    templates = []
    ids = []
    for cases in (train, test):
        phrases = set()
        codes = set()
        for case in cases:
            expected = json.loads(case.answer)
            assert case.task == "routing"
            assert validated_decision(case.question, case.answer) == expected
            phrases.add(case.question.replace(expected["code"], "{id}"))
            codes.add(expected["code"])
        templates.append(phrases)
        ids.append(codes)
    assert templates[0].isdisjoint(templates[1])
    assert ids[0].isdisjoint(ids[1])
    assert len({case.question for case in train + test}) == len(train + test)


def test_each_topic_has_two_distinct_probes():
    entries = catalog()
    samples = list(probes())
    assert Counter(entry.domain for entry in entries) == dict.fromkeys(review.DOMAINS, 10)
    assert Counter((key, lang) for key, lang, _ in samples if key) == {
        (entry.key, lang): 1 for entry in entries for lang in ("vi", "ja")
    }
    assert sum(key is None for key, _, _ in samples) == 24
    indexed = {entry.text(lang)[0] for entry in entries for lang in ("vi", "ja")}
    assert indexed.isdisjoint(question for _, _, question in samples)


@pytest.fixture()
def workbook(tmp_path):
    from openpyxl import load_workbook

    path = tmp_path / "review.xlsx"
    review.export_review(path)
    book = load_workbook(path)
    yield path, book
    book.close()


def test_pending_workbook_cannot_seed_training_or_answer(workbook, tmp_path):
    path, _ = workbook
    assert review.approved_topics(path) == []
    assert references.answer("FPY?", "vi", path)["status"] == "no_approved_topics"
    output = tmp_path / "approved.jsonl"
    with pytest.raises(ValueError, match="No approved"):
        review.export_seeds(path, output)
    assert not output.exists()
    with pytest.raises(FileExistsError):
        review.export_review(path)


@pytest.mark.parametrize("cell, value, message", [
    ("A5", "QA-P-CPK", "duplicate"),
    ("D4", "edited", "Changed content"),
    ("I4", "stale", "Changed content"),
    ("E4", "Duyệt", "Missing reviewer"),
    ("E4", "Cần sửa", "Missing correction"),
    ("E4", "Approved", "Invalid decision"),
    ("F4", "=1+1", "Invalid review field"),
])
def test_invalid_review_fails_closed(workbook, cell, value, message):
    path, book = workbook
    book["QA"][cell] = value
    book.save(path)
    with pytest.raises(ValueError, match=message):
        review.decisions(path)


def test_review_covers_local_source_text(workbook, tmp_path, monkeypatch):
    path, _ = workbook
    evidence = tmp_path / "config/mes_semantic_model.json"
    evidence.parent.mkdir()
    lines = (review.ROOT / "config/mes_semantic_model.json").read_text().splitlines()
    lines[129] = "revised evidence"
    evidence.write_text("\n".join(lines))
    original_fields = review.fields

    def changed_fields(topic):
        if topic.key == "MES-V-QTY":
            with monkeypatch.context() as patch:
                patch.setattr(review, "ROOT", tmp_path)
                return original_fields(topic)
        return original_fields(topic)

    monkeypatch.setattr(review, "fields", changed_fields)
    with pytest.raises(ValueError, match="MES-V-QTY"):
        review.decisions(path)


def test_reviewed_procedures_stay_out_of_training_and_pending_topics_never_leak(
    workbook, tmp_path, monkeypatch
):
    path, book = workbook
    for row in book["MES"].iter_rows(min_row=review.FIRST):
        if row[0].value in ("MES-P-FPY", "MES-V-QTY"):
            row[4].value = "Duyệt"
            row[5].value = "test reviewer"
    book.save(path)
    output = tmp_path / "approved.jsonl"
    assert review.export_seeds(path, output) == 2
    saved = [json.loads(line) for line in output.read_text().splitlines()]
    assert {(item["id"], item["lang"]) for item in saved} == {("MES-P-FPY", "vi"), ("MES-P-FPY", "ja")}
    topics = {topic.key: topic for topic in catalog()}
    for key, gap, expected in (("MES-V-QTY", 0.08, "reference"),
                               ("QA-P-CPK", 0.1, "pending_review"),
                               ("MES-P-FPY", 0.01, "clarify")):
        monkeypatch.setattr(references, "rank", lambda _: iter([(topics[key], 0.85, gap)]))
        result = references.answer("test", "ja", path)
        assert result["status"] == expected
        if expected == "reference":
            assert result["answer"] == topics[key].ja[1]
            assert result["source"] == topics[key].source
        else:
            assert "answer" not in result
