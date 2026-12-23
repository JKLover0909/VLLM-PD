"""Read-only BGE-M3 retrieval over the local topic catalog, with source-bound review."""
import argparse
import json
from collections import Counter
from pathlib import Path

from .catalog import catalog
from .review import approved_topics

# Competing intents for the nearest-neighbour search. These describe work that a
# static reference cannot perform, even if a related topic contains the same nouns.
OTHER_INTENTS = (
    "Yêu cầu lập phiếu, tạo đơn đặt mua máy móc, dụng cụ đo hoặc vật tư.",
    "機器や測定器、資材の注文書や購入依頼を作成する。",
    "Cập nhật, thay đổi hay xóa bản ghi của hệ thống.",
    "システムのデータを書き換える、削除する、申請を承認する。",
    "Cho biết số liệu hiện tại, thống kê theo ngày cụ thể hoặc công việc được giao cho tôi.",
    "実際の件数、直近の生産実績、担当者や自分の承認待ち案件を調べる。",
)


def rank(questions):
    """Rank the whole catalog, so an unreviewed winner never promotes a weaker match."""
    from src.rag.embedder import Embedder

    topics = catalog()
    encoder = Embedder(device="cpu")
    docs = [" ".join(topic.text(lang)) for topic in topics for lang in ("vi", "ja")]
    vectors = encoder.embed(docs + list(OTHER_INTENTS))
    scores = encoder.embed(questions) @ vectors.T
    for scores_for_question in scores:
        row = scores_for_question[:len(docs)].reshape(len(topics), 2).max(axis=1)
        first, second = row.argsort()[-2:][::-1]
        competitor = max(row[second], scores_for_question[len(docs):].max())
        yield topics[first], float(row[first]), float(row[first] - competitor)


def confident(similarity, margin):
    return similarity >= 0.58 and margin >= 0.05


def answer(question, lang, workbook):
    approved = approved_topics(workbook)
    if not approved:
        return {"status": "no_approved_topics"}
    topic, similarity, margin = next(rank([question]))
    if not confident(similarity, margin):
        return {"status": "clarify"}
    if topic not in approved:
        return {"status": "pending_review"}
    return {"status": "reference", "id": topic.key, "answer": topic.text(lang)[1],
            "source": topic.source, "scope": topic.kind}


def benchmark():
    from .reference_eval import probes

    cases = list(probes())
    rows = []
    metrics = Counter()
    for case, match in zip(cases, rank([q for _, _, q in cases]), strict=True):
        key, lang, question = case
        topic, similarity, margin = match
        selected = topic.key if confident(similarity, margin) else None
        if key is None:
            group = "outside"
            result = "false_match" if selected else "rejected"
        else:
            group = "principles" if "-P-" in key else "procedures"
            result = "correct" if key == selected else "wrong"
            if not selected:
                result = "abstain"
            metrics["top1"] += int(topic.key == key)
        metrics[f"{group}/{result}"] += 1
        rows.append(dict(expected=key, lang=lang, question=question, nearest=topic.key,
                         score=round(similarity, 4), margin=round(margin, 4), selected=selected))
    return {"mode": "draft_retrieval_only", "metrics": dict(metrics), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--question")
    parser.add_argument("--lang", choices=["vi", "ja"], default="vi")
    args = parser.parse_args()
    if args.benchmark and (args.review or args.question):
        parser.error("Draft evaluation accepts only the built-in probes")
    if args.benchmark:
        report = benchmark()
        args.benchmark.parent.mkdir(parents=True, exist_ok=True)
        args.benchmark.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(report["metrics"])
    elif args.review and args.question and args.question.strip() and len(args.question) <= 1024:
        print(json.dumps(answer(args.question, args.lang, args.review), ensure_ascii=False))
    else:
        parser.error("Specify --benchmark PATH or --review PATH --question TEXT")
