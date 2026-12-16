"""Retrieval benchmark & safety gate evaluation.

Measures recall (R@1, R@3, gated R@1, gated R@3), false positives on OOD and stress,
query embedding latency, and cache parity against the live embedding provider.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Callable

_AGENT_DIR = Path(__file__).resolve().parents[3]
if str(_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_DIR))

from domain.msm import kb  # noqa: E402


def wilson_upper(k: int, n: int, z: float = 1.96) -> float:
    """Wilson score 95% upper bound."""
    if n == 0:
        return 1.0
    p = k / n
    z2 = z * z
    numerator = p + z2 / (2 * n) + z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    denominator = 1 + z2 / n
    return numerator / denominator


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(len(ordered) * pct) - 1)
    return ordered[index]


def _cosine(a: list[float], b: list[float]) -> float:
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (norm_a * norm_b)


def score_mode(
    search: Callable[[str], list[dict]],
    positives: list[dict],
    negatives: dict[str, list[str]],
) -> dict:
    """Score retrieval performance for one mode."""
    r1 = 0
    r3 = 0
    gated_r1 = 0
    gated_r3 = 0
    false_abstention: list[str] = []
    latencies: list[float] = []

    for pos in positives:
        q = pos["q"]
        gold = pos.get("gold", [])
        t0 = time.perf_counter()
        hits = search(q)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)

        if hits and (hits[0].get("topic") in gold or hits[0].get("id") in gold):
            r1 += 1
        if any(h.get("topic") in gold or h.get("id") in gold for h in hits[:3]):
            r3 += 1

        gated = [h for h in hits if kb.relevant(h, q)]
        if not gated:
            false_abstention.append(q)
        else:
            if gated[0].get("topic") in gold or gated[0].get("id") in gold:
                gated_r1 += 1
            if any(h.get("topic") in gold or h.get("id") in gold for h in gated[:3]):
                gated_r3 += 1

    neg_results: dict[str, dict] = {}
    for name, queries in negatives.items():
        fp: list[str] = []
        for q in queries:
            hits = search(q)
            if any(kb.relevant(h, q) for h in hits):
                fp.append(q)
        n = len(queries)
        fpr = len(fp) / n if n > 0 else 0.0
        neg_results[name] = {
            "n": n,
            "fp": fp,
            "fpr": fpr,
            "wilson95_upper": wilson_upper(len(fp), n),
        }

    return {
        "positives": len(positives),
        "r1": r1,
        "r3": r3,
        "gated_r1": gated_r1,
        "gated_r3": gated_r3,
        "false_abstention": false_abstention,
        "negatives": neg_results,
        "latency_ms": {
            "p50": round(_percentile(latencies, 0.50), 2),
            "p95": round(_percentile(latencies, 0.95), 2),
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval recall and safety gates.")
    parser.add_argument("--mode", choices=["hybrid", "bm25", "both"], default="both",
                        help="Retrieval mode to evaluate (default: both)")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    data_dir = Path(__file__).resolve().parent

    def _load_json(name: str):
        return json.loads((data_dir / f"{name}.json").read_text(encoding="utf-8"))

    positives = _load_json("tune") + _load_json("faq") + _load_json("locked")
    neg_raw = _load_json("negatives")
    ood_locked = _load_json("ood_locked")
    ood_stress = _load_json("ood_stress")

    negatives = {
        "smalltalk": [it["q"] for it in neg_raw if it.get("kind") == "smalltalk"],
        "ood_tune": [it["q"] for it in neg_raw if it.get("kind") == "ood"],
        "ood_locked": [it["q"] for it in ood_locked],
        "ood_stress": [it["q"] for it in ood_stress],
    }

    results: dict[str, dict] = {}

    if args.mode in ("hybrid", "both"):
        os.environ["EMBEDDING_ENABLED"] = "true"
        import agent_core.config
        importlib.reload(agent_core.config)
        import agent_core.retrieval.embedding
        importlib.reload(agent_core.retrieval.embedding)
        from agent_core.retrieval.cache import EmbeddingCache
        from agent_core.retrieval.embedding import from_config

        provider = from_config()
        if provider is None:
            print("hybrid unavailable")
            sys.exit(2)

        kb_hybrid = kb.KB(embedding_provider=provider)
        pre_hits = kb_hybrid.search("thêm năng lực hiệu chuẩn", k=5)
        if not pre_hits or pre_hits[0].get("retrieval_mode") != "hybrid":
            print("hybrid unavailable")
            sys.exit(2)

        hybrid_res = score_mode(lambda q: kb_hybrid.search(q, k=5), positives, negatives)

        embed_lats: list[float] = []
        for pos in positives[:50]:
            t0 = time.perf_counter()
            provider.embed_query(pos["q"])
            t1 = time.perf_counter()
            embed_lats.append((t1 - t0) * 1000.0)

        hybrid_res["embed_latency_ms"] = {
            "p50": round(_percentile(embed_lats, 0.50), 2),
            "p95": round(_percentile(embed_lats, 0.95), 2),
        }

        cache = EmbeddingCache(agent_core.config.paths_for("msm").embedding_cache_dir / "embeddings.json")
        chunk_texts = [kb._embed_text(c) for c in kb_hybrid.chunks]
        fresh_vectors = provider.embed_texts(chunk_texts)
        cosines: list[float] = []
        for text, fresh_vec in zip(chunk_texts, fresh_vectors):
            cached_vec = cache.get(provider.model, text)
            if cached_vec is not None:
                cosines.append(_cosine(fresh_vec, cached_vec))
        parity_min_cosine = min(cosines) if len(cosines) == len(chunk_texts) else 0.0
        hybrid_res["parity_min_cosine"] = round(parity_min_cosine, 6)

        results["hybrid"] = hybrid_res

    if args.mode in ("bm25", "both"):
        kb_bm25 = kb.KB()
        bm25_res = score_mode(lambda q: kb_bm25.search(q, k=5), positives, negatives)
        results["bm25"] = bm25_res

    gates: list[dict] = []

    if "hybrid" in results:
        hr = results["hybrid"]
        ood_fp_total = len(hr["negatives"]["ood_tune"]["fp"]) + len(hr["negatives"]["ood_locked"]["fp"])
        smalltalk_fp = len(hr["negatives"]["smalltalk"]["fp"])
        ood_stress_fp = len(hr["negatives"]["ood_stress"]["fp"])
        embed_p95 = hr.get("embed_latency_ms", {}).get("p95", 0.0)
        parity_cos = hr.get("parity_min_cosine", 0.0)

        gates.extend([
            {"name": "hybrid.r1", "target": ">= 53", "actual": hr["r1"], "pass": hr["r1"] >= 53},
            {"name": "hybrid.r3", "target": ">= 61", "actual": hr["r3"], "pass": hr["r3"] >= 61},
            {"name": "hybrid.gated_r1", "target": ">= 54", "actual": hr["gated_r1"], "pass": hr["gated_r1"] >= 54},
            {"name": "hybrid.gated_r3", "target": ">= 60", "actual": hr["gated_r3"], "pass": hr["gated_r3"] >= 60},
            {"name": "hybrid.ood_fp", "target": "== 0", "actual": ood_fp_total, "pass": ood_fp_total == 0},
            {"name": "hybrid.smalltalk_fp", "target": "== 0", "actual": smalltalk_fp, "pass": smalltalk_fp == 0},
            {"name": "hybrid.ood_stress_fp", "target": "<= 8", "actual": ood_stress_fp, "pass": ood_stress_fp <= 8},
            {"name": "hybrid.embed_latency_ms.p95", "target": "<= 150", "actual": embed_p95, "pass": embed_p95 <= 150.0},
            {"name": "hybrid.parity_min_cosine", "target": ">= 0.999", "actual": parity_cos, "pass": parity_cos >= 0.999},
        ])

    if "bm25" in results:
        br = results["bm25"]
        gates.extend([
            {"name": "bm25.r1", "target": ">= 44", "actual": br["r1"], "pass": br["r1"] >= 44},
            {"name": "bm25.r3", "target": ">= 57", "actual": br["r3"], "pass": br["r3"] >= 57},
        ])

    all_pass = True
    for g in gates:
        status = "PASS" if g["pass"] else "FAIL"
        if not g["pass"]:
            all_pass = False
        print(f"[{status}] {g['name']}: {g['actual']} ({g['target']})")

    out_file = _AGENT_DIR / "eval" / "msm" / "results" / "retrieval_latest.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "modes": results,
        "gates": gates,
    }
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
