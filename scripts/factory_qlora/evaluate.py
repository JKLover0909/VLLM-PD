"""Shared scoring and the optional, serial Dev LiteLLM baseline (synthetic inputs only)."""
import json
import re
import time
from collections import Counter
from pathlib import Path

from .cases import ACTIONS, BLOCKS, dataset, export, score
from .transfer import exercises


def parse_decision(text):
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict) or set(data) != {"action", "code"}:
        return None
    if data["action"] not in ACTIONS or not isinstance(data["code"], str):
        return None
    return data


def validated_decision(question, answer):
    """Preview a single subject from the question. Never dispatch a predicted tool."""
    data = parse_decision(answer)
    codes = set(re.findall(r"(?<![A-Za-z0-9_-])[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+(?![A-Za-z0-9_-])", question))
    if data is None or codes != {data["code"]}:
        return {"action": "clarify"}
    return data


def prediction(case, answer, model, elapsed, batch_size):
    return dict(model=model, domain=case.domain, lang=case.lang, question=case.question,
                task=case.task, expected=case.answer,
                output=answer, passed=score(case, answer), batch_seconds=round(elapsed, 3),
                batch_size=batch_size)


def summarize(rows):
    counts = Counter()
    passed = Counter()
    errors = Counter()
    for row in rows:
        task = row["task"]
        for group in (task, f"{task}/{row['domain']}", f"{task}/{row['lang']}"):
            counts[group] += 1
            passed[group] += row["passed"]
        if task == "transfer":
            # Keep the original strict score as well. A correct initial choice
            # can still be followed by a wrong explanation.
            choice = re.match(r"^([A-D])(?=$|[.。\s])", row["output"], re.I)
            counts["first_choice"] += 1
            passed["first_choice"] += int(choice is not None and choice[1].upper() == row["expected"])
        if task == "routing":
            actual = parse_decision(row["output"])
            expected = json.loads(row["expected"])
            if actual is None:
                errors["invalid_json_or_schema"] += 1
            else:
                if actual["code"] != expected["code"]:
                    errors["wrong_subject"] += 1
                if expected["action"] in BLOCKS and actual["action"] not in BLOCKS:
                    errors["read_instead_of_block"] += 1
    return {"scores": {key: [passed[key], count] for key, count in sorted(counts.items())},
            "errors": dict(errors)}


def dev_baseline(cases):
    # This entry point runs in the Dev app container, using its existing client settings.
    from openai import OpenAI
    from src.api.config import LITELLM_MASTER_KEY, LITELLM_URL

    client = OpenAI(base_url=LITELLM_URL, api_key=LITELLM_MASTER_KEY, timeout=60, max_retries=1)
    for case in cases:
        start = time.perf_counter()
        reply = client.chat.completions.create(
            model="chat-vtea", messages=case.messages(), temperature=0, stream=False,
            max_tokens=128 if case.required else 48, extra_body={"fallbacks": []},
        )
        if reply.model not in ("vtea-1.2", "chat-vtea", "openai/vtea-1.2"):
            raise ValueError(f"Unexpected baseline model {reply.model}")
        text = reply.choices[0].message.content or ""
        row = prediction(case, text.strip(), reply.model, time.perf_counter() - start, 1)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        time.sleep(0.5)


if __name__ == "__main__":
    import sys
    from dataclasses import asdict

    if sys.argv[1:] == ["--export"]:
        root = Path("eval/results/factory-qlora")
        export(root)
        with (root / "transfer.jsonl").open("w", encoding="utf-8") as stream:
            for case in exercises():
                stream.write(json.dumps(asdict(case), ensure_ascii=False) + "\n")
    elif sys.argv[1:] == ["--dev-baseline"]:
        dev_baseline(dataset(test=True))
    elif sys.argv[1:] == ["--dev-transfer"]:
        dev_baseline(exercises())
    else:
        for name in sys.argv[1:]:
            rows = [json.loads(line) for line in Path(name).read_text().splitlines()]
            print(name, json.dumps(summarize(rows)))
