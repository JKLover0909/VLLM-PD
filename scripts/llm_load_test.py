#!/usr/bin/env python3
"""Staged load test for an OpenAI-compatible chat endpoint with server-side sampling.

Closed-loop workers (each sends the next request when the previous one ends) are
increased stage by stage. A sampler on the model host records VRAM, GPU
utilisation, power, temperature, RAM and vLLM queue/KV-cache gauges once a second.
The run aborts on safety limits so a shared production model is not overloaded.

Only synthetic prompts are sent. The API key is read from the environment.

  LOAD_BASE_URL=http://127.0.0.1:20128/v1 LOAD_API_KEY=... \
  scripts/meibook-python scripts/llm_load_test.py --model vtea/vtea-1.2 \
      --ssh mkacai-prod --stages 1,2,4,8,16 --stage-seconds 60
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import uuid

import httpx

SAMPLER = r"""
while true; do
  gpu=$(nvidia-smi --query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu,clocks.sm --format=csv,noheader,nounits | tr -d ' ')
  mem=$(free -m | awk '/^Mem:/{print $3","$7}')
  m=$(curl -s --max-time 2 localhost:8000/metrics)
  run=$(echo "$m" | awk '/^vllm:num_requests_running/{print $2; exit}')
  wait=$(echo "$m" | awk '/^vllm:num_requests_waiting\{/{print $2; exit}')
  kv=$(echo "$m" | awk '/^vllm:kv_cache_usage_perc/{print $2; exit}')
  gen=$(echo "$m" | awk '/^vllm:generation_tokens_total/{print $2; exit}')
  pr=$(echo "$m" | awk '/^vllm:prompt_tokens_total/{print $2; exit}')
  echo "$(date +%s),$gpu,$mem,${run:-0},${wait:-0},${kv:-0},${gen:-0},${pr:-0}"
  sleep 1
done
"""
COLUMNS = ["ts", "vram_mib", "gpu_util", "power_w", "temp_c", "sm_mhz", "ram_used_mib",
           "ram_avail_mib", "running", "waiting", "kv_cache", "gen_tokens", "prompt_tokens"]

PARAGRAPH = (
    "Báo cáo vận hành tuần này ghi nhận sản lượng ổn định ở các chuyền đóng gói, thời gian dừng máy "
    "tập trung vào ca đêm, và kế hoạch bảo trì định kỳ được hoàn thành đúng hạn ở phần lớn thiết bị. "
    "Nhóm kho vật tư đề nghị rà soát lại mức tồn tối thiểu, trong khi bộ phận chất lượng theo dõi tỷ lệ lỗi "
    "theo từng công đoạn và so sánh với tuần trước. "
)


def make_prompt(approx_chars: int) -> str:
    nonce = uuid.uuid4().hex  # defeats prefix-cache hits so every request does real prefill
    body = (PARAGRAPH * (approx_chars // len(PARAGRAPH) + 1))[:approx_chars]
    return f"[{nonce}] {body}\n\nTóm tắt đoạn trên trong khoảng 150 từ, gạch đầu dòng."


class Sampler:
    def __init__(self, ssh_host: str, path: str):
        self.path, self.proc = path, None
        self.cmd = ["ssh", "-o", "BatchMode=yes", ssh_host, "bash -s"]
        self.rows: list[list[float]] = []
        self.latest: list[float] | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True)
        self.proc.stdin.write(SAMPLER)
        self.proc.stdin.close()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            try:
                row = [float(x) for x in line.strip().split(",")]
            except ValueError:
                continue
            if len(row) == len(COLUMNS):
                self.rows.append(row)
                self.latest = row
            if self._stop.is_set():
                break

    def stop(self) -> None:
        self._stop.set()
        if self.proc:
            self.proc.terminate()
        with open(self.path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(COLUMNS)
            writer.writerows(self.rows)


async def one_request(client, url, headers, model, prompt, max_tokens, stats):
    start = time.monotonic()
    first = None
    completion = 0
    body = {"model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0.7,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": prompt}]}
    try:
        async with client.stream("POST", url, headers=headers, json=body) as response:
            if response.status_code != 200:
                stats["errors"].append(f"http_{response.status_code}")
                await response.aread()
                return
            async for line in response.aiter_lines():
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                try:
                    event = json.loads(line[5:])
                except ValueError:
                    continue
                if event.get("usage"):
                    completion = event["usage"].get("completion_tokens", completion)
                delta = (event.get("choices") or [{}])[0].get("delta", {})
                if first is None and (delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")):
                    first = time.monotonic()
    except Exception as exc:  # network, timeout
        stats["errors"].append(type(exc).__name__)
        return
    end = time.monotonic()
    if first is None:
        stats["errors"].append("no_tokens")
        return
    stats["ttft"].append(first - start)
    stats["latency"].append(end - start)
    stats["tokens"] += completion
    if completion > 1 and end - first > 0.25:  # a buffered reply has no meaningful decode rate
        stats["tps"].append((completion - 1) / (end - first))
    stats["ok"] += 1


async def run_stage(workers, seconds, args, sampler, headers):
    stats = {"ok": 0, "errors": [], "ttft": [], "latency": [], "tps": [], "tokens": 0}
    url = args.base_url.rstrip("/") + "/chat/completions"
    deadline = time.monotonic() + seconds
    abort_reason = {"v": ""}

    async def worker():
        async with httpx.AsyncClient(timeout=httpx.Timeout(args.request_timeout)) as client:
            while time.monotonic() < deadline and not abort_reason["v"]:
                before = len(stats["errors"])
                await one_request(client, url, headers, args.model, make_prompt(args.prompt_chars),
                                  args.max_tokens, stats)
                if len(stats["errors"]) > before:
                    await asyncio.sleep(2)  # back off instead of hammering a failing endpoint

    async def guard():
        while time.monotonic() < deadline and not abort_reason["v"]:
            await asyncio.sleep(2)
            row = sampler.latest
            total = stats["ok"] + len(stats["errors"])
            if row:
                temp, waiting, kv = row[4], row[9], row[10]
                if kv > args.max_kv:
                    abort_reason["v"] = f"kv_cache {kv:.2f} > {args.max_kv}"
                elif waiting > args.max_waiting:
                    abort_reason["v"] = f"queue {waiting:.0f} > {args.max_waiting}"
                elif temp > args.max_temp:
                    abort_reason["v"] = f"gpu temp {temp:.0f}C > {args.max_temp}"
            if total >= 10 and len(stats["errors"]) / total > args.max_error_rate:
                abort_reason["v"] = f"error rate {len(stats['errors'])}/{total}"

    started = time.monotonic()
    await asyncio.gather(guard(), *[worker() for _ in range(workers)])
    stats["elapsed"] = time.monotonic() - started
    stats["abort"] = abort_reason["v"]
    return stats


def pct(values, q):
    if not values:
        return float("nan")
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def window(rows, t0, t1):
    return [r for r in rows if t0 <= r[0] <= t1]


def summarise(stage, stats, rows, t0, t1):
    w = window(rows, t0, t1)
    col = lambda i: [r[i] for r in w] or [float("nan")]
    gen = col(11)
    return {
        "concurrency": stage, "seconds": round(stats["elapsed"], 1), "ok": stats["ok"],
        "errors": len(stats["errors"]), "error_kinds": sorted(set(stats["errors"])),
        "ttft_p50": pct(stats["ttft"], .5), "ttft_p95": pct(stats["ttft"], .95),
        "lat_p50": pct(stats["latency"], .5), "lat_p95": pct(stats["latency"], .95),
        "tps_per_req_p50": pct(stats["tps"], .5),
        "client_tok_s": stats["tokens"] / stats["elapsed"] if stats["elapsed"] else 0,
        "server_gen_tok_s": (gen[-1] - gen[0]) / max(1, w[-1][0] - w[0][0]) if len(w) > 1 else float("nan"),
        "vram_min": min(col(1)), "vram_max": max(col(1)),
        "gpu_util_avg": statistics.fmean(col(2)), "power_max": max(col(3)), "temp_max": max(col(4)),
        "ram_used_min": min(col(6)), "ram_used_max": max(col(6)), "ram_avail_min": min(col(7)),
        "running_max": max(col(8)), "waiting_max": max(col(9)), "kv_max": max(col(10)),
        "abort": stats["abort"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=os.environ.get("LOAD_BASE_URL", ""))
    parser.add_argument("--model", required=True)
    parser.add_argument("--ssh", required=True, help="ssh alias of the model host")
    parser.add_argument("--stages", default="1,2,4,8,16")
    parser.add_argument("--stage-seconds", type=int, default=60)
    parser.add_argument("--cooldown", type=int, default=20)
    parser.add_argument("--baseline-seconds", type=int, default=15)
    parser.add_argument("--prompt-chars", type=int, default=5000)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--request-timeout", type=float, default=180)
    parser.add_argument("--max-kv", type=float, default=0.90)
    parser.add_argument("--max-waiting", type=float, default=8)
    parser.add_argument("--max-temp", type=float, default=90)
    parser.add_argument("--max-error-rate", type=float, default=0.05)
    parser.add_argument("--out", default="/tmp/llm_load")
    args = parser.parse_args()
    key = os.environ.get("LOAD_API_KEY", "")
    if not args.base_url or not key:
        print("Set LOAD_BASE_URL and LOAD_API_KEY.", file=sys.stderr)
        return 2
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    stages = [int(x) for x in args.stages.split(",") if x.strip()]
    if max(stages) > 64:
        print("Refusing more than 64 concurrent workers.", file=sys.stderr)
        return 2

    sampler = Sampler(args.ssh, f"{args.out}_samples.csv")
    sampler.start()
    time.sleep(3)
    if not sampler.rows:
        print("Server sampler returned no data; check ssh access.", file=sys.stderr)
        sampler.stop()
        return 1
    print(f"baseline for {args.baseline_seconds}s (existing real traffic included)")
    time.sleep(args.baseline_seconds)
    b = window(sampler.rows, sampler.rows[-1][0] - args.baseline_seconds, sampler.rows[-1][0] + 1)
    baseline = {"vram": [min(r[1] for r in b), max(r[1] for r in b)],
                "ram_used": [min(r[6] for r in b), max(r[6] for r in b)],
                "running": max(r[8] for r in b), "kv": max(r[10] for r in b),
                "util_avg": statistics.fmean(r[2] for r in b), "temp": max(r[4] for r in b)}
    print("baseline", json.dumps(baseline))

    results = []
    for workers in stages:
        t0 = time.time()
        stats = asyncio.run(run_stage(workers, args.stage_seconds, args, sampler, headers))
        t1 = time.time()
        result = summarise(workers, stats, sampler.rows, t0, t1)
        results.append(result)
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in result.items()}))
        if result["abort"]:
            print("ABORTED:", result["abort"])
            break
        time.sleep(args.cooldown)
    time.sleep(args.cooldown)  # observe recovery
    tail = sampler.rows[-3:]
    sampler.stop()
    with open(f"{args.out}_results.json", "w") as handle:
        json.dump({"baseline": baseline, "stages": results,
                   "after": {"vram": tail[-1][1], "ram_used": tail[-1][6], "kv": tail[-1][10],
                             "running": tail[-1][8]}}, handle, indent=1)
    print("saved", f"{args.out}_results.json", f"{args.out}_samples.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
