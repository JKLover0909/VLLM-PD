"""Phát lại request thật của agent với N người dùng đồng thời. Mỗi 'user' chạy liên tục R request.
Giả lập cache hit thực tế: mỗi user giữ prefix system+tools giống nhau (giống agent thật)."""
import json, sys, time, random, statistics as st, concurrent.futures as cf, requests
URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8998/v1/chat/completions"
bodies = json.load(open(sys.argv[2]))
levels = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1, 2, 4, 8, 12]
R = 6
def one(b):
    body = {"model": "x", "messages": b["messages"], "temperature": 0.2, "max_tokens": 1500,
            "chat_template_kwargs": {"enable_thinking": False}}
    if b["tools"]: body["tools"] = b["tools"]
    t0 = time.perf_counter()
    r = requests.post(URL, json=body, timeout=600)
    dt = time.perf_counter() - t0
    u = r.json().get("usage", {}) if r.ok else {}
    return dt, r.status_code, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
def user(seed):
    rnd = random.Random(seed); return [one(rnd.choice(bodies)) for _ in range(R)]
print("users | req | p50 s | p95 s | max s | err | tok sinh/s tổng | req/phút")
for n in levels:
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(n) as ex:
        res = [x for lst in ex.map(user, range(n)) for x in lst]
    wall = time.perf_counter() - t0
    lat = sorted(x[0] for x in res); err = sum(1 for x in res if x[1] != 200)
    p95 = lat[max(0, int(len(lat) * .95) - 1)]
    gen = sum(x[3] for x in res)
    print(f"{n:5} | {len(res):3} | {st.median(lat):5.2f} | {p95:5.2f} | {lat[-1]:5.2f} | {err:3} | {gen/wall:8.1f} | {len(res)/wall*60:6.1f}", flush=True)
