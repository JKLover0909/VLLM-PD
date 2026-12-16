import threading

from domain.msm.client import MsmClient


class _Resp:
    def __init__(self, code, body):
        self.status_code, self._body, self.text = code, body, ""

    def json(self):
        return self._body


class _Session:
    """GET → 401 unless Authorization carries newest token. All first requests meet at barrier."""

    def __init__(self, n):
        self.headers = {"Authorization": "Bearer T1"}
        self.signins = 0
        self.barrier = threading.Barrier(n, timeout=5)
        self.first = set()
        self.lock = threading.Lock()

    def get(self, url, params=None, timeout=None):
        sent = self.headers["Authorization"]
        me = threading.get_ident()
        with self.lock:
            first = me not in self.first
            self.first.add(me)
        if first:
            self.barrier.wait()
        if sent != "Bearer T2":
            return _Resp(401, {})
        return _Resp(200, {"data": [{"machineId": "M1"}]})

    def post(self, url, json=None, timeout=None):
        with self.lock:
            self.signins += 1
        return _Resp(200, {"data": {"token": "T2", "user": {}}})


def test_parallel_401_signs_in_once():
    c = MsmClient("u", "p")
    c.token = "T1"
    c.s = _Session(8)
    results, errors = [], []

    def run():
        try:
            results.append(c.rows("MSM_MACHINE_GET_001"))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=run) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert errors == []
    assert c.s.signins == 1
    assert results == [[{"machineId": "M1"}]] * 8


def test_ensure_signs_in_once_when_no_token():
    c = MsmClient("u", "p")
    c.s = _Session(1)
    c.s.headers = {"Authorization": "Bearer T2"}
    c._ensure()
    c._ensure()
    assert c.s.signins == 1 and c.token == "T2"
