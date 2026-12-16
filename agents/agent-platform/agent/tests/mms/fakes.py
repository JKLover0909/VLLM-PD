"""Fake transport for the MMS views API tests. No network."""


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload


class FakeViewsSession:
    """Records (url, params) per call; serves fixtures by slug.

    List slugs are paginated by the ``page``/``page_size`` params
    (defaults 1/500). ``fail_status`` makes every call fail with that
    status. ``drift_on_page=N`` flips ``as_of_date`` to 2026-12-09 on
    page N. Unknown slug -> 404.
    """

    def __init__(self, envelopes, anchor=None, fail_status=None, drift_on_page=None):
        self.headers = {}
        self.calls = []
        self._envelopes = envelopes or {}
        self._anchor = anchor
        self._fail_status = fail_status
        self._drift_on_page = drift_on_page

    def get(self, url, params=None, timeout=None):
        recorded = dict(params) if isinstance(params, dict) else params
        self.calls.append((url, recorded))
        if self._fail_status is not None:
            return FakeResponse({}, status_code=self._fail_status)
        slug = url.rstrip("/").rsplit("/", 1)[-1]
        if slug == "data-as-of":
            payload = self._anchor
            if payload is None:
                payload = self._envelopes.get("data-as-of")
            if payload is None:
                return FakeResponse({}, status_code=404)
            return FakeResponse(payload)
        env = self._envelopes.get(slug)
        if env is None:
            return FakeResponse({}, status_code=404)
        params = params or {}
        try:
            page = int(params.get("page", 1))
        except (TypeError, ValueError):
            page = 1
        try:
            page_size = int(params.get("page_size", 500))
        except (TypeError, ValueError):
            page_size = 500
        if page < 1:
            page = 1
        if page_size < 1:
            page_size = 500
        all_items = list(env.get("items", []))
        start = (page - 1) * page_size
        payload = dict(env)
        payload["items"] = all_items[start:start + page_size]
        payload["total"] = max(len(all_items), int(env.get("total", 0) or 0))
        payload["page"] = page
        payload["page_size"] = page_size
        if self._drift_on_page is not None and page == int(self._drift_on_page):
            payload["as_of_date"] = "2026-12-09"
        return FakeResponse(payload)
