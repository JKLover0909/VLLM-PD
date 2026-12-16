"""Read-only requests session: one gate in ``send`` for every outbound request.

The client replaces its ``requests.Session`` with this wrapper, so every hop of a
redirect is checked too. The only allowed call besides the allowlist is the exact
sign-in URL, rate limited per process (a failed sign-in tripping a lockout is the
risk this cap exists for).
"""
from __future__ import annotations

import collections
import threading
import time
from typing import Callable
from urllib.parse import urlsplit

import requests


class ReadOnlyViolation(RuntimeError):
    pass


class SigninCapExceeded(ReadOnlyViolation):
    pass


class ReadOnlySession(requests.Session):
    def __init__(self, allow: Callable[[str, str], bool], signin_url: str, client_tag: str,
                 max_signins: int = 3, window_s: float = 600.0, clock=time.monotonic):
        super().__init__()
        self._allow = allow
        self._signin_url = signin_url
        self._client_tag = client_tag
        self._max_signins = max_signins
        self._window_s = window_s
        self._clock = clock
        self._signins: collections.deque[float] = collections.deque()
        self._signin_lock = threading.Lock()

    def send(self, request: requests.PreparedRequest, **kw):
        method = request.method.upper()
        path = urlsplit(request.url).path
        if method == "POST" and request.url == self._signin_url:
            self._check_signin_cap()
        elif not self._allow(method, path):
            raise ReadOnlyViolation(f"read-only session refused {method} {path}")
        request.headers["X-Client-Tag"] = self._client_tag
        return self._transport(request, **kw)

    def _transport(self, request, **kw):
        return super().send(request, **kw)

    def _check_signin_cap(self) -> None:
        now = self._clock()
        with self._signin_lock:
            while self._signins and now - self._signins[0] > self._window_s:
                self._signins.popleft()
            if len(self._signins) >= self._max_signins:
                raise SigninCapExceeded(
                    f"sign-in cap of {self._max_signins} per {self._window_s:g}s reached")
            self._signins.append(now)
