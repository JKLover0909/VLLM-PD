"""Offline tests for the Chat web-search helper (ddgs and HTTP APIs are stubbed)."""

import json
import logging
import sys
import types

import httpx
import pytest

from src.api import chat_web


def install_ddgs(monkeypatch, results=None, error=None):
    calls = []

    class FakeDDGS:
        def __init__(self, timeout=None):
            calls.append({"timeout": timeout})

        def text(self, query, **kwargs):
            calls.append({"query": query, **kwargs})
            if error:
                raise error
            return results or []

    module = types.ModuleType("ddgs")
    module.DDGS = FakeDDGS
    monkeypatch.setitem(sys.modules, "ddgs", module)
    return calls


def test_clean_query_collapses_whitespace_and_caps_length():
    assert chat_web.clean_query('  "giá   vàng \n hôm nay"  ') == "giá vàng hôm nay"
    assert len(chat_web.clean_query("x " * 400)) <= chat_web.MAX_QUERY_CHARS
    assert chat_web.clean_query("   ") == ""


def test_search_normalises_filters_and_dedupes(monkeypatch):
    calls = install_ddgs(monkeypatch, results=[
        {"title": "Tin A", "href": "https://a.example/x", "body": "Nội dung A " * 100},
        {"title": "Trùng", "href": "https://a.example/x", "body": "dup"},
        {"title": "Không an toàn", "href": "javascript:alert(1)", "body": "x"},
        {"title": "", "href": "https://b.example", "body": "thiếu tiêu đề"},
        {"title": "Tin B", "href": "https://b.example/y", "body": "Nội dung B"},
    ])
    results = chat_web.search_ddgs("giá vàng", max_results=5, timeout=7, region="vn-vi")
    assert [item.url for item in results] == ["https://a.example/x", "https://b.example/y"]
    assert len(results[0].snippet) <= chat_web.MAX_SNIPPET_CHARS
    assert calls[0]["timeout"] == 7
    assert calls[1]["query"] == "giá vàng" and calls[1]["region"] == "vn-vi"
    assert calls[1]["max_results"] == 5


def test_search_failure_returns_empty_without_raising(monkeypatch):
    monkeypatch.setattr(chat_web, "_sleep", lambda seconds: None)
    install_ddgs(monkeypatch, error=RuntimeError("network down"))
    assert chat_web.search_ddgs("x", max_results=3, timeout=3, region="wt-wt") == []


def test_flaky_backends_are_retried_with_a_different_region(monkeypatch):
    monkeypatch.setattr(chat_web, "_sleep", lambda seconds: None)
    attempts = []
    good = [{"title": "Tin", "href": "https://a.example/x", "body": "Nội dung"}]

    class FlakyDDGS:
        def __init__(self, timeout=None):
            pass

        def text(self, query, **kwargs):
            attempts.append(kwargs["region"])
            if len(attempts) < 3:
                raise RuntimeError("No results found.")
            return good

    module = types.ModuleType("ddgs")
    module.DDGS = FlakyDDGS
    monkeypatch.setitem(sys.modules, "ddgs", module)
    results = chat_web.search_ddgs("tin", max_results=3, timeout=3, region="vn-vi")
    assert [item.url for item in results] == ["https://a.example/x"]
    assert attempts == ["vn-vi", "wt-wt", "vn-vi"]


def test_empty_results_also_trigger_a_retry_then_give_up(monkeypatch):
    monkeypatch.setattr(chat_web, "_sleep", lambda seconds: None)
    calls = install_ddgs(monkeypatch, results=[])
    assert chat_web.search_ddgs("tin", max_results=3, timeout=3, region="vn-vi") == []
    assert len([call for call in calls if "query" in call]) == chat_web.MAX_ATTEMPTS


def test_empty_query_never_hits_the_network(monkeypatch):
    calls = install_ddgs(monkeypatch, results=[{"title": "t", "href": "https://x.y", "body": "b"}])
    assert chat_web.search_ddgs("   ", max_results=3, timeout=3, region="wt-wt") == []
    assert calls == []


def test_format_results_numbers_sources_and_marks_untrusted():
    items = [chat_web.WebResult("Tiêu đề", "https://x.example/p", "Đoạn trích")]
    text = chat_web.format_results(items, budget_chars=2000)
    assert text.startswith("[1] Tiêu đề")
    assert "https://x.example/p" in text and "Đoạn trích" in text
    assert chat_web.format_results([], 2000) == ""
    long_items = [chat_web.WebResult(f"T{i}", f"https://x.example/{i}", "s" * 400) for i in range(10)]
    assert len(chat_web.format_results(long_items, budget_chars=900)) <= 900


def test_region_follows_ui_language():
    assert chat_web.region_for("ja") == "jp-jp"
    assert chat_web.region_for("vi") == "vn-vi"
    assert chat_web.region_for("xx") == "vn-vi"



# ------------------------------------------------------------- keyed providers

KEY = "tvly-SECRET-KEY-123"


def install_http(monkeypatch, handler):
    seen = []

    def wrapped(request):
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(
        chat_web, "_http_client",
        lambda timeout: httpx.Client(transport=httpx.MockTransport(wrapped), timeout=timeout),
    )
    return seen


TAVILY_OK = {"results": [
    {"title": "Giá vàng SJC", "url": "https://news.example/vang", "content": "Vàng SJC tăng " * 80, "score": 0.9},
    {"title": "Bad scheme", "url": "javascript:alert(1)", "content": "x"},
    {"title": "", "url": "https://x.example", "content": "no title"},
    {"title": "Tin B", "url": "https://b.example/y", "content": "Nội dung B"},
]}


def test_tavily_request_follows_the_documented_contract(monkeypatch):
    seen = install_http(monkeypatch, lambda request: httpx.Response(200, json=TAVILY_OK))
    results = chat_web.search("giá vàng", provider="tavily", api_key=KEY, max_results=4, timeout=7, region="vn-vi")
    request = seen[0]
    assert request.method == "POST" and str(request.url) == "https://api.tavily.com/search"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(request.content)
    assert body["query"] == "giá vàng" and body["max_results"] == 4
    assert body["search_depth"] == "basic" and body["include_answer"] is False
    assert body["include_raw_content"] is False and body["include_images"] is False
    assert KEY not in request.content.decode("utf-8")
    assert [item.url for item in results] == ["https://news.example/vang", "https://b.example/y"]
    assert len(results[0].snippet) <= chat_web.MAX_SNIPPET_CHARS


BRAVE_OK = {"web": {"results": [
    {"title": "Gold price", "url": "https://gold.example/p", "description": "Main text",
     "extra_snippets": ["More context from the page", "Another"]},
    {"title": "No desc", "url": "https://x.example/n", "description": ""},
    {"title": "FTP", "url": "ftp://x/y", "description": "bad"},
]}}


def test_brave_request_follows_the_documented_contract(monkeypatch):
    seen = install_http(monkeypatch, lambda request: httpx.Response(200, json=BRAVE_OK))
    results = chat_web.search("giá vàng", provider="brave", api_key=KEY, max_results=3, timeout=7, region="vn-vi")
    request = seen[0]
    assert request.method == "GET"
    assert str(request.url).startswith("https://api.search.brave.com/res/v1/web/search?")
    params = dict(request.url.params)
    assert params["q"] == "giá vàng" and params["count"] == "3"
    assert params["text_decorations"] == "false"
    assert params["country"] == "VN" and params["search_lang"] == "vi"
    assert request.headers["x-subscription-token"] == KEY
    assert request.headers["accept"] == "application/json"
    assert KEY not in str(request.url)
    assert [item.url for item in results] == ["https://gold.example/p"]
    assert "Main text" in results[0].snippet and "More context" in results[0].snippet


def test_brave_retries_once_without_locale_when_the_locale_is_rejected(monkeypatch):
    def handler(request):
        if "country" in request.url.params:
            return httpx.Response(422, json={"error": "bad locale"})
        return httpx.Response(200, json=BRAVE_OK)

    seen = install_http(monkeypatch, handler)
    results = chat_web.search("tin", provider="brave", api_key=KEY, max_results=3, timeout=7, region="jp-jp")
    assert len(seen) == 2 and "country" not in seen[1].url.params
    assert results


def test_japanese_region_maps_to_brave_locale(monkeypatch):
    seen = install_http(monkeypatch, lambda request: httpx.Response(200, json=BRAVE_OK))
    chat_web.search("ニュース", provider="brave", api_key=KEY, max_results=3, timeout=7, region="jp-jp")
    assert dict(seen[0].url.params)["country"] == "JP" and dict(seen[0].url.params)["search_lang"] == "ja"


@pytest.mark.parametrize("provider", ["tavily", "brave"])
def test_missing_key_never_touches_the_network(monkeypatch, provider):
    seen = install_http(monkeypatch, lambda request: httpx.Response(200, json={}))
    assert chat_web.search("x", provider=provider, api_key="  ", max_results=3, timeout=3, region="vn-vi") == []
    assert seen == []


@pytest.mark.parametrize("status", [401, 403, 429, 500])
@pytest.mark.parametrize("provider", ["tavily", "brave"])
def test_provider_errors_degrade_to_empty_without_leaking_the_key(monkeypatch, caplog, provider, status):
    install_http(monkeypatch, lambda request: httpx.Response(status, json={"detail": "nope"}))
    with caplog.at_level(logging.DEBUG):
        results = chat_web.search("x", provider=provider, api_key=KEY, max_results=3, timeout=3, region="vn-vi")
    assert results == []
    assert KEY not in caplog.text
    assert str(status) in caplog.text, "the admin must be able to see why search failed"


def test_timeouts_and_garbage_responses_degrade_to_empty(monkeypatch, caplog):
    def boom(request):
        raise httpx.ConnectTimeout("slow", request=request)

    install_http(monkeypatch, boom)
    assert chat_web.search("x", provider="tavily", api_key=KEY, max_results=3, timeout=3, region="vn-vi") == []
    install_http(monkeypatch, lambda request: httpx.Response(200, text="<html>not json</html>"))
    assert chat_web.search("x", provider="brave", api_key=KEY, max_results=3, timeout=3, region="vn-vi") == []
    install_http(monkeypatch, lambda request: httpx.Response(200, json={"results": "wrong shape"}))
    assert chat_web.search("x", provider="tavily", api_key=KEY, max_results=3, timeout=3, region="vn-vi") == []
    assert KEY not in caplog.text


def test_unknown_provider_returns_nothing(monkeypatch):
    seen = install_http(monkeypatch, lambda request: httpx.Response(200, json={}))
    assert chat_web.search("x", provider="bing", api_key=KEY, max_results=3, timeout=3, region="vn-vi") == []
    assert seen == []


def test_ddgs_provider_does_not_need_a_key(monkeypatch):
    monkeypatch.setattr(chat_web, "_sleep", lambda seconds: None)
    install_ddgs(monkeypatch, results=[{"title": "T", "href": "https://a.example", "body": "Body"}])
    results = chat_web.search("x", provider="ddgs", api_key="", max_results=3, timeout=3, region="vn-vi")
    assert [item.url for item in results] == ["https://a.example"]


def test_provider_readiness_rules():
    assert chat_web.provider_ready("ddgs", "") is True
    assert chat_web.provider_ready("tavily", "") is False
    assert chat_web.provider_ready("tavily", KEY) is True
    assert chat_web.provider_ready("brave", "  ") is False
    assert chat_web.provider_ready("brave", KEY) is True
    assert chat_web.provider_ready("bing", KEY) is False
