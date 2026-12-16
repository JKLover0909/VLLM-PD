"""Untrusted tool args must never reach the MES SQL Condition or URL raw."""
import pytest

from domain.abnormal import domain, models
from domain.abnormal.client import AbnormalClient
from domain.abnormal.tools.lookup import get_report_detail, search_reports
from domain.abnormal.tools.navigation import navigate_page


class FakeClient:
    def __init__(self, rows=None):
        self.calls = []
        self.rows = rows or []

    def list_reports(self, abnormal="AB_PRODUCT_MKHC", condition=None, limit=16, offset=0):
        self.calls.append(("list_reports", abnormal, dict(condition or {}), limit))
        return self.rows

    def count_reports(self, abnormal="AB_PRODUCT_MKHC", condition=None):
        return len(self.rows)

    def get_form(self, form_id, category="Q0202-06", user_id=None):
        self.calls.append(("get_form", form_id, category))
        return {"Form_Id": form_id, "form_data": {}}


# --- existing behaviour kept -------------------------------------------------

@pytest.mark.parametrize("progress, clause", [
    ("100%", " = '100%' "),
    ("0%", " = '0%' "),
    (" 56% ", " = '56%' "),
    ("56", " LIKE '%56%' "),
    ("", " LIKE '%%' "),
    ("   ", " LIKE '%%' "),
    (None, " LIKE '%%' "),
    (100, " LIKE '%100%' "),
])
def test_progress_valid_values_build_same_clause(progress, clause):
    fake = FakeClient()
    out = search_reports(fake, progress=progress)
    assert out["count"] == 0 and out["reports"] == []
    assert fake.calls[0][2]["Progress"] == clause


def test_valid_ids_and_abnormal_pass_through_unchanged():
    fake = FakeClient()
    search_reports(fake, form_id=" Q0202-06-20261027-0007 ", lot_id="000786-01-000",
                   product_id="3736-0070", abnormal="AB_MACHINE_MKHC", limit=5)
    _, abnormal, cond, limit = fake.calls[0]
    assert abnormal == "AB_MACHINE_MKHC"
    assert cond["Form_Id"] == "Q0202-06-20261027-0007"
    assert cond["Lot_Id"] == "000786-01-000"
    assert cond["Product_Id"] == "3736-0070"
    assert limit == 5


@pytest.mark.parametrize("limit, sent", [("7", 7), (None, 5), (101, 100), (10_000, 100), (1, 1)])
def test_limit_coerced_defaulted_or_clamped(limit, sent):
    fake = FakeClient()
    search_reports(fake, limit=limit)
    assert fake.calls[0][3] == sent


@pytest.mark.parametrize("value", ["A 01", "LOT.01/02", "000786-01-000", 3736])
def test_id_widened_charset_and_numbers_accepted(value):
    fake = FakeClient()
    search_reports(fake, lot_id=value)
    assert fake.calls[0][2]["Lot_Id"] == str(value)


@pytest.mark.parametrize("value", ["   ", "", None])
def test_blank_ids_mean_no_filter(value):
    fake = FakeClient()
    search_reports(fake, form_id=value, lot_id=value, product_id=value)
    cond = fake.calls[0][2]
    assert "Form_Id" not in cond and "Lot_Id" not in cond and "Product_Id" not in cond


# --- injection rejected before any backend call ------------------------------

@pytest.mark.parametrize("progress", [
    "100%' OR '1'='1",
    "1' OR '1'='1",
    "100%'; DROP TABLE x; --",
    "%",
    "%%",
    "1000%",
    "100%%",
    "-1%",
    "abc",
    "١٠٠%",  # Arabic-Indic digits
    "10\n0%",
    "５０%",        # full-width digits
    "96.5%",                # backend values are integers
    96.5,
    True,
    ["100%"],
    {"v": 1},
])
def test_progress_invalid_returns_bad_args_and_sends_nothing(progress):
    fake = FakeClient()
    out = search_reports(fake, progress=progress)
    assert out["error"] == "BAD_ARGS"
    assert out["field"] == "progress"
    assert fake.calls == []


@pytest.mark.parametrize("field", ["form_id", "lot_id", "product_id"])
@pytest.mark.parametrize("value", [
    "x' OR '1'='1",
    "Q0202-06%",
    "a;b",
    "Lô-01",
    "a" * 65,
    "A\nB",
    'a"b',
    "a\\b",
    "a`b",
    "a\tb",
    True,
    ["x"],
])
def test_id_fields_invalid_return_bad_args(field, value):
    fake = FakeClient()
    out = search_reports(fake, **{field: value})
    assert out["error"] == "BAD_ARGS"
    assert out["field"] == field
    assert fake.calls == []


@pytest.mark.parametrize("abnormal", [
    "AB_PRODUCT_MKHC&act=AB_P_00_DELETE",
    "ab_product_mkhc",
    "",
    "AB_OTHER",
    ["AB_PRODUCT_MKHC"],
    {"k": 1},
    None,
])
def test_abnormal_not_in_allow_list_returns_bad_args(abnormal):
    fake = FakeClient()
    out = search_reports(fake, abnormal=abnormal)
    assert out["error"] == "BAD_ARGS"
    assert out["field"] == "abnormal"
    assert fake.calls == []


@pytest.mark.parametrize("limit", ["5 OR 1=1", 0, -1, "-1", True, 2.5, "５"])
def test_limit_must_be_int_in_range(limit):
    fake = FakeClient()
    out = search_reports(fake, limit=limit)
    assert out["error"] == "BAD_ARGS"
    assert out["field"] == "limit"
    assert fake.calls == []


def test_get_report_detail_rejects_bad_form_id_and_category():
    fake = FakeClient()
    assert get_report_detail(fake, form_id="Q1' OR '1'='1")["field"] == "form_id"
    assert get_report_detail(fake, form_id="Q0202-06-1", category="Q0202-99")["field"] == "category"
    assert get_report_detail(fake, form_id="Q0202-06-1", category=["Q0202-06"])["field"] == "category"
    assert get_report_detail(fake, form_id="   ")["field"] == "form_id"
    assert fake.calls == []


def test_get_report_detail_valid_unchanged():
    fake = FakeClient()
    out = get_report_detail(fake, form_id=" Q0202-07-20261027-0001 ", category="Q0202-07")
    # Progress lookup runs first; the authoritative get_form call is last.
    assert fake.calls[0] == ("list_reports", "AB_MACHINE_MKHC", {"Form_Id": "Q0202-07-20261027-0001"}, 1)
    assert fake.calls[1] == ("get_form", "Q0202-07-20261027-0001", "Q0202-07")
    assert out["direct_url"].endswith("/ABNORMAL/AB_MACHINE_MKHC?formid=Q0202-07-20261027-0001")


# --- client: abnormal goes into the URL query string -------------------------

@pytest.mark.parametrize("method", ["list_reports", "count_reports"])
def test_client_rejects_unknown_abnormal_before_http(method):
    client = AbnormalClient("u", "p", "http://fake.invalid")
    client.token = "t"

    def boom(*a, **kw):
        raise AssertionError("HTTP must not be called")

    client.s.post = boom
    with pytest.raises(ValueError):
        getattr(client, method)("AB_PRODUCT_MKHC&act=X")


def test_bad_args_value_is_repr_truncated():
    out = search_reports(FakeClient(), progress="x" * 200)
    assert out["value"] == repr("x" * 80)


# --- second sink: direct links / navigation URL ------------------------------

@pytest.mark.parametrize("mod", [models, domain])
def test_make_direct_url_valid_form_id_unchanged(mod):
    url = mod.make_direct_url("Q0202-06-20261027-0007")
    assert url.endswith("/ABNORMAL/AB_PRODUCT_MKHC?formid=Q0202-06-20261027-0007")


@pytest.mark.parametrize("mod", [models, domain])
def test_make_direct_url_quotes_query_breakers(mod):
    url = mod.make_direct_url("a&redirect=http://evil/#x y")
    query = url.split("?formid=", 1)[1]
    assert query == "a%26redirect%3Dhttp%3A%2F%2Fevil%2F%23x%20y"


def test_navigate_page_form_id_cannot_add_query_params():
    res = navigate_page(target="form_detail", form_id="a&b=c")
    url = res["nav"]["url"]
    assert "&" not in url
    assert url.endswith("?formid=a%26b%3Dc")
