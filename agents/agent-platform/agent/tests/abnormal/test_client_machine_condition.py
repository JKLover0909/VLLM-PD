import json

import requests

from domain.abnormal.readonly import readonly_abnormal_client


def _client_with_transport(sent):
    client = readonly_abnormal_client("svc", "pw")
    client.token = "t"

    def transport(request, **kw):
        sent.append(json.loads(request.body))
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"code": 200, "data": []}'
        response.headers["content-type"] = "application/json"
        return response

    client.s._transport = transport
    return client


def test_list_machine_reports_includes_machine_condition_keys():
    sent = []
    client = _client_with_transport(sent)

    client.list_reports("AB_MACHINE_MKHC")

    condition = sent[0]["Condition"]
    assert condition["Machine_Id"] == ""
    assert condition["Machine_Name"] == ""


def test_count_machine_reports_includes_machine_condition_keys():
    sent = []
    client = _client_with_transport(sent)

    client.count_reports("AB_MACHINE_MKHC")

    condition = sent[0]["Condition"]
    assert condition["Machine_Id"] == ""
    assert condition["Machine_Name"] == ""


def test_product_reports_do_not_include_machine_condition_keys():
    for method in ("list_reports", "count_reports"):
        sent = []
        client = _client_with_transport(sent)

        getattr(client, method)("AB_PRODUCT_MKHC")

        condition = sent[0]["Condition"]
        assert "Machine_Id" not in condition
        assert "Machine_Name" not in condition


def test_caller_machine_condition_overrides_empty_default():
    sent = []
    client = _client_with_transport(sent)

    client.list_reports("AB_MACHINE_MKHC", condition={"Machine_Id": "D202-01"})

    assert sent[0]["Condition"]["Machine_Id"] == "D202-01"
