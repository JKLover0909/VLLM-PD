"""Integration tests with a temporary directory, account store and fake mailer."""
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.account_auth import create_account_router
from src.api.employee_password_auth import create_employee_password_router
from src.auth.employee_password_reset import PasswordResetService
from src.auth.employee_password_store import EmployeePasswordStore

EMAIL = 'sample@meiko.vn'
ID = '001234'
NEW = 'デモ password 123'
HEADERS = {'origin': 'https://example.test', 'x-requested-with': 'employee-password-auth'}


@pytest.fixture
def flow(tmp_path):
    store = EmployeePasswordStore(tmp_path / 'users.sqlite')
    clock, sent = [100.0], []
    directory = {EMAIL: ID}
    reset = PasswordResetService(store.db_path, b'x' * 32, lambda _, code: sent.append(code), clock=lambda: clock[0])
    app = FastAPI()
    app.include_router(create_account_router(tmp_path / 'old.sqlite', employee_mode=True))
    app.include_router(create_employee_password_router(
        store, lookup_employee_id=directory.get,
        lookup_email=lambda eid: EMAIL if eid == ID else None,
        allowed_origin=HEADERS['origin'], rate_limit=lambda *_: None,
        reset_service=reset, verified_reset_recipient=lambda email: email == EMAIL,
        profile=lambda eid: {'id': eid, 'name': 'Synthetic'},
    ))
    def client():
        return TestClient(app, base_url=HEADERS['origin'], headers=HEADERS)
    c = client()
    def post(path, **kw):
        return c.post('/auth/password/' + path, json={'identifier': ID, **kw})
    return SimpleNamespace(post=post, c=c, store=store, reset=reset, clock=clock, sent=sent,
                           directory=directory, client=client)


def test_first_use_without_provision_and_change(flow):
    assert flow.c.post('/auth/register', json={}).status_code == 410
    assert flow.post('login', password='bad').status_code == 401
    assert flow.post('login', password=ID).status_code == 401
    assert flow.post('activate', password=ID, new_password=NEW).status_code == 400
    first = flow.post('login', identifier=EMAIL.upper(), password=ID)
    assert first.status_code == 200
    assert first.json()['employee']['id'] == ID
    assert first.json()['employee']['initial_password'] is True
    assert flow.c.get('/auth/password/session').json()['employee']['initial_password'] is True
    csrf = {'x-csrf-token': first.json()['csrf_token']}
    assert flow.c.post('/auth/password/change', json={'password':ID,'new_password':NEW}, headers=csrf).status_code == 204
    assert flow.c.get('/auth/password/session').json()['employee']['initial_password'] is False
    assert flow.post('activate', identifier=EMAIL, password=ID, new_password=NEW).status_code == 400
    assert flow.post('login', identifier=EMAIL, password=ID).status_code == 401
    other = flow.client()
    assert other.post('/auth/password/login', json={'email': EMAIL.upper(), 'password': NEW}).status_code == 200
    assert flow.c.post('/auth/password/change', json={'password':'bad','new_password':NEW+'!'}, headers=csrf).status_code == 400
    flow.post('reset/request')
    assert flow.c.post('/auth/password/change', json={'password':NEW,'new_password':NEW+'!'}, headers=csrf).status_code == 204
    assert flow.c.get('/auth/password/session').status_code == 200
    assert other.get('/auth/password/session').status_code == 401
    assert flow.post('reset/confirm', code=flow.sent[0], new_password=NEW).status_code == 400
    assert flow.post('login', password=NEW+'!').status_code == 401
    assert flow.post('login', identifier=EMAIL, password=NEW+'!').status_code == 200


def test_unknown_and_conflicting_identities(flow):
    assert flow.post('login', password=ID, email='wrong@meiko.vn').status_code == 422
    assert flow.post('login', identifier='000000', password='000000').status_code == 401
    flow.directory[EMAIL] = '654321'
    assert flow.post('login', password=ID).status_code == 401
    assert flow.post('reset/request').status_code == 200
    assert not flow.sent


def test_reset_missing_account_and_retry_failure(flow):
    assert flow.post('reset/request').json()['retry_after'] == 60
    flow.clock[0] += 10
    assert flow.post('reset/request', identifier=EMAIL).json()['retry_after'] == 50
    assert len(flow.sent) == 1
    flow.clock[0] += 51
    def fail(*_):
        raise RuntimeError('offline')
    flow.reset._sender = fail
    assert flow.post('reset/request').status_code == 503
    code = flow.sent[0]
    r = flow.post('reset/confirm', code=code, new_password=NEW)
    assert r.json()['employee']['id'] == ID
    assert flow.c.get('/auth/password/session').status_code == 200
    assert flow.post('reset/confirm', code=code, new_password=NEW).json()['detail']['code'] == 'CODE_USED'
    assert flow.post('login', identifier=EMAIL, password=NEW).status_code == 200


def test_slow_resend_cannot_restore_consumed_code(flow):
    flow.post('reset/request')
    flow.clock[0] += 61
    previous = flow.sent[0]
    def resend(_, code):
        flow.sent.append(code)
        assert flow.post('reset/confirm', code=previous, new_password=NEW).status_code == 200
    flow.reset._sender = resend
    flow.post('reset/request')
    assert len(flow.sent) == 2
    assert flow.post('reset/confirm', code=flow.sent[-1], new_password=NEW).status_code == 400
    assert flow.store.verify(EMAIL, ID, NEW)


def test_expired_and_exhausted(flow):
    flow.post('reset/request')
    flow.clock[0] += 601
    assert flow.post('reset/confirm', code=flow.sent[0], new_password=NEW).json()['detail']['code'] == 'CODE_EXPIRED'
    flow.post('reset/request')
    wrong = '111111' if flow.sent[-1] != '111111' else '222222'
    for n in range(5):
        r = flow.post('reset/confirm', code=wrong, new_password=NEW)
        assert r.json()['detail']['code'] == ('CODE_EXHAUSTED' if n == 4 else 'CODE_INVALID')


def test_default_password_is_optional_until_changed(flow):
    assert flow.store.provision(EMAIL, ID)
    assert flow.post('login', password=ID).status_code == 401
    assert flow.post('login', identifier=EMAIL, password='001235').status_code == 401
    assert flow.c.get('/auth/password/session').status_code == 401
    for _ in range(2):
        result = flow.post('login', identifier=EMAIL, password=ID)
        assert result.status_code == 200 and result.json()['employee']['initial_password']
    csrf = {'x-csrf-token': result.json()['csrf_token']}
    assert flow.c.post('/auth/password/change', json={'password':'bad','new_password':NEW}, headers=csrf).status_code == 400
    assert flow.store.must_change(EMAIL)
    assert flow.post('activate', identifier=EMAIL, password=ID, new_password=NEW).status_code == 400
    assert flow.c.post('/auth/password/change', json={'password':ID,'new_password':NEW}, headers=csrf).status_code == 204
    assert not flow.store.must_change(EMAIL)
    assert flow.post('login', identifier=EMAIL, password=ID).status_code == 401
    assert flow.post('login', password=NEW).status_code == 401
    assert flow.post('login', identifier=EMAIL, password=NEW).status_code == 200
