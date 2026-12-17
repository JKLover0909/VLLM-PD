import asyncio
import json
from pathlib import Path
import time
from contextlib import closing
import sqlite3
from types import SimpleNamespace as NS
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from src.api import admin_console as admin, admin_usage as usage, work_mms
from src.auth.employee_session_store import EmployeeSessionStore


@pytest.fixture
def env(tmp_path):
    sessions=EmployeeSessionStore(tmp_path/'auth.sqlite')
    records={'owner@meiko.vn':'100001','other@meiko.vn':'100002'}
    directory=NS(lookup_by_email=lambda e:dict(id=records[e],department='Test') if e in records else None)
    store=NS(email_for_employee=lambda uid:next((k for k,v in records.items() if v==uid),None),status=lambda *_:'active')
    # Fresh per-test DB under tmp_path; system_info scans siblings read-only.
    db=usage.Store(tmp_path/'admin.sqlite')
    app=FastAPI();console=admin.Console(db,'owner@meiko.vn',directory,store,sessions,'https://test')
    app.include_router(console.router());app.state.admin=console
    client=TestClient(app,base_url='https://test')
    return client,console,sessions,store


def auth(client,sessions,uid):
    issued=sessions.create(uid,ttl_seconds=600)
    client.cookies.set('__Host-employee_session',issued.token)
    return {'Origin':'https://test','X-CSRF-Token':issued.csrf_token}


def test_access(env):
    c,a,s,p=env
    assert c.get('/admin/api/overview?email=owner@meiko.vn').status_code==401
    auth(c,s,'100002')
    assert c.get('/admin/api/overview').status_code==403
    auth(c,s,'100001')
    assert c.get('/admin/api/me').json()['role']=='owner'
    assert c.get('/admin/api/overview').headers['cache-control']=='no-store'
    p.status=lambda *_:'must_change'
    assert c.get('/admin/api/requests').status_code==403


def test_control_and_revocation(env):
    c,a,s,p=env
    old=s.create('100002',ttl_seconds=300)
    h=auth(c,s,'100001')
    data={'email':'other@meiko.vn','locked':True,'daily_requests':2,'daily_tokens':12,'admin':False}
    assert c.post('/admin/api/policy',json=data).status_code==403
    assert c.post('/admin/api/policy',headers=h,json={**data,'email':'owner@meiko.vn'}).status_code==400
    assert c.post('/admin/api/policy',headers=h,json=data).status_code==200
    assert a.locked('100002') and s.get(old.token,revalidate=lambda _:True) is None
    assert c.post('/admin/api/policy',headers=h,json={**data,'locked':False,'admin':True}).status_code==200
    h=auth(c,s,'100002')
    assert c.get('/admin/api/me').json()['role']=='admin'
    assert c.post('/admin/api/policy',headers=h,json=data).status_code==403


def test_request_and_token_limit(env):
    c,a,s,p=env
    h=auth(c,s,'100001')
    for tokens,requests in [(0,1),(4,0)]:
        a.db.set_policy('100002','other@meiko.vn',False,requests,tokens,False,'100001')
        if requests:
            trace=a.db.start('100002','other@meiko.vn','Test','work','vtea',0)
            trace.calls.append(dict(model='auto-model',actual=None,ms=20,input=3,output=2,status='success',fallback=None))
            trace.finish('success')
        with pytest.raises(HTTPException) as exc:a.db.start('100002','other@meiko.vn','Test','work','vtea',0)
        assert exc.value.status_code==429
    assert c.get('/admin/api/users',headers=h).json()['items'][0]['tokens']==5


def test_sse_no_content_and_drilldown(env):
    c,a,s,p=env
    a.db.set_policy('100002','other@meiko.vn',False,0,0,False,'100001')  # no limits: prior test left quotas
    auth(c,s,'100001')
    async def stream():
        async with usage.llm('auto-model') as call:
            call.response(NS(usage=NS(prompt_tokens=8,completion_tokens=4),model='example'))
        usage.tool('mes_data','VERIFIED',54)
        yield 'data: '+json.dumps({'type':'token','content':'DO-NOT-PERSIST'})+'\n\n'
        yield 'data: '+json.dumps({'type':'error','code':'WORK_UNAVAILABLE','message':'secret!'})+'\n\n'
    async def run():
        trace=a.db.start('100002','other@meiko.vn','Test','work','vtea',1)
        assert c.get('/admin/api/live').json()['items']
        return [item async for item in usage.observe(stream(),trace)]
    assert len(asyncio.run(run()))==2
    r=c.get('/admin/api/requests?mode=work').json()['items'][0]
    assert r['status']=='failed' and r['tokens']==12 and r['ttft_ms'] is not None
    detail=c.get('/admin/api/requests/'+r['id']).json()
    assert detail['tools'][0]['name']=='mes_data' and len(detail['calls'])==1
    assert 'secret!' not in str(detail) and 'DO-NOT-PERSIST' not in str(detail)
    assert not c.get('/admin/api/live').json()['items']
    assert c.get('/admin/api/requests?mode=chat').json()['items']==[]
    assert 'other@meiko.vn' in c.get('/admin/api/export').text
    assert c.get('/admin/api/overview').json()['failed']==1


def test_cancel_no_fake_tokens(env):
    c,a,s,p=env
    auth(c,s,'100001')
    async def events():
        yield 'data: {"type":"status"}\n\n'
    async def run():
        trace=a.db.start('000000','Guest','','chat','vtea',0)
        gen=usage.observe(events(),trace)
        await gen.__anext__()
        await gen.aclose()
    asyncio.run(run())
    row=c.get('/admin/api/requests').json()['items'][0]
    assert row['status']=='cancelled' and row['tokens'] is None and row['email']=='Guest'


def test_snapshot_metadata_and_mms_failure(env,tmp_path,monkeypatch):
    c,a,s,p=env
    with closing(sqlite3.connect(tmp_path/'mes.sqlite')) as db:
        db.executescript(Path('database/schema/mes.sql').read_text())
        db.execute("INSERT INTO schema_metadata VALUES('imported_at','2026-12-16')")
    monkeypatch.setattr(a, 'snapshots', lambda: [])
    monkeypatch.setenv('MMS_VIEW_API_URL','http://test');monkeypatch.setenv('MMS_VIEW_API_KEY','test')
    monkeypatch.setattr(work_mms,'_client',lambda:NS(s=NS(close=lambda:None),get_anchor=lambda:NS(as_of_date='2026-12-16')))
    assert a.snapshots()==[]
    auth(c,s,'100001')
    assert c.get('/admin/api/health').json()['mms']=='2026-12-16'
    def failed():raise ValueError('downstream')
    monkeypatch.setattr(work_mms,'_client',failed)
    assert c.get('/admin/api/health').json()['mms']=='unavailable'
    monkeypatch.delenv('MMS_VIEW_API_KEY')
    assert c.get('/admin/api/health').json()['mms'] is None


def test_sessions_expose_counts_not_tokens(tmp_path):
    clock=[time.time()]
    store=EmployeeSessionStore(tmp_path/'sessions.sqlite',clock=lambda:clock[0])
    store.create('100002',ttl_seconds=600);store.create('100002',ttl_seconds=600)
    now=clock[0]
    clock[0]=now+599  # expires_at (now+600) still strictly greater than clock
    counts=list(store.active_counts())
    assert counts==[('100002',2,now+600)]
    clock[0]=now+600  # boundary: expiry equals clock -> expired
    assert store.active_counts()==[]
    assert store.create('100002',ttl_seconds=600).token not in repr(counts)


def test_health_endpoint_and_snapshot_history(env,monkeypatch,tmp_path):
    c,a,s,p=env
    monkeypatch.delenv('MMS_VIEW_API_URL',raising=False);monkeypatch.delenv('MMS_VIEW_API_KEY',raising=False)
    with a.db.connect() as db:
        db.execute('INSERT INTO snapshots VALUES(?,?,?)',('mes.sqlite','2026-12-16',1234))
    auth(c,s,'100001')
    body=c.get('/admin/api/health').json()
    assert body['mms'] is None and body['oracle']==[]
    assert body['history']==[{'source':'mes.sqlite','imported_at':'2026-12-16','rows':1234}]
    monkeypatch.setenv('MMS_VIEW_API_URL','http://test')
    assert c.get('/admin/api/health').json()['mms'] is None
