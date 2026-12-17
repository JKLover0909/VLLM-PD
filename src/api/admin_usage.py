"""Local usage accounting. Store metadata only, never prompts, responses or session secrets."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager, closing
from contextvars import ContextVar
from datetime import datetime, timedelta
import json
import logging
import shutil
import os
import re
import sqlite3
import time
import uuid
import subprocess
from zoneinfo import ZoneInfo

import anyio
import httpx
from fastapi import HTTPException

TZ = ZoneInfo('Asia/Ho_Chi_Minh')
_current = ContextVar('usage_trace', default=None)
log = logging.getLogger(__name__)
SCHEMA = '''
CREATE TABLE IF NOT EXISTS requests(
 id TEXT PRIMARY KEY, uid TEXT NOT NULL, email TEXT NOT NULL, department TEXT NOT NULL,
 mode TEXT NOT NULL, model TEXT NOT NULL, started REAL NOT NULL, finished REAL,
 status TEXT NOT NULL, ms INTEGER, ttft_ms INTEGER, files INTEGER, web INTEGER DEFAULT 0,
 input INTEGER, output INTEGER, tokens INTEGER, error TEXT, llm_calls INTEGER DEFAULT 0,
 tool_calls INTEGER DEFAULT 0, fallback INTEGER, incomplete INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS by_start ON requests(started);
CREATE INDEX IF NOT EXISTS by_user ON requests(uid,started);
CREATE INDEX IF NOT EXISTS by_status ON requests(status,started);
CREATE TABLE IF NOT EXISTS calls(request_id TEXT REFERENCES requests(id) ON DELETE CASCADE,
 model TEXT, actual TEXT, ms INTEGER, input INTEGER, output INTEGER, status TEXT, fallback INTEGER);
CREATE INDEX IF NOT EXISTS by_request ON calls(request_id);
CREATE TABLE IF NOT EXISTS tools(request_id TEXT REFERENCES requests(id) ON DELETE CASCADE,
 name TEXT, status TEXT, ms INTEGER);
CREATE INDEX IF NOT EXISTS by_tool_request ON tools(request_id);
CREATE TABLE IF NOT EXISTS policies(uid TEXT PRIMARY KEY,email TEXT NOT NULL,locked INTEGER,
 daily_requests INTEGER, daily_tokens INTEGER,admin INTEGER);
CREATE TABLE IF NOT EXISTS changes(at REAL,actor TEXT,action TEXT,uid TEXT,settings TEXT);
CREATE TABLE IF NOT EXISTS daily(day TEXT PRIMARY KEY,requests INTEGER,users INTEGER,failed INTEGER,tokens INTEGER,unknown INTEGER);
CREATE TABLE IF NOT EXISTS settings(retention INTEGER);
CREATE TABLE IF NOT EXISTS snapshots(source TEXT,imported_at TEXT,rows INTEGER,PRIMARY KEY(source,imported_at));
INSERT INTO settings SELECT 90 WHERE NOT EXISTS(SELECT 1 FROM settings);
'''


def system_info(path):
    """Local operational facts only; never endpoints, credentials or business rows."""
    disk = shutil.disk_usage(path.parent)
    info = {'disk_free_gb': round(disk.free/2**30, 2), 'disk_total_gb': round(disk.total/2**30, 2),
            'alerts': [], 'gpus': None, 'vllm': {}, 'oracle': []}
    if disk.free/disk.total < .1:
        info['alerts'].append('DISK_LOW')
    try:
        import psutil
        info['ram_percent'] = psutil.virtual_memory().percent
        info['uptime_s'] = int(time.time()-psutil.Process().create_time())
    except (ImportError, OSError):
        pass
    try:
        result = subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu',
                                 '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, check=True, timeout=2)
        info['gpus'] = [dict(zip(('used_mb','total_mb','utilization','temperature'),
                                 map(int, line.split(','))))
                        for line in result.stdout.splitlines()]
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    for key in ('LITELLM_URL', 'QDRANT_HOST', 'ADMIN_VLLM_METRICS_URL'):
        base = os.getenv(key, '')
        if not base:
            continue
        url = {'LITELLM_URL': base.rstrip('/').removesuffix('/v1')+'/health/liveliness',
               'QDRANT_HOST': f"http://{base}:{os.getenv('QDRANT_PORT','6333')}/healthz",
               'ADMIN_VLLM_METRICS_URL': base}[key]
        try:
            result = httpx.get(url, timeout=2, trust_env=False)
            result.raise_for_status()
            if key == 'ADMIN_VLLM_METRICS_URL':
                for line in result.text.splitlines():
                    match = re.match(r'vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|gpu_cache_usage_perc)(?:\{[^}]*\})?\s+([\d.]+)$', line)
                    if match:
                        info['vllm'][match[1]] = float(match[2])
            else:
                info[key] = True
        except (httpx.HTTPError, ValueError):
            info[key] = False
            info['alerts'].append(key+'_UNAVAILABLE')
    for filename in ('mes.sqlite', 'mes_wms.sqlite'):
        source = path.parent/filename
        if not source.is_file():
            continue
        try:
            with closing(sqlite3.connect(source.resolve().as_uri()+'?mode=ro', uri=True, timeout=1)) as db:
                meta = dict(db.execute('SELECT key,value FROM schema_metadata'))
            info['oracle'].append({'source': filename, 'imported_at': meta.get('imported_at'),
                                   'rows': meta.get('lot_count', meta.get('current_row_count'))})
        except (sqlite3.Error, OSError):
            info['alerts'].append(filename+'_UNAVAILABLE')
    return info


def midnight():
    return datetime.now(TZ).replace(hour=0, minute=0, second=0, microsecond=0)


class Store:
    def __init__(self,path):
        self.path=path
        fd=os.open(path,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
        os.close(fd)
        with self.connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path,timeout=2)) as db, db:
            db.row_factory=sqlite3.Row
            db.execute('PRAGMA foreign_keys=ON')
            yield db

    def rows(self,sql,args=()):
        with self.connect() as db:
            return [dict(r) for r in db.execute(sql,args)]

    def policy(self,uid):
        rows=self.rows('SELECT * FROM policies WHERE uid=?',(uid,))
        return rows[0] if rows else {}

    def set_policy(self,uid,email,locked,daily_requests,daily_tokens,admin,actor):
        with self.connect() as db:
            db.execute('INSERT OR REPLACE INTO policies VALUES(?,?,?,?,?,?)',
                       (uid,email,locked,daily_requests,daily_tokens,admin))
            db.execute('INSERT INTO changes VALUES(?,?,?,?,?)',(time.time(),actor,'policy',uid,
                json.dumps(dict(locked=locked,requests=daily_requests,tokens=daily_tokens,admin=admin))))

    def start(self,uid,email,department,mode,model,files):
        trace=Trace(self)
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            p=db.execute('SELECT * FROM policies WHERE uid=?',(uid,)).fetchone()
            if p:
                if p['locked']:
                    raise HTTPException(403,detail={'code':'ACCOUNT_LOCKED'})
                count,tokens=db.execute('SELECT COUNT(*),COALESCE(SUM(tokens),0) FROM requests WHERE uid=? AND started>=?',(uid,midnight().timestamp())).fetchone()
                if (p['daily_requests'] and count>=p['daily_requests']) or (p['daily_tokens'] and tokens>=p['daily_tokens']):
                    raise HTTPException(429,detail={'code':'DAILY_QUOTA'},headers={'Retry-After':str(max(1,int((midnight()+timedelta(days=1)).timestamp()-time.time())))})
            db.execute('INSERT INTO requests(id,uid,email,department,mode,model,started,status,files) VALUES(?,?,?,?,?,?,?,?,?)',
                       (trace.id,uid,email,department,mode,model,time.time(),'running',files))
        return trace

    def maintain(self):
        today=midnight()
        for file,field in [('mes.sqlite','lot_count'),('mes_wms.sqlite','current_row_count')]:
            source=self.path.parent/file
            if not source.is_file():
                continue
            try:
                with closing(sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True)) as db:
                    meta=dict(db.execute('SELECT key,value FROM schema_metadata'))
                if meta.get('imported_at'):
                    with self.connect() as db:
                        db.execute('INSERT OR IGNORE INTO snapshots VALUES(?,?,?)',(file,meta['imported_at'],meta.get(field)))
            except sqlite3.Error:
                log.warning('Snapshot metadata unavailable')
        with self.connect() as db:
            days=db.execute('SELECT retention FROM settings').fetchone()[0]
            cutoff=(today-timedelta(days=days)).timestamp()
            db.execute("UPDATE requests SET status='failed',error='INTERRUPTED',finished=? WHERE status='running' AND started<?",(time.time(),time.time()-3600))
            db.execute('DELETE FROM requests WHERE started<?',(cutoff,))
            db.execute('DELETE FROM changes WHERE at<?',(cutoff,))
            db.execute('DELETE FROM daily WHERE day<?',((today-timedelta(days=days)).date().isoformat(),))
            db.execute("""INSERT OR REPLACE INTO daily SELECT date(started,'unixepoch','+7 hours'),COUNT(*),
             COUNT(DISTINCT CASE WHEN uid!='000000' THEN uid END),SUM(status='failed'),SUM(tokens),SUM(tokens IS NULL OR incomplete)
             FROM requests WHERE started<? GROUP BY 1""",(today.timestamp(),))

    async def housekeeping(self):
        while True:
            try:
                await asyncio.to_thread(self.maintain)
            except sqlite3.Error:
                log.warning('Usage maintenance failed')
            await asyncio.sleep(1800)


class Trace:
    def __init__(self,store):
        self.store=store
        self.id=uuid.uuid4().hex
        self.start=time.monotonic()
        self.calls=[]
        self.tools=[]
        self.ttft=None
        self.web=False
        self.error=None

    def finish(self,status):
        complete=[c for c in self.calls if c['input'] is not None and c['output'] is not None]
        inp=sum(c['input'] for c in complete) if complete else None
        out=sum(c['output'] for c in complete) if complete else None
        fallback=any(c['fallback'] for c in self.calls) or None
        with self.store.connect() as db:
            db.execute('''UPDATE requests SET finished=?,status=?,ms=?,ttft_ms=?,web=?,input=?,output=?,tokens=?,
                error=?,llm_calls=?,tool_calls=?,fallback=?,incomplete=? WHERE id=?''',
                (time.time(),status,elapsed(self.start),self.ttft,self.web,inp,out,inp+out if complete else None,
                 self.error,len(self.calls),len(self.tools),fallback,len(complete)!=len(self.calls),self.id))
            db.executemany('INSERT INTO calls VALUES(?,?,?,?,?,?,?,?)',[(self.id,c['model'],c['actual'],c['ms'],c['input'],c['output'],c['status'],c['fallback']) for c in self.calls])
            db.executemany('INSERT INTO tools VALUES(?,?,?,?)',[(self.id,*t) for t in self.tools])


def elapsed(start):
    return round(1000*(time.monotonic()-start))


def tool(name,status,ms=None):
    trace=_current.get()
    if trace:
        trace.tools.append((name,status,ms))
        trace.web |= name=='web_search'


class Call:
    def __init__(self,model):
        self.row=dict(model=model,actual=None,input=None,output=None,ms=None,status='running',fallback=None)

    def response(self,part):
        usage=getattr(part,'usage',None)
        for field,key in [('prompt_tokens','input'),('completion_tokens','output')]:
            value=getattr(usage,field,None)
            if type(value) is int and 0<=value<10**9:
                self.row[key]=value
        model=getattr(part,'model',None)
        fallback=getattr(part,'fallback',None)
        if isinstance(fallback,bool):self.row['fallback']=fallback
        if isinstance(model,str) and re.fullmatch(r'[\w./:-]{1,100}',model):
            self.row['actual']=model


@asynccontextmanager
async def llm(model):
    call=Call(model)
    start=time.monotonic()
    trace=_current.get()
    if trace:
        trace.calls.append(call.row)
    try:
        yield call
        call.row['status']='success'
    except BaseException as exc:
        call.row['status']='cancelled' if isinstance(exc,(GeneratorExit,asyncio.CancelledError)) else 'failed'
        raise
    finally:
        call.row['ms']=elapsed(start)


async def observe(stream,trace):
    token=_current.set(trace)
    status='cancelled'
    try:
        async for chunk in stream:
            if chunk.startswith('data: '):
                event=json.loads(chunk[6:])
                kind=event.get('type')
                if kind=='token' and trace.ttft is None:
                    trace.ttft=elapsed(trace.start)
                elif kind=='error':
                    code=event.get('code')
                    trace.error=code if isinstance(code,str) and re.fullmatch('[A-Z0-9_]{1,64}',code) else 'STREAM_ERROR'
                    status='failed'
                elif kind=='done' and not trace.error:
                    status='success'
                elif kind=='meta' and 'web' in event:
                    trace.web=True
                elif kind=='model' and event.get('fallback') and trace.calls:
                    trace.calls[-1]['fallback']=True
                elif kind=='work_tools':
                    pending=list(trace.tools)
                    for item in event['items']:
                        name=item.get('name')
                        existing=next((row for row in pending if row[0]==name),None)
                        if existing:
                            pending.remove(existing)
                        elif isinstance(name,str) and re.fullmatch('[a-z_0-9]{1,64}',name):
                            tool(name,item['status'])
            yield chunk
    except Exception:
        status='failed'
        trace.error='STREAM_EXCEPTION'
        raise
    finally:
        with anyio.CancelScope(shield=True):
            try:
                await stream.aclose()
            finally:
                _current.reset(token)
                try:
                    await asyncio.to_thread(trace.finish,status)
                except sqlite3.Error:
                    log.warning('Could not finalize usage event')


async def tracked(request,body,mode,stream):
    admin=getattr(request.app.state,'admin',None)
    if admin is None:
        return stream
    trace=await asyncio.to_thread(admin.start,body.employee_id,mode,body.model_id,len(body.attachment_ids))
    return observe(stream,trace)
