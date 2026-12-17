"""Session-protected staff analytics and owner-only account policies."""
from __future__ import annotations

import csv
from datetime import date, datetime, timedelta
import io
import json
import math
import re
import time

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from src.api import work_mms
from src.api.admin_usage import Store, TZ, midnight, system_info
from src.api.principal import current_principal, GUEST_ID


class Policy(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    email:str=Field(min_length=3,max_length=254)
    locked:bool
    admin:bool
    daily_requests:int=Field(ge=0,le=1000000)
    daily_tokens:int=Field(ge=0,le=10**10)


class Retention(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    days:int=Field(ge=7,le=365)


def filters(start:date|None=None,end:date|None=None,search:str=Query('',max_length=100),
            mode:str=Query('',pattern='^(chat|work)?$'),status:str=Query('',pattern='^(success|running|failed|cancelled)?$'),
            department:str=Query('',max_length=120),uid:str=Query('',max_length=32)):
    last=end or midnight().date()
    first=start or last-timedelta(days=6)
    if first>last or (last-first).days>365 or not 2000<=first.year<=last.year<=2100:
        raise HTTPException(422,'Invalid date range')
    parts=['r.started>=?', 'r.started<?']
    values=[datetime.combine(x,datetime.min.time(),tzinfo=TZ).timestamp() for x in (first,last+timedelta(days=1))]
    if search.strip():
        parts.append('(instr(lower(r.email),?) OR instr(r.uid,?) OR instr(lower(r.department),?))')
        values.extend([search.strip().casefold()]*3)
    for col,value in [('mode',mode),('status',status),('department',department),('uid',uid)]:
        if value:
            parts.append(f'r.{col}=?')
            values.append(value)
    return ' AND '.join(parts),values


def safe_cell(value):
    if isinstance(value,str) and value.lstrip().startswith(('=','+','-','@')):
        return "'"+value
    return value


class Console:
    def __init__(self,db,owner,directory,passwords,sessions,origins):
        self.db,self.owner,self.directory,self.passwords,self.sessions=db,owner.strip().casefold(),directory,passwords,sessions
        self.origins={s.strip().rstrip('/') for s in origins.split(',') if s.strip()}

    def snapshots(self):
        with self.db.connect() as db:
            return [dict(r) for r in db.execute('SELECT * FROM snapshots ORDER BY imported_at DESC LIMIT 30')]

    def mms_status(self):
        if not work_mms.configured():
            return None
        try:
            client=work_mms._client()
            try:
                return str(client.get_anchor().as_of_date)
            finally:
                client.s.close()
        except Exception:
            return 'unavailable'

    def locked(self,uid):
        return bool(self.db.policy(uid).get('locked'))

    def identity(self,uid):
        email=self.passwords.email_for_employee(uid)
        record=self.directory.lookup_by_email(email) if email else None
        if not record or record['id']!=uid or uid==GUEST_ID:
            raise HTTPException(401,'Invalid session')
        return email.strip().casefold(),record

    def role(self,uid):
        email,_=self.identity(uid)
        p=self.db.policy(uid)
        if p.get('locked') or self.passwords.status(email,uid)!='active':
            return None
        if email==self.owner:
            return 'owner'
        return 'admin' if p.get('admin') and p['email']==email else None

    def start(self,uid,mode,model,files):
        principal=current_principal()
        if uid==GUEST_ID:
            return self.db.start(GUEST_ID,'Guest','',mode,model,files)
        if not principal or principal!=uid:
            raise HTTPException(401,'Invalid session')
        email,record=self.identity(principal)
        return self.db.start(principal,email,record.get('department',''),mode,model,files)

    def router(self):
        def require(request:Request,response:Response):
            response.headers['Cache-Control']='no-store'
            raw=request.cookies.get('__Host-employee_session') or request.cookies.get('employee_session_dev','')
            def valid(uid):
                return self.role(uid) is not None
            session=self.sessions.get(raw,revalidate=lambda uid:bool(uid))
            if not session:
                raise HTTPException(401,'Authentication required')
            uid=session.employee_id
            role=self.role(uid)
            if not role:
                raise HTTPException(403,'Admin required')
            if request.method!='GET' and (role!='owner' or request.headers.get('origin','') not in self.origins
                    or not self.sessions.validate_csrf(raw,request.headers.get('x-csrf-token',''),revalidate=valid)):
                raise HTTPException(403,'Owner and CSRF required')
            request.state.admin_id=uid
            request.state.admin_role=role
        router=APIRouter(prefix='/admin/api',dependencies=[Depends(require)],include_in_schema=False)
        db=self.db

        @router.get('/me')
        def me(request:Request):
            return {'role':request.state.admin_role}

        @router.get('/overview')
        def overview(f=Depends(filters)):
            where,args=f
            base=' FROM requests r WHERE '+where
            data=db.rows('''SELECT COUNT(*) requests, COUNT(DISTINCT CASE WHEN uid!='000000' THEN uid END) users,
              COALESCE(SUM(status='failed'),0) failed, SUM(status='success') success, SUM(status='cancelled') cancelled,
              SUM(tokens) tokens,SUM(input) input,SUM(output) output,SUM(tokens IS NULL OR incomplete) unknown,
              SUM(llm_calls) llm_calls,SUM(tool_calls) tool_calls,ROUND(AVG(ms)) avg_ms,ROUND(AVG(ttft_ms)) ttft,
              SUM(fallback=1) fallback, SUM(mode='work') work,SUM(mode='chat') chat'''+base,args)[0]
            samples=db.rows('SELECT ms'+base+' AND ms IS NOT NULL ORDER BY ms',args)
            data['p95']=samples[math.ceil(.95*len(samples))-1]['ms'] if samples else None
            data['series']=db.rows("SELECT date(started,'unixepoch','+7 hours') day,COUNT(*) requests,SUM(tokens) tokens,SUM(status='failed') failed,SUM(mode='work') work"+base+' GROUP BY 1 ORDER BY 1',args)
            data['hours']=db.rows("SELECT strftime('%H',started,'unixepoch','+7 hours') hour,COUNT(*) requests"+base+' GROUP BY 1 ORDER BY 1',args)
            data['departments']=db.rows('SELECT department,COUNT(*) requests,SUM(tokens) tokens'+base+' GROUP BY department ORDER BY requests DESC',args)
            data['alerts']=[]
            if data['requests'] and data['failed']/data['requests']>=.05:
                data['alerts'].append('ERROR_RATE_5_PERCENT')
            if data['p95'] and data['p95']>30000:
                data['alerts'].append('P95_OVER_30S')
            return data

        @router.get('/users')
        def users(f=Depends(filters),sort:str=Query('requests',pattern='^(requests|tokens|avg_ms|last_active)$')):
            where,args=f
            return {'items':db.rows('''SELECT uid,email,department,COUNT(*) requests,SUM(mode='chat') chat,SUM(mode='work') work,
             SUM(tokens) tokens,SUM(input) input,SUM(output) output,SUM(incomplete OR tokens IS NULL) unknown,
             SUM(status='failed') failed,ROUND(AVG(ms)) avg_ms,MAX(started) last_active FROM requests r WHERE '''+where+
             ' GROUP BY uid,email,department ORDER BY '+sort+' DESC LIMIT 1000',args)}

        @router.get('/requests')
        def requests(f=Depends(filters),page:int=Query(1,ge=1,le=100000)):
            where,args=f
            rows=db.rows('SELECT * FROM requests r WHERE '+where+' ORDER BY started DESC LIMIT 51 OFFSET ?',(*args,50*(page-1)))
            return {'items':rows[:50],'more':len(rows)>50}

        @router.get('/requests/{rid}')
        def detail(rid:str):
            rows=db.rows('SELECT * FROM requests WHERE id=?',(rid,))
            if not rows:
                raise HTTPException(404,'Unknown request')
            return dict(rows[0],calls=db.rows('SELECT * FROM calls WHERE request_id=?',(rid,)),
                        tools=db.rows('SELECT * FROM tools WHERE request_id=?',(rid,)))

        @router.get('/sessions')
        def sessions():
            return {'items':[dict(uid=uid,email=self.passwords.email_for_employee(uid),sessions=n,expires_at=end)
                             for uid,n,end in self.sessions.active_counts()]}

        @router.get('/live')
        def live():
            now=time.time()
            return {'items':db.rows("SELECT id,email,mode,model,started FROM requests WHERE status='running' ORDER BY started DESC LIMIT 200"),
                    'active':db.rows("SELECT COUNT(DISTINCT uid) n FROM requests WHERE uid!='000000' AND (started>? OR status='running')",(now-300,))[0]['n'],
                    'bursts':db.rows('SELECT email,COUNT(*) requests FROM requests WHERE started>? GROUP BY email HAVING COUNT(*)>=20',(now-60,))}

        @router.get('/models')
        def models(f=Depends(filters)):
            where,args=f
            return {'items':db.rows('''SELECT c.model,c.actual,COUNT(*) calls,SUM(c.input) input,SUM(c.output) output,
              SUM(c.input+c.output) tokens, SUM(c.input IS NULL OR c.output IS NULL) unknown, ROUND(AVG(c.ms)) avg_ms,
              SUM(c.status='failed') failed,SUM(c.fallback=1) fallback FROM calls c JOIN requests r ON r.id=c.request_id
              WHERE '''+where+' GROUP BY c.model,c.actual ORDER BY calls DESC',args)}

        @router.get('/tools')
        def tools(f=Depends(filters)):
            where,args=f
            return {'items':db.rows('''SELECT t.name,t.status,COUNT(*) calls,ROUND(AVG(t.ms)) avg_ms FROM tools t
                JOIN requests r ON r.id=t.request_id WHERE '''+where+' GROUP BY t.name,t.status ORDER BY calls DESC',args)}

        @router.get('/export')
        def export(f=Depends(filters)):
            where,args=f
            rows=db.rows('''SELECT email,department,mode,model,datetime(started,'unixepoch','+7 hours') started_vn,
                status,ms,ttft_ms,input,output,tokens,incomplete,llm_calls,tool_calls,error FROM requests r WHERE '''+where+' ORDER BY started DESC LIMIT 50001',args)
            if len(rows)>50000:
                raise HTTPException(413,'Select a shorter period')
            out=io.StringIO()
            writer=csv.writer(out)
            if rows:
                writer.writerow(rows[0].keys())
            writer.writerows([safe_cell(v) for v in r.values()] for r in rows)
            return Response('﻿'+out.getvalue(),media_type='text/csv',headers={'Cache-Control':'no-store','Content-Disposition':'attachment; filename=meibook-usage.csv'})

        @router.get('/settings')
        def settings():
            return {'policies':db.rows('SELECT * FROM policies ORDER BY email'), 'days':db.rows('SELECT retention FROM settings')[0]['retention'],
                    'changes':db.rows('SELECT * FROM changes ORDER BY at DESC LIMIT 50')}

        @router.post('/policy')
        def policy(payload:Policy,request:Request):
            email=payload.email.strip().casefold()
            person=self.directory.lookup_by_email(email)
            if not person or email==self.owner or person['id'] in (GUEST_ID,request.state.admin_id) or (payload.admin and payload.locked):
                raise HTTPException(400,'Invalid policy target')
            uid=person['id']
            if payload.admin and self.passwords.status(email,uid)!='active':
                raise HTTPException(400,'Active account required')
            db.set_policy(uid,email,payload.locked,payload.daily_requests,payload.daily_tokens,payload.admin,request.state.admin_id)
            if payload.locked or payload.admin:
                self.sessions.revoke_for_employee(uid)
            return {'saved':True}

        @router.post('/retention')
        def retention(payload:Retention,request:Request):
            with db.connect() as conn:
                conn.execute('UPDATE settings SET retention=?',(payload.days,))
                conn.execute('INSERT INTO changes VALUES(?,?,?,?)',(time.time(),request.state.admin_id,'retention','',str(payload.days)))
            return {'saved':True}

        @router.get('/reports')
        def reports():
            return {'items':db.rows('SELECT * FROM daily ORDER BY day DESC LIMIT 365')}

        @router.get('/health')
        def health():
            info=system_info(db.path)
            info['history']=self.snapshots()
            info['mms']=self.mms_status()
            if info['mms'] in (None,'unavailable') and work_mms.configured():
                info['alerts'].append('MMS_UNAVAILABLE')
            return info
        return router


def load(auth_path,directory,passwords,sessions,origins):
    path=auth_path.with_name('admin_owner.json')
    if not path.is_file():
        return None
    owner=json.loads(path.read_text())['owner'].strip().casefold()
    if not re.fullmatch(r'[^@\s]+@meiko\.vn',owner):
        raise ValueError('Invalid console owner')
    return Console(Store(auth_path.with_name('admin_analytics.sqlite')),owner,directory,passwords,sessions,origins)
