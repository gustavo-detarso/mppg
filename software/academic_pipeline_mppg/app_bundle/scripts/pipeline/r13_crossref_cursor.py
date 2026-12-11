"""Opt-in public Crossref cursor search with private, auditable checkpoints."""
from __future__ import annotations
import fcntl,json,os,re,sqlite3,time
from contextlib import closing
from pathlib import Path
from urllib.parse import urlencode,quote
from urllib.error import HTTPError
from email.utils import parsedate_to_datetime
try:
    from .r13_openalex_cursor import canon,sha,private
    from .r13_scopus_offset import private_file
except ImportError:
    from r13_openalex_cursor import canon,sha,private
    from r13_scopus_offset import private_file
BASE='https://api.crossref.org/works'
SELECT='DOI,title,author,published-print,published-online,issued,container-title,abstract,type,URL'
class Blocked(ValueError):pass

def settings(c):
    flag=c.get('crossref_cursor_r13',False)
    if type(flag) is not bool:raise Blocked('CROSSREF_FLAG_INVALIDA')
    if not flag:return None
    p=c.get('crossref_checkpoint_dir');field=c.get('crossref_query_field','bibliographic')
    if c.get('habilitada') is not True or not isinstance(p,str) or not p.strip() or not Path(p).expanduser().is_absolute() or field not in ('bibliographic','title'):raise Blocked('CROSSREF_CONFIG_INVALIDA')
    return {'dir':str(Path(p).expanduser()),'field':field}

def plan(query,cfg,size,field):
    q=(cfg.get('__mppg_variants__') or {}).get(query,{}).get('crossref',query)
    if not isinstance(q,str) or not q.strip() or field not in ('bibliographic','title'):raise Blocked('CROSSREF_CONSULTA_INVALIDA')
    p={'query.'+field:q,'rows':size,'select':SELECT};f=[]
    for key,label,suffix in [('year_start','from-pub-date','01-01'),('year_end','until-pub-date','12-31')]:
        v=cfg.get(key)
        if v:
            if not re.fullmatch(r'\d{4}',str(v)):raise Blocked('CROSSREF_ANO_INVALIDO')
            f.append(f'{label}:{v}-{suffix}')
    if cfg.get('year_start') and cfg.get('year_end') and int(cfg['year_start'])>int(cfg['year_end']):raise Blocked('CROSSREF_ANO_INVALIDO')
    if f:p['filter']=','.join(f)
    return p

def inspect(raw):
    try:
        x=json.loads(raw);m=x['message'];t=m['total-results'];items=m['items'];cur=m.get('next-cursor')
        if x.get('status')!='ok' or x.get('message-type')!='work-list' or type(t) is not int or t<0 or not isinstance(items,list) or (cur is not None and (not isinstance(cur,str) or not cur or len(cur)>10000)):raise ValueError()
        ids=[]
        for item in items:
            doi=item['DOI']
            if not isinstance(doi,str) or not re.fullmatch(r'10\.\d{4,}/\S+',doi.strip(),re.I):raise ValueError()
            ids.append(doi.strip().lower())
        if len(set(ids))!=len(ids):raise ValueError()
        return t,items,ids,cur
    except (ValueError,KeyError,TypeError,AttributeError):raise Blocked('CROSSREF_PAGINA_INVALIDA') from None

def replay(db,q,size):
    total=None;cursor='*';rows=[];ids=set();pages=0;at=None;terminal='PENDENTE'
    for n,c,raw,h,ts in db.execute('SELECT n,cursor,raw,h,at FROM pages WHERE q=? ORDER BY n',(q,)):
        if n!=pages+1 or cursor is None or c!=cursor or sha(raw)!=h or not isinstance(ts,(int,float)) or (at is not None and ts<at):raise Blocked('CROSSREF_CHECKPOINT_CADEIA_INVALIDA')
        t,items,new,cur=inspect(raw)
        if total is None:total=t
        if t!=total or ids.intersection(new) or len(items)>size or len(ids)+len(new)>total:raise Blocked('CROSSREF_PAGINACAO_DIVERGENTE')
        rows.extend((n,i,r) for i,r in enumerate(items,1));ids.update(new);pages=n;at=ts
        # Crossref may reuse cursor tokens. Identity progress, not token novelty, is the guard.
        if len(items)<size or cur is None:
            if len(ids)!=total:raise Blocked('CROSSREF_TERMINO_CONTAGEM_DIVERGENTE')
            cursor=None;terminal='TERMINO_PAGINA_CURTA' if len(items)<size else 'TERMINO_SEM_CURSOR_CONTAGEM_EXATA'
        else:cursor=cur
    return total,cursor,rows,pages,at,terminal

def record(ns,cfg,n,i,item):
    titles=item.get('title') or [];venues=item.get('container-title') or []
    dates=(item.get('published-print') or item.get('published-online') or item.get('issued') or {}).get('date-parts') or []
    year=dates[0][0] if dates and isinstance(dates[0],list) and dates[0] else ''
    doi=item['DOI'].strip().lower()
    authors=[]
    for a in item.get('author') or []:
        if not isinstance(a,dict):raise Blocked('CROSSREF_METADADOS_INVALIDOS')
        name=' '.join(str(a.get(k) or '').strip() for k in ('given','family')).strip() or str(a.get('name') or '').strip()
        if name:authors.append(name)
    r=ns['_record']('crossref',doi,title=titles[0] if titles else '',authors=authors,year=year,venue=venues[0] if venues else '',doi=doi,url=item.get('URL'),abstract=item.get('abstract'),kind=item.get('type'))
    return {**ns['_preserve_source']({**cfg,'__mppg_rsl_origem__':True},r,item,formato='crossref_json_r13'),'pagina_busca':n,'posicao_pagina_busca':i}

def retry_delay(value):
    try:return max(60,int(value))
    except (ValueError,TypeError):
        try:return max(60,parsedate_to_datetime(value).timestamp()-time.time())
        except (ValueError,TypeError,OverflowError,AttributeError):return 3600

def run(ns,query,cfg,limits,opts):
    cap=limits['limite_por_consulta'];size=min(100,limits['tamanho_pagina'],cap);max_pages=limits['max_paginas'];field=opts['field'];p=plan(query,cfg,size,field)
    identity=canon({'version':1,'params':p});q=sha(identity.encode())
    d=Path(opts['dir']);d.mkdir(mode=0o700,parents=True,exist_ok=True);private(d)
    with os.fdopen(private_file(d/'lock'),'r+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);path=d/'crossref.sqlite3';os.close(private_file(path))
        with closing(sqlite3.connect(path)) as db:
            db.execute('PRAGMA journal_mode=DELETE')
            if db.execute('PRAGMA integrity_check').fetchone()!=('ok',):raise Blocked('CROSSREF_CHECKPOINT_CORROMPIDO')
            db.executescript('CREATE TABLE IF NOT EXISTS plans(q TEXT PRIMARY KEY,identity TEXT NOT NULL);CREATE TABLE IF NOT EXISTS pages(q TEXT,n INTEGER,cursor TEXT,raw BLOB,h TEXT,at REAL,PRIMARY KEY(q,n));CREATE TABLE IF NOT EXISTS global_state(k TEXT PRIMARY KEY,v TEXT);')
            old=db.execute('SELECT identity FROM plans WHERE q=?',(q,)).fetchone()
            if old is None:
                if db.execute('SELECT count(*) FROM pages WHERE q=?',(q,)).fetchone()[0]:raise Blocked('CROSSREF_CHECKPOINT_SEM_IDENTIDADE')
                with db:db.execute('INSERT INTO plans VALUES (?,?)',(q,identity))
            elif old!=(identity,):raise Blocked('CROSSREF_CHECKPOINT_IDENTIDADE_DIVERGENTE')
            total,cursor,rows,pages,at,terminal=replay(db,q,size);initial=pages;attempts=0;warning=''
            if len(rows)>cap:raise Blocked('CROSSREF_LIMITE_MENOR_QUE_CHECKPOINT')
            while cursor is not None:
                if attempts>=max_pages or (total is not None and len(rows)+min(size,total-len(rows))>cap):warning='CROSSREF_LIMITE_OPERACIONAL_PENDENTE';break
                # Cursor expiry is not resumable indefinitely. No silent restart or re-query.
                if at is not None and time.time()-at>=290:warning='CROSSREF_CURSOR_EXPIRADO_PARTICIONAR_OU_REINICIAR_AUTORIZADO';break
                params={**p,'cursor':cursor};email=(cfg.get('emails') or {}).get('crossref','')
                if email:params['mailto']=email
                try:
                    pause=db.execute("SELECT v FROM global_state WHERE k='pause'").fetchone()
                    if pause and time.time()<float(pause[0]):raise Blocked('CROSSREF_PAUSA_SERVIDOR')
                    time.sleep(1.1);attempts+=1
                    raw,_,_=ns['safe_http'].get(BASE+'?'+urlencode(params),headers={'Accept':'application/json','User-Agent':'AcademicPipelineMPPG/1.0'},timeout=60,max_redirects=0)
                    if email and (email.encode() in raw or quote(email,safe='').encode() in raw):raise Blocked('CROSSREF_EMAIL_NA_RESPOSTA')
                    with db:
                        db.execute('INSERT INTO pages VALUES (?,?,?,?,?,?)',(q,pages+1,cursor,raw,sha(raw),time.time()))
                        candidate=replay(db,q,size)
                        if len(candidate[2])>cap:raise Blocked('CROSSREF_LIMITE_OPERACIONAL_PENDENTE')
                        for n,i,item in candidate[2][len(rows):]:record(ns,cfg,n,i,item)
                    total,cursor,rows,pages,at,terminal=candidate
                except HTTPError as e:
                    warning='HTTP_'+str(e.code);delay=(e.headers or {}).get('Retry-After','')
                    if e.code in (403,429) or e.code>=500 or delay:
                        with db:db.execute("INSERT OR REPLACE INTO global_state VALUES ('pause',?)",(str(time.time()+retry_delay(delay)),))
                    e.close();break
                except Blocked as e:warning=str(e);break
                except Exception:warning='CROSSREF_FALHA_TRANSPORTE_OU_RESPOSTA';break
            if warning and total is None:raise ns['ProviderUnavailableError']('crossref',warning)
            complete=cursor is None and total==len(rows) and not warning
            records=[record(ns,cfg,n,i,item) for n,i,item in rows]
            return records,{'provider':'crossref','url':BASE,'retrieved':len(records),'error':warning,'query_original':query,'query_effective':p['query.'+field],'query_field':field,'source_total_available':total,'ids_distintos':len(rows),'pages_fetched':pages,'pages_new':pages-initial,'http_attempts':attempts,'cap_per_query':cap,'page_size':size,'coverage_exhausted':complete,'coverage_truncated':not complete,'coverage_warnings':[warning or 'CROSSREF_PAGINACAO_PENDENTE'] if not complete else [],'terminal_r13':terminal,'checkpoint_id':q,'occurrences_received':len(records),'ocorrencias_recebidas':len(records),'ocorrencias_sem_identidade':0}
