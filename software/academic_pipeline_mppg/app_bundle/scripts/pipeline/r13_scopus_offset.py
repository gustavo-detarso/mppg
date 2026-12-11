"""Opt-in Scopus: bounded offset, exact Boolean partitions, private replay.
Transport uses native credentials and safe_http; no IA or paid-plan changes.
"""
from __future__ import annotations
import fcntl, json, os, re, sqlite3, stat, time
from contextlib import closing
from pathlib import Path
from urllib.parse import urlencode
from urllib.error import HTTPError
try:
    from .r13_openalex_cursor import canon, sha, private
except ImportError:
    from r13_openalex_cursor import canon, sha, private

URL='https://api.elsevier.com/content/search/scopus'
class Blocked(ValueError): pass

def settings(coverage):
    flag=coverage.get('scopus_offset_r13',False)
    if type(flag) is not bool:raise Blocked('SCOPUS_FLAG_INVALIDA')
    if not flag:return None
    if coverage.get('habilitada') is not True:raise Blocked('COBERTURA_OPT_IN_OBRIGATORIA')
    p=coverage.get('scopus_checkpoint_dir'); split=coverage.get('scopus_particionar_r13',False)
    if not isinstance(p,str) or not p.strip() or not Path(p).expanduser().is_absolute() or type(split) is not bool:raise Blocked('SCOPUS_CONFIG_INVALIDA')
    return {'dir':str(Path(p).expanduser()),'split':split}

# Split only a fully recognized conjunction of OR blocks and year comparisons.
# No arbitrary tail, nested negations or top-level OR are rewritten.
TERM=r'"[^"\\\r\n]+"'
BLOCK=r'TITLE-ABS-KEY\('+TERM+r'(?: OR '+TERM+r')*\)'
TAIL=r'(?: AND (?:'+BLOCK+r'|PUBYEAR [<>] \d{4}))*'
def partitions(expression,split):
    if not split:return [expression]
    if not re.fullmatch(BLOCK+TAIL,expression):raise Blocked('SCOPUS_PARTICAO_FORMA_NAO_SUPORTADA')
    first=re.match(BLOCK,expression); terms=first[0][14:-1].split(' OR ')
    # TITLE-ABS-KEY( is 14 characters. Validate exact reconstruction.
    if 'TITLE-ABS-KEY('+' OR '.join(terms)+')'!=first[0] or any(not re.fullmatch(TERM,t) for t in terms):raise Blocked('SCOPUS_PARTICAO_INVALIDA')
    return ['TITLE-ABS-KEY('+' OR '.join(terms[i:i+2])+')'+expression[first.end():] for i in range(0,len(terms),2)]

def effective_query(ns,query,cfg):
    q=(cfg.get('__mppg_variants__') or {}).get(query,{}).get('scopus',query)
    q=ns['_scopus_query_expression'](q)
    years=[]
    for k,op,delta in [('year_start','>',-1),('year_end','<',1)]:
        v=cfg.get(k)
        if v:
            if not re.fullmatch(r'\d{4}',str(v)):raise Blocked('ANO_INVALIDO')
            years.append(f'PUBYEAR {op} {int(v)+delta}')
    # Partitions receive native form; parentheses needed when adding filters to an arbitrary query.
    if years:
        extra=[x for x in years if not re.fullmatch(BLOCK+TAIL,q) or x not in q.split(' AND ')]
        if extra:
            q=(q if re.fullmatch(BLOCK+TAIL,q) else '('+q+')')+' AND '+' AND '.join(extra)
    return q

def uint(v):
    if type(v) is int and v>=0:return v
    if isinstance(v,str) and re.fullmatch(r'\d{1,20}',v):return int(v)
    raise Blocked('SCOPUS_CONTAGEM_INVALIDA')

def inspect(raw,offset,size):
    try:
        m=json.loads(raw)['search-results'];total=uint(m['opensearch:totalResults']);start=uint(m['opensearch:startIndex']);rows=m.get('entry',[])
        if total==0 and isinstance(rows,list) and len(rows)==1 and isinstance(rows[0],dict) and 'error' in rows[0]:rows=[]
        if start!=offset or not isinstance(rows,list) or len(rows)>size or any(not isinstance(r,dict) or 'error' in r for r in rows):raise ValueError()
        ids=[]
        for r in rows:
            eid=r.get('eid'); dc=r.get('dc:identifier')
            if eid is not None and (not isinstance(eid,str) or not re.fullmatch(r'2-s2\.0-\d+',eid)):raise ValueError()
            if dc is not None and (not isinstance(dc,str) or not re.fullmatch(r'SCOPUS_ID:\d+',dc)):raise ValueError()
            if eid and dc and eid[7:]!=dc[10:]:raise ValueError()
            ident=eid or ('2-s2.0-'+dc[10:] if dc else '')
            if not ident:raise ValueError()
            ids.append(ident)
        if len(ids)!=len(set(ids)):raise ValueError()
        return total,rows,ids
    except (ValueError,KeyError,TypeError,AttributeError):raise Blocked('SCOPUS_PAGINA_INVALIDA') from None

def replay(db,q,p,size):
    total=None;off=0;ids=set();rows=[];pages=0
    for n,start,raw,h in db.execute('SELECT n,off,raw,h FROM pages WHERE q=? AND p=? ORDER BY n',(q,p)):
        if n!=pages+1 or start!=off or sha(raw)!=h or total is not None and off==total:raise Blocked('SCOPUS_CHECKPOINT_CADEIA_INVALIDA')
        t,items,new=inspect(raw,off,size)
        if total is None:total=t
        if t!=total or ids.intersection(new) or off+len(items)>total or off+len(items)<total and len(items)!=size:raise Blocked('SCOPUS_PAGINACAO_DIVERGENTE')
        rows.extend((n,i,ident,r) for i,(ident,r) in enumerate(zip(new,items),1));ids.update(new);off+=len(items);pages=n
    return total,off,rows,pages

def private_file(p):
    fd=os.open(p,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW|os.O_NONBLOCK,0o600)
    s=os.fstat(fd)
    if not stat.S_ISREG(s.st_mode) or s.st_uid!=os.getuid() or s.st_mode&0o077:
        os.close(fd);raise Blocked('SCOPUS_CHECKPOINT_INSEGURO')
    return fd

def get_quota(headers):
    h={str(k).lower():v for k,v in headers.items()}
    try:
        remaining=uint(h['x-ratelimit-remaining']);limit=uint(h['x-ratelimit-limit']);reset=uint(h['x-ratelimit-reset'])
        if remaining>limit or limit==0 or reset<1:raise ValueError()
        return {'remaining':remaining,'limit':limit,'reset':reset}
    except (KeyError,ValueError,TypeError):return None

def quota_guard(db):
    state=db.execute("SELECT v FROM global_state WHERE k='quota'").fetchone()
    if state:
        v=json.loads(state[0])
        if v is None:raise Blocked('SCOPUS_COTA_NAO_COMPROVADA')
        if v['remaining']==0 and time.time()<v['reset']:raise Blocked('SCOPUS_COTA_ESGOTADA')
    state=db.execute("SELECT v FROM global_state WHERE k='pause'").fetchone()
    if state and time.time()<float(state[0]):raise Blocked('SCOPUS_PAUSA_SERVIDOR')

def run(ns,query,cfg,limits,opts):
    cap=limits['limite_por_consulta'];size=min(25,limits['tamanho_pagina'],cap);max_pages=limits['max_paginas']
    effective=effective_query(ns,query,cfg);children=partitions(effective,opts['split']);identity=canon({'version':1,'children':children,'size':size});q=sha(identity.encode())
    d=Path(opts['dir']);d.mkdir(mode=0o700,parents=True,exist_ok=True);private(d)
    path=d/'scopus.sqlite3'
    with os.fdopen(private_file(d/'lock'),'r+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);os.close(private_file(path))
        with closing(sqlite3.connect(path)) as db:
            db.execute('PRAGMA journal_mode=DELETE')
            if db.execute('PRAGMA integrity_check').fetchone()!=('ok',):raise Blocked('SCOPUS_CHECKPOINT_CORROMPIDO')
            db.executescript('CREATE TABLE IF NOT EXISTS plans(q TEXT PRIMARY KEY,identity TEXT NOT NULL);CREATE TABLE IF NOT EXISTS pages(q TEXT,p INTEGER,n INTEGER,off INTEGER,raw BLOB,h TEXT,PRIMARY KEY(q,p,n));CREATE TABLE IF NOT EXISTS global_state(k TEXT PRIMARY KEY,v TEXT);')
            old=db.execute('SELECT identity FROM plans WHERE q=?',(q,)).fetchone()
            if old is None:
                if db.execute('SELECT count(*) FROM pages WHERE q=?',(q,)).fetchone()[0]:raise Blocked('SCOPUS_CHECKPOINT_SEM_IDENTIDADE')
                with db:db.execute('INSERT INTO plans VALUES (?,?)',(q,identity))
            elif old!=(identity,):raise Blocked('SCOPUS_CHECKPOINT_IDENTIDADE_DIVERGENTE')
            if any(not 0<=p<len(children) for p, in db.execute('SELECT DISTINCT p FROM pages WHERE q=?',(q,))):raise Blocked('SCOPUS_CHECKPOINT_PARTICAO_INVALIDA')
            material=[replay(db,q,p,size) for p in range(len(children))];nrows=sum(x[1] for x in material);initial=sum(x[3] for x in material);attempts=0;warning=''
            if nrows>cap:raise Blocked('SCOPUS_LIMITE_MENOR_QUE_CHECKPOINT')
            for p,child in enumerate(children):
                while True:
                    total,off,rows,pages=material[p]
                    if total is not None and off==total:break
                    if attempts>=max_pages or nrows+size>cap or off+size>5000:
                        warning='SCOPUS_LIMITE_OPERACIONAL_PENDENTE';break
                    try:
                        quota_guard(db)
                        key=ns['_first_env']('SCOPUS_API_KEY','ELSEVIER_API_KEY');token=ns['_first_env']('SCOPUS_INSTTOKEN','ELSEVIER_INSTTOKEN')
                        if not key:raise Blocked('SCOPUS_CREDENCIAL_AUSENTE')
                        headers={'X-ELS-APIKey':key,'Accept':'application/json'}
                        if token:headers['X-ELS-Insttoken']=token
                        params={'query':child,'count':size,'start':off,'httpAccept':'application/json'}
                        time.sleep(1.1);attempts+=1
                        raw,h,_=ns['safe_http'].get(URL+'?'+urlencode(params),headers=headers,timeout=40,max_redirects=0)
                        if any(secret and secret.encode() in raw for secret in (key,token)):raise Blocked('SCOPUS_CREDENCIAL_NA_RESPOSTA')
                        quota=get_quota(h)
                        with db:db.execute("INSERT OR REPLACE INTO global_state VALUES ('quota',?)",(canon(quota),))
                        with db:
                            db.execute('INSERT INTO pages VALUES (?,?,?,?,?,?)',(q,p,pages+1,off,raw,sha(raw)))
                            candidate=replay(db,q,p,size)
                        material[p]=candidate;nrows+=candidate[1]-off
                        if quota is None:warning='SCOPUS_COTA_NAO_COMPROVADA';break
                        if quota['remaining']==0 and any(x[0] is None or x[1]!=x[0] for x in material):warning='SCOPUS_COTA_ESGOTADA';break
                    except HTTPError as e:
                        warning='HTTP_'+str(e.code);h=e.headers or {};quota=get_quota(h)
                        # Do not auto-retry. Persist a conservative cooldown on 429 / Retry-After.
                        delay=h.get('Retry-After','')
                        if e.code==429 or delay:
                            until=max(time.time()+max(60,int(delay) if str(delay).isdigit() else 3600),quota['reset'] if quota and quota['remaining']==0 else 0)
                            with db:db.execute("INSERT OR REPLACE INTO global_state VALUES ('pause',?)",(str(until),))
                        e.close();break
                    except Blocked as e:warning=str(e);break
                    except Exception:warning='SCOPUS_FALHA_TRANSPORTE_OU_RESPOSTA';break
                if warning:break
            if warning and not nrows and warning!='SCOPUS_LIMITE_OPERACIONAL_PENDENTE' and not all(x[0]==0 for x in material):raise ns['ProviderUnavailableError']('scopus',warning)
            records=[];ids=set();parts=[]
            for p,(total,off,rows,pages) in enumerate(material):
                parts.append({'particao':p+1,'consulta':children[p],'total':total,'recuperados':off,'paginas':pages,'conciliada':total is not None and off==total})
                for n,i,ident,r in rows:
                    ids.add(ident)
                    item=ns['_record']('scopus',ident,title=r.get('dc:title'),authors=r.get('dc:creator'),year=str(r.get('prism:coverDate') or '')[:4],venue=r.get('prism:publicationName'),doi=r.get('prism:doi'),url=r.get('prism:url'),abstract=r.get('dc:description'),citations=r.get('citedby-count'),kind=r.get('subtypeDescription'))
                    item=ns['_preserve_source']({**cfg,'__mppg_rsl_origem__':True},item,r);records.append({**item,'particao_busca':p+1,'consulta_particao':children[p],'pagina_busca':n,'posicao_pagina_busca':i})
            complete=all(x['conciliada'] for x in parts) and not warning
            pages=sum(x[3] for x in material)
            return records,{'provider':'scopus','url':URL,'retrieved':len(records),'error':warning,'query_original':query,'query_effective':effective,'source_total_available':len(ids) if complete else None,'ids_distintos':len(ids),'pages_fetched':pages,'pages_new':pages-initial,'http_attempts':attempts,'cap_per_query':cap,'page_size':size,'coverage_exhausted':complete,'coverage_truncated':not complete,'coverage_warnings':[warning or 'SCOPUS_PAGINACAO_PENDENTE'] if not complete else [],'particoes_r13':parts,'checkpoint_id':q,'occurrences_received':len(records),'ocorrencias_recebidas':len(records),'ocorrencias_sem_identidade':0}
