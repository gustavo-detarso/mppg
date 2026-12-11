"""Opt-in native OpenAlex cursor, free allowance only, private checkpoint.
No automatic account creation. No credential or cursor in audit logs.
"""
from __future__ import annotations
import fcntl, hashlib, json, os, re, sqlite3, stat, time
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlencode
from urllib.error import HTTPError

API = 'https://api.openalex.org'
MARKER = 'MPPG_R13_OPENALEX_CURSOR_V1'
class Blocked(ValueError): pass

def sha(b): return hashlib.sha256(b).hexdigest()
def canon(x): return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)

def quota(x):
    try:
        v=x['rate_limit']; budget, remaining, prepaid=(Decimal(str(v[k])) for k in ('daily_budget_usd','daily_remaining_usd','prepaid_balance_usd'))
        cost=Decimal(str(v['endpoint_costs_usd']['search']))
        if not all(n.is_finite() for n in (budget,remaining,prepaid,cost)): raise ValueError()
        if not (0<budget<=1 and 0<=remaining<=budget and prepaid==0 and 0<cost<=Decimal('0.01') and remaining>=cost): raise ValueError()
    except (ValueError,TypeError,KeyError,ArithmeticError): raise Blocked('COTA_GRATUITA_NAO_COMPROVADA') from None


def settings(coverage, base):
    mode=coverage.get('openalex_cursor_r13',False)
    if type(mode) is not bool: raise Blocked('OPENALEX_CURSOR_FLAG_INVALIDA')
    if not mode: return None
    if coverage.get('habilitada') is not True: raise Blocked('COBERTURA_OPT_IN_OBRIGATORIA')
    p=coverage.get('openalex_checkpoint_dir'); env=coverage.get('openalex_env_path')
    if not isinstance(p,str) or not p.strip() or not isinstance(env,str) or not env.strip(): raise Blocked('CAMINHOS_PRIVADOS_OBRIGATORIOS')
    # Require explicit absolute paths to avoid ambiguity between repo/software.
    paths=[Path(x).expanduser() for x in (p,env)]
    if not all(x.is_absolute() for x in paths): raise Blocked('CAMINHOS_ABSOLUTOS_OBRIGATORIOS')
    if paths[0]==paths[1] or paths[1].is_relative_to(paths[0]): raise Blocked('CAMINHOS_SOBREPOSTOS')
    return {'dir':str(paths[0]),'env':str(paths[1])}


def key_from_env(path):
    try:
        from dotenv.parser import parse_stream
        fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
        with os.fdopen(fd,'r',encoding='utf8') as f:
            s=os.fstat(f.fileno())
            if not stat.S_ISREG(s.st_mode) or s.st_uid!=os.getuid() or s.st_mode&0o077: raise Blocked('DOTENV_INSEGURO')
            vals={}
            for e in parse_stream(f):
                if e.error: raise Blocked('DOTENV_SINTAXE_INVALIDA')
                if e.key not in ('OPENALEX_API_KEY','OPENALEX_EMAIL'): continue
                if e.key in vals: raise Blocked('DOTENV_DUPLICADO')
                vals[e.key]=e.value
        key=vals.get('OPENALEX_API_KEY')
        if not isinstance(key,str) or not re.fullmatch(r'[A-Za-z0-9_.~-]{8,512}',key.strip()): raise Blocked('CHAVE_OPENALEX_AUSENTE_OU_INVALIDA')
        return key.strip()
    except Blocked: raise
    except Exception: raise Blocked('DOTENV_INDISPONIVEL') from None


def private(path):
    s=path.lstat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid!=os.getuid() or s.st_mode&0o077: raise Blocked('CHECKPOINT_DIRETORIO_INSEGURO')


def plan(query,cfg,size):
    p={'search':query,'per-page':size}
    f=[]
    for k,label,tail in [('year_start','from_publication_date','01-01'),('year_end','to_publication_date','12-31')]:
        year=cfg.get(k)
        if year:
            if not re.fullmatch(r'\d{4}',str(year)): raise Blocked('ANO_INVALIDO')
            f.append(f'{label}:{year}-{tail}')
    if f:p['filter']=','.join(f)
    return p


def inspect_page(raw):
    try:
        x=json.loads(raw); m=x['meta']; rows=x['results']; n=m['count']; cur=m['next_cursor']
        if type(n) is not int or n<0 or not isinstance(rows,list) or (cur is not None and (not isinstance(cur,str) or not cur or len(cur)>10000)) or m.get('timed_out') is True: raise ValueError()
        ids=[r['id'] for r in rows]
        if any(not isinstance(i,str) or not re.fullmatch(r'https://openalex\.org/W[0-9]+',i) for i in ids) or len(set(ids))!=len(ids): raise ValueError()
        return n,cur,rows,ids
    except (ValueError,TypeError,KeyError,AttributeError): raise Blocked('PAGINA_INVALIDA') from None


def replay(db,ident,size):
    total=None; cur='*'; ids=set(); used=set(); rows=[]; pages=0; terminal='PENDENTE'
    for n,c,raw,h in db.execute('SELECT n,cursor,raw,sha FROM pages ORDER BY n'):
        if n!=pages+1 or c!=cur or c is None or c in used or sha(raw)!=h: raise Blocked('CHECKPOINT_CADEIA_INVALIDA')
        used.add(c); t,nextcur,items,new=inspect_page(raw)
        if total is None: total=t
        if t!=total or ids.intersection(new) or len(items)>size or len(ids)+len(new)>total or (nextcur is not None and (nextcur in used or not items)): raise Blocked('PAGINACAO_DIVERGENTE')
        rows.extend((n,i,r) for i,r in enumerate(items,1));ids.update(new);pages=n;cur=nextcur
        if cur is None:
            if len(ids)!=total: raise Blocked('TERMINO_CONTAGEM_DIVERGENTE')
            terminal='TERMINO_EMPIRICO_CURSOR_NULO' if items else 'TERMINO_DOCUMENTADO_CURSOR_NULO'
    return total,cur,rows,pages,terminal


def run(ns,query,cfg,limits,opts):
    limit=limits['limite_por_consulta']; size=min(limits['tamanho_pagina'],limit); max_pages=limits['max_paginas']
    effective=(cfg.get('__mppg_variants__') or {}).get(query,{}).get('openalex',query)
    params=plan(effective,cfg,size); ident=canon({'version':1,'params':params})
    directory=Path(opts['dir']);directory.mkdir(mode=0o700,parents=True,exist_ok=True);private(directory)
    path=directory/(sha(ident.encode())+'.sqlite3'); lock=path.with_suffix('.lock')
    def safe_file(p):
        fd=os.open(p,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW|os.O_NONBLOCK,0o600)
        s=os.fstat(fd)
        if not stat.S_ISREG(s.st_mode) or s.st_uid!=os.getuid() or s.st_mode&0o077:
            os.close(fd);raise Blocked('CHECKPOINT_ARQUIVO_INSEGURO')
        return fd
    with os.fdopen(safe_file(lock),'r+b') as lf:
        fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
        os.close(safe_file(path))
        with closing(sqlite3.connect(path)) as db:
            db.execute('PRAGMA journal_mode=DELETE')
            if db.execute('PRAGMA integrity_check').fetchone()!=('ok',):raise Blocked('CHECKPOINT_CORROMPIDO')
            with db:
                db.execute('CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY,v TEXT)');db.execute('CREATE TABLE IF NOT EXISTS pages(n INTEGER PRIMARY KEY,cursor TEXT NOT NULL,raw BLOB NOT NULL,sha TEXT NOT NULL)')
                old=db.execute("SELECT v FROM meta WHERE k='identity'").fetchone()
                if old is None:
                    if db.execute('SELECT count(*) FROM pages').fetchone()[0]:raise Blocked('CHECKPOINT_SEM_IDENTIDADE')
                    db.execute('INSERT INTO meta VALUES (?,?)',('identity',ident))
                elif old!=(ident,):raise Blocked('CHECKPOINT_IDENTIDADE_DIVERGENTE')
            total,cur,rows,pages,terminal=replay(db,ident,size); initial=pages; attempts=0; warning=''
            if len(rows)>limit:raise Blocked('LIMITE_MENOR_QUE_CHECKPOINT')
            # Read-only replay may proceed without credential; no transport unless required.
            while cur is not None and pages-initial<max_pages and len(rows)<limit:
                # Constant page size preserves cursor identity; never exceed limit.
                if len(rows)+size>limit:warning='LIMITE_OPERACIONAL_PENDENTE';break
                try:
                    key=key_from_env(Path(opts['env']))
                    headers={'Authorization':'Bearer '+key,'Accept':'application/json'}
                    def get(endpoint,qs=None):
                        nonlocal attempts
                        time.sleep(1.1);attempts+=1
                        raw,_,_=ns['safe_http'].get(API+endpoint+('?' +urlencode(qs) if qs else ''),headers=headers,timeout=60,max_redirects=0)
                        if key.encode() in raw:raise Blocked('CREDENCIAL_NA_RESPOSTA')
                        return raw
                    quota(json.loads(get('/rate-limit')))
                    raw=get('/works',{**params,'cursor':cur})
                    with db:
                        db.execute('INSERT INTO pages VALUES (?,?,?,?)',(pages+1,cur,raw,sha(raw)))
                        # Validate within transaction, rollback invalid response.
                        candidate=replay(db,ident,size)
                    total,cur,rows,pages,terminal=candidate
                except HTTPError as e:
                    warning='HTTP_'+str(e.code);e.close();break
                except Blocked as e:warning=str(e);break
                except Exception:warning='FALHA_TRANSPORTE_OU_RESPOSTA';break
            if warning and not rows and warning!='LIMITE_OPERACIONAL_PENDENTE':
                raise ns['ProviderUnavailableError']('openalex',warning)
            records=[]
            for n,i,r in rows:
                loc=r.get('primary_location') or {}; source=loc.get('source') or {}; oa=r.get('open_access') or {}
                names='; '.join(str((a.get('author') or {}).get('display_name') or '').strip() for a in r.get('authorships') or [])
                item=ns['_record']('openalex',r['id'],title=r.get('title'),authors=names,year=r.get('publication_year'),venue=source.get('display_name'),doi=r.get('doi'),url=r.get('doi') or r['id'],abstract=ns['_openalex_abstract'](r.get('abstract_inverted_index')),pdf=loc.get('pdf_url') or oa.get('oa_url'),citations=r.get('cited_by_count'),kind=r.get('type'))
                item=ns['_preserve_source'](cfg,item,r);records.append({**item,'pagina_busca':n,'posicao_pagina_busca':i})
            complete=terminal!='PENDENTE' and not warning
            return records,{'provider':'openalex','url':API+'/works','retrieved':len(records),'error':warning,'query_original':query,'query_effective':effective,'source_total_available':total,'pages_fetched':pages,'pages_new':pages-initial,'http_attempts':attempts,'page_size':size,'cap_per_query':limit,'occurrences_received':len(records),'ocorrencias_recebidas':len(records),'ocorrencias_sem_identidade':0,'coverage_exhausted':complete,'coverage_truncated':not complete,'coverage_warnings':[warning or 'PAGINACAO_PENDENTE'] if not complete else [],'terminal_r13':terminal,'checkpoint_id':path.stem}
