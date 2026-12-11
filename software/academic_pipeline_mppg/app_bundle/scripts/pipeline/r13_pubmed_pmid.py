"""Opt-in PubMed ESearch/EFetch with exact PMID reconciliation and private replay.
No automatic query rewriting; indexing warnings are never treated as coverage.
"""
from __future__ import annotations
import fcntl,json,os,re,sqlite3,time
from contextlib import closing
from pathlib import Path
from urllib.parse import urlencode,quote
from urllib.error import HTTPError
import xml.etree.ElementTree as ET
try:
    from .r13_openalex_cursor import canon,sha,private
    from .r13_scopus_offset import private_file
    from .prisma_pubmed_abstracts import extract_pubmed_abstracts
except ImportError:
    from r13_openalex_cursor import canon,sha,private
    from r13_scopus_offset import private_file
    from prisma_pubmed_abstracts import extract_pubmed_abstracts

BASE='https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'
class Blocked(ValueError): pass

def settings(c):
    flag=c.get('pubmed_pmid_r13',False)
    if type(flag) is not bool:raise Blocked('PUBMED_FLAG_INVALIDA')
    if not flag:return None
    p=c.get('pubmed_checkpoint_dir')
    if c.get('habilitada') is not True or not isinstance(p,str) or not p.strip() or not Path(p).expanduser().is_absolute():raise Blocked('PUBMED_CONFIG_INVALIDA')
    return {'dir':str(Path(p).expanduser())}

def search_params(query,cfg):
    q=(cfg.get('__mppg_variants__') or {}).get(query,{}).get('pubmed',query)
    p={'db':'pubmed','term':q,'retmax':9999,'retmode':'json','sort':'relevance','tool':'AcademicPipelinePRISMA'}
    for k,name,suffix in [('year_start','mindate','/01/01'),('year_end','maxdate','/12/31')]:
        v=cfg.get(k)
        if v:
            if not re.fullmatch(r'\d{4}',str(v)):raise Blocked('PUBMED_ANO_INVALIDO')
            p[name]=str(v)+suffix;p['datetype']='pdat'
    if p.get('mindate','')>p.get('maxdate','9999') or not isinstance(q,str) or not q.strip():raise Blocked('PUBMED_CONSULTA_INVALIDA')
    return p

def inspect_search(raw):
    try:
        m=json.loads(raw)['esearchresult'];count=m['count'];ids=m['idlist']
        if type(count) is int:total=count
        elif isinstance(count,str) and re.fullmatch(r'\d{1,20}',count):total=int(count)
        else:raise ValueError()
        if total<0 or not isinstance(ids,list) or any(not isinstance(x,str) or not re.fullmatch(r'[1-9]\d*',x) for x in ids) or len(set(ids))!=len(ids):raise ValueError()
        if total<=9999 and len(ids)!=total or len(ids)>min(total,9999):raise ValueError()
        errors=m.get('errorlist',{});warnings=m.get('warninglist',{});translation=m.get('querytranslation','')
        if not isinstance(errors,dict) or not isinstance(warnings,dict) or not isinstance(translation,str):raise ValueError()
        for v in [*errors.values(),*warnings.values()]:
            if not isinstance(v,list) or any(not isinstance(s,str) for s in v):raise ValueError()
        unsupported=bool(set(errors)-{'phrasesnotfound','fieldsnotfound'}) or bool(errors.get('fieldsnotfound'))
        reason='PUBMED_PARTICIONAR_POR_DATA' if total>9999 else 'PUBMED_SINTAXE_DIVERGENTE' if unsupported else ''
        return total,ids,translation,errors,warnings,reason
    except (KeyError,TypeError,ValueError,AttributeError):raise Blocked('PUBMED_ESEARCH_INVALIDO') from None

def inspect_fetch(raw,expected):
    try:
        # Standard external PubMed DOCTYPE is permitted; entity declarations are not.
        if b'<!ENTITY' in raw.upper():raise ValueError()
        root=ET.fromstring(raw)
        if root.tag!='PubmedArticleSet':raise ValueError()
        result={}
        for x in root:
            path='./MedlineCitation/PMID' if x.tag=='PubmedArticle' else './BookDocument/PMID' if x.tag=='PubmedBookArticle' else None
            if not path:raise ValueError()
            uid=x.findtext(path)
            if uid not in expected or uid in result:raise ValueError()
            result[uid]=x
        if set(result)!=set(expected):raise ValueError()
        return result
    except (ValueError,ET.ParseError,TypeError):raise Blocked('PUBMED_EFETCH_PMIDS_DIVERGENTES') from None

def replay(db,q,batch):
    search=None;rows=[];pages=0
    for n,kind,raw,h in db.execute('SELECT n,kind,raw,h FROM pages WHERE q=? ORDER BY n',(q,)):
        if n!=pages+1 or sha(raw)!=h:raise Blocked('PUBMED_CHECKPOINT_CADEIA_INVALIDA')
        if n==1 and kind=='esearch':search=inspect_search(raw)
        elif kind=='efetch' and search and not search[-1] and len(rows)<len(search[1]):
            # Each stored EFetch page is a full planned batch, except a final shorter batch.
            expected=search[1][len(rows):len(rows)+batch]
            nodes=inspect_fetch(raw,expected)
            rows.extend((n,i,uid,nodes[uid]) for i,uid in enumerate(expected,1))
        else:raise Blocked('PUBMED_CHECKPOINT_CADEIA_INVALIDA')
        pages=n
    return search,rows,pages

def record(ns,cfg,uid,x,n,i):
    a=x.find('./MedlineCitation/Article') if x.tag=='PubmedArticle' else x.find('./BookDocument')
    if a is None:raise Blocked('PUBMED_METADADOS_INVALIDOS')
    def text(node):return ''.join(node.itertext()) if node is not None else ''
    authors=[]
    for author in a.findall('./AuthorList/Author'):
        name=author.findtext('CollectiveName') or ' '.join(filter(None,[author.findtext('ForeName') or author.findtext('Initials'),author.findtext('LastName')]))
        if name:authors.append(name)
    dates=[a.findtext('./Journal/JournalIssue/PubDate/Year'),a.findtext('./Journal/JournalIssue/PubDate/MedlineDate'),a.findtext('./ArticleDate/Year'),a.findtext('./Book/PubDate/Year')]
    year=next((m.group(0) for d in dates if d and (m:=re.search(r'\b\d{4}\b',d))),'')
    ids=x.findall('./PubmedData/ArticleIdList/ArticleId')+x.findall('./PubmedBookData/ArticleIdList/ArticleId')
    dois={i.text.strip().lower() for i in ids if i.get('IdType')=='doi' and i.text and i.text.strip()}
    if not dois:dois={i.text.strip().lower() for i in a.findall('./ELocationID') if i.get('EIdType')=='doi' and i.get('ValidYN')!='N' and i.text and i.text.strip()}
    doi=next(iter(dois)) if len(dois)==1 else ''
    xml=ET.tostring(x,encoding='unicode');abstract=extract_pubmed_abstracts(xml).get(uid,'')
    r=ns['_record']('pubmed',uid,title=text(a.find('ArticleTitle')),authors=authors,year=year,venue=a.findtext('./Journal/Title') or text(a.find('./Book/BookTitle')),doi=doi,url=f'https://pubmed.ncbi.nlm.nih.gov/{uid}/',abstract=abstract,kind='; '.join(text(t) for t in a.findall('./PublicationTypeList/PublicationType')))
    r=ns['_preserve_source']({**cfg,'__mppg_rsl_origem__':True},r,{'esearch_id':uid,'efetch_xml':xml},formato='pubmed_xml_r13')
    return {**r,'pagina_busca':n,'posicao_pagina_busca':i,'doi_conflitante_r13':len(dois)>1}

def run(ns,query,cfg,limits,opts):
    cap=limits['limite_por_consulta'];batch=min(100,limits['tamanho_pagina']);max_pages=limits['max_paginas'];p=search_params(query,cfg)
    identity=canon({'version':1,'esearch':p,'batch':batch});q=sha(identity.encode())
    d=Path(opts['dir']);d.mkdir(mode=0o700,parents=True,exist_ok=True);private(d)
    with os.fdopen(private_file(d/'lock'),'r+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);path=d/'pubmed.sqlite3';os.close(private_file(path))
        with closing(sqlite3.connect(path)) as db:
            db.execute('PRAGMA journal_mode=DELETE')
            if db.execute('PRAGMA integrity_check').fetchone()!=('ok',):raise Blocked('PUBMED_CHECKPOINT_CORROMPIDO')
            db.executescript('CREATE TABLE IF NOT EXISTS plans(q TEXT PRIMARY KEY,identity TEXT NOT NULL);CREATE TABLE IF NOT EXISTS pages(q TEXT,n INTEGER,kind TEXT,raw BLOB,h TEXT,PRIMARY KEY(q,n));CREATE TABLE IF NOT EXISTS global_state(k TEXT PRIMARY KEY,v TEXT);')
            old=db.execute('SELECT identity FROM plans WHERE q=?',(q,)).fetchone()
            if old is None:
                if db.execute('SELECT count(*) FROM pages WHERE q=?',(q,)).fetchone()[0]:raise Blocked('PUBMED_CHECKPOINT_SEM_IDENTIDADE')
                with db:db.execute('INSERT INTO plans VALUES (?,?)',(q,identity))
            elif old!=(identity,):raise Blocked('PUBMED_CHECKPOINT_IDENTIDADE_DIVERGENTE')
            search,rows,pages=replay(db,q,batch);initial=pages;attempts=0;warning=''
            if len(rows)>cap:raise Blocked('PUBMED_LIMITE_MENOR_QUE_CHECKPOINT')
            while True:
                if search:
                    if search[-1]:warning=search[-1];break
                    if len(rows)==search[0]:break
                if attempts>=max_pages:warning='PUBMED_LIMITE_OPERACIONAL_PENDENTE';break
                kind='efetch' if search else 'esearch'
                expected=search[1][len(rows):len(rows)+batch] if search else []
                if search and len(rows)+len(expected)>cap:warning='PUBMED_LIMITE_OPERACIONAL_PENDENTE';break
                params={'db':'pubmed','id':','.join(expected),'retmode':'xml','tool':'AcademicPipelinePRISMA'} if search else dict(p)
                try:
                    pause=db.execute("SELECT v FROM global_state WHERE k='pause'").fetchone()
                    if pause and time.time()<float(pause[0]):raise Blocked('PUBMED_PAUSA_SERVIDOR')
                    email=(cfg.get('emails') or {}).get('pubmed','');key=ns['_env']('NCBI_API_KEY')
                    if email:params['email']=email
                    if key:params['api_key']=key
                    time.sleep(0.4);attempts+=1
                    raw,_,_=ns['safe_http'].get(BASE+kind+'.fcgi?'+urlencode(params),headers={'Accept':'application/json' if kind=='esearch' else 'application/xml'},timeout=60,max_redirects=0)
                    if any(s and (s.encode() in raw or quote(s,safe='').encode() in raw) for s in (key,email)):raise Blocked('PUBMED_CREDENCIAL_NA_RESPOSTA')
                    with db:
                        db.execute('INSERT INTO pages VALUES (?,?,?,?,?)',(q,pages+1,kind,raw,sha(raw)))
                        candidate=replay(db,q,batch)
                        # Reject invalid metadata structure before commit.
                        for n,i,uid,node in candidate[1][len(rows):]:record(ns,cfg,uid,node,n,i)
                    search,rows,pages=candidate
                except HTTPError as e:
                    warning='HTTP_'+str(e.code);delay=(e.headers or {}).get('Retry-After','')
                    if e.code==429 or delay:
                        with db:db.execute("INSERT OR REPLACE INTO global_state VALUES ('pause',?)",(str(time.time()+max(60,int(delay) if str(delay).isdigit() else 3600)),))
                    e.close();break
                except Blocked as e:warning=str(e);break
                except Exception:warning='PUBMED_FALHA_TRANSPORTE_OU_RESPOSTA';break
            if warning and not search:raise ns['ProviderUnavailableError']('pubmed',warning)
            total,ids,translation,errors,warnings,reason=search if search else (None,[],'',{}, {},'')
            matched=total is not None and len(rows)==total and not reason
            lexical=any(errors.values()) or any(warnings.values())
            if matched and lexical:warning='PUBMED_COBERTURA_TERMOS_OU_AVISOS'
            complete=matched and not lexical and not warning
            records=[record(ns,cfg,uid,x,n,i) for n,i,uid,x in rows]
            return records,{'provider':'pubmed','url':BASE,'retrieved':len(records),'error':warning,'query_original':query,'query_effective':p['term'],'source_total_available':total,'ids_esearch':len(ids),'ids_distintos':len(rows),'pages_fetched':pages,'pages_new':pages-initial,'http_attempts':attempts,'cap_per_query':cap,'page_size':batch,'coverage_exhausted':complete,'coverage_truncated':not complete,'coverage_warnings':[warning or 'PUBMED_PAGINACAO_PENDENTE'] if not complete else [],'pmids_conciliados':matched,'query_translation':translation,'pubmed_errors':errors,'pubmed_warnings':warnings,'checkpoint_id':q,'occurrences_received':len(records),'ocorrencias_recebidas':len(records),'ocorrencias_sem_identidade':0}
