"""R13-I.3C.2: contrato e ledger de SIMULACAO. Sem transporte ou autorização real."""
from __future__ import annotations
import hashlib, json, os, re, sqlite3, stat, uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

MOTORS = ('openalex','scopus','pubmed','crossref')
ENDPOINTS = {
    'openalex': ('api.openalex.org', ('/rate-limit','/works')),
    'scopus': ('api.elsevier.com', ('/content/search/scopus',)),
    'pubmed': ('eutils.ncbi.nlm.nih.gov', ('/entrez/eutils/esearch.fcgi','/entrez/eutils/efetch.fcgi')),
    'crossref': ('api.crossref.org', ('/works',)),
}
class Blocked(ValueError): pass

def need(ok, code):
    if not ok: raise Blocked(code)

def digest(raw): return hashlib.sha256(raw).hexdigest()
def canon(obj): return json.dumps(obj, sort_keys=True, separators=(',',':'), ensure_ascii=False, allow_nan=False).encode()
def pin(obj): return digest(canon(obj))
def hexsha(value): return type(value) is str and re.fullmatch('[0-9a-f]{64}',value) is not None
def count(v): return type(v) is int and 0 <= v <= 100000

def scope(config_sha, plans, variants, coverage, years):
    need(hexsha(config_sha),'CONFIG_HASH_INVALIDO')
    need(type(plans) is list and plans and all(type(p) is dict and type(p.get('consulta')) is str and p['consulta'].strip() for p in plans),'PLANO_INVALIDO')
    rows = [pin({'indice':i,'plano':p,'variantes':variants.get(p['consulta'],{})}) for i,p in enumerate(plans)]
    return {'config_sha256':config_sha,'plano_sha256':pin({'plans':plans,'variants':variants,'coverage':coverage,'years':years}),'consultas':rows,'motores':list(MOTORS)}

def validate_scope(s):
    need(type(s) is dict and set(s)=={'config_sha256','plano_sha256','consultas','motores'},'ESCOPO_INVALIDO')
    need(hexsha(s['config_sha256']) and hexsha(s['plano_sha256']) and s['motores']==list(MOTORS),'ESCOPO_INVALIDO')
    q=s['consultas']; need(type(q) is list and q and all(hexsha(x) for x in q) and len(set(q))==len(q),'CONSULTAS_INVALIDAS')

def timestamp(s):
    try:
        need(type(s) is str and s.endswith('Z'),'DATA_UTC_OBRIGATORIA')
        return datetime.fromisoformat(s[:-1]+'+00:00')
    except (ValueError,TypeError): raise Blocked('DATA_INVALIDA') from None

def validate(a, expected_scope, expected_sha):
    validate_scope(expected_scope)
    fields={'versao','modo','id','escopo','sessao','inicio_utc','fim_utc','limites','limite_global','ia_autorizada','cobranca_autorizada'}
    need(type(a) is dict and set(a)==fields,'CAMPOS_INVALIDOS')
    need(hexsha(expected_sha) and pin(a)==expected_sha,'AUTORIZACAO_HASH_DIVERGENTE')
    need(type(a['versao']) is int and a['versao']==1 and a['modo']=='SIMULACAO_OFFLINE','MODO_REAL_BLOQUEADO')
    need(a['ia_autorizada'] is False and a['cobranca_autorizada'] is False,'FINANCEIRO_BLOQUEADO')
    need(a['escopo']==expected_scope,'ESCOPO_DIVERGENTE')
    need(type(a['sessao']) is str and Path(a['sessao']).is_absolute() and '..' not in Path(a['sessao']).parts,'SESSAO_INVALIDA')
    try: need(str(uuid.UUID(a['id']))==a['id'],'ID_INVALIDO')
    except (ValueError,TypeError,AttributeError): raise Blocked('ID_INVALIDO') from None
    start,end=timestamp(a['inicio_utc']),timestamp(a['fim_utc'])
    need(start <= datetime.now(timezone.utc) < end and 0 < (end-start).total_seconds() <= 86400,'AUTORIZACAO_FORA_DA_VALIDADE')
    lim=a['limites']; need(type(lim) is dict and set(lim)==set(MOTORS) and all(count(v) for v in lim.values()),'LIMITES_INVALIDOS')
    need(count(a['limite_global']) and a['limite_global']<=sum(lim.values()),'LIMITE_GLOBAL_INVALIDO')

def endpoint(provider,url):
    need(provider in ENDPOINTS and type(url) is str and not any(ord(c)<33 for c in url),'DESTINO_INVALIDO')
    try: u=urlsplit(url)
    except ValueError: raise Blocked('DESTINO_INVALIDO') from None
    host,paths=ENDPOINTS[provider]
    need(u.scheme=='https' and u.netloc==host and u.path in paths and not u.fragment,'DESTINO_NAO_AUTORIZADO')
    return u.path # never retain query parameters, keys or headers

def private(p, directory):
    need(not any(x.is_symlink() for x in (p,*p.parents)),'LINK_RECUSADO')
    s=p.lstat(); need((stat.S_ISDIR(s.st_mode) if directory else stat.S_ISREG(s.st_mode)) and s.st_uid==os.geteuid() and not s.st_mode&0o077,'LEDGER_INSEGURO')

class Ledger:
    """One simulation per private directory. No network function is exposed."""
    def __init__(self, root, auth, expected_scope, expected_sha, *, initialize=False):
        self.root=Path(root).absolute(); self.path=self.root/'ledger.sqlite3'
        self.auth=json.loads(canon(auth)); self.scope=json.loads(canon(expected_scope)); self.sha=expected_sha
        validate(self.auth,self.scope,self.sha)
        need(str(self.root)==self.auth['sessao'],'SESSAO_DIVERGENTE')
        need(not any(x.is_symlink() for x in (self.root,*self.root.parents)),'LINK_RECUSADO')
        if initialize:
            self.root.mkdir(mode=0o700) # exclusive; never reset existing session
            fd=os.open(self.path,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600); os.close(fd)
            with sqlite3.connect(self.path) as db:
                db.executescript("CREATE TABLE meta (sha TEXT NOT NULL); CREATE TABLE attempts (id TEXT PRIMARY KEY, provider TEXT NOT NULL, query_id TEXT NOT NULL, endpoint TEXT NOT NULL, state TEXT NOT NULL CHECK(state IN ('RESERVADA','CONCLUIDA','INCERTA')));")
                db.execute('INSERT INTO meta VALUES (?)',(self.sha,))
        private(self.root,True); private(self.path,False)
        with self.transaction() as db: pass
    @contextmanager
    def transaction(self):
        validate(self.auth,self.scope,self.sha); private(self.root,True); private(self.path,False)
        db=sqlite3.connect(self.path,timeout=5,isolation_level=None)
        try:
            db.execute('BEGIN IMMEDIATE')
            need(db.execute('SELECT sha FROM meta').fetchall()==[(self.sha,)],'LEDGER_ESCOPO_DIVERGENTE')
            yield db; db.commit()
        except BaseException:
            db.rollback(); raise
        finally: db.close()
    def reserve(self, provider, query_id, url):
        path=endpoint(provider,url)
        need(query_id in self.scope['consultas'],'CONSULTA_FORA_ESCOPO')
        with self.transaction() as db:
            need(db.execute("SELECT count(*) FROM attempts WHERE state!='CONCLUIDA'").fetchone()[0]==0,'TENTATIVA_INDETERMINADA')
            total=db.execute('SELECT count(*) FROM attempts').fetchone()[0]
            used=db.execute('SELECT count(*) FROM attempts WHERE provider=?',(provider,)).fetchone()[0]
            need(total<self.auth['limite_global'] and used<self.auth['limites'][provider],'LIMITE_ESGOTADO')
            ticket=str(uuid.uuid4()); db.execute('INSERT INTO attempts VALUES (?,?,?,?,?)',(ticket,provider,query_id,path,'RESERVADA'))
        return ticket
    def settle(self,ticket,*,certain):
        need(type(certain) is bool,'RESULTADO_INVALIDO')
        with self.transaction() as db:
            cur=db.execute("UPDATE attempts SET state=? WHERE id=? AND state='RESERVADA'",('CONCLUIDA' if certain else 'INCERTA',ticket))
            need(cur.rowcount==1,'RESERVA_INVALIDA')
    def status(self):
        with self.transaction() as db:
            rows=db.execute('SELECT provider,state,count(*) FROM attempts GROUP BY provider,state').fetchall()
        return {'modo':'SIMULACAO_OFFLINE','autorizacao_real':False,'financeiro_bloqueado':True,'tentativas_simuladas':sum(r[2] for r in rows),'por_provedor_estado':rows}

def native_scope(config):
    """Use installed offline preflight and native planner; no environment load."""
    import tomllib
    from unittest.mock import patch
    from academic_pipeline import r13_bibliographic_interface as bi
    from app_bundle.scripts.pipeline import prisma_busca_externa as native
    p=bi.regular(config); raw=p.read_bytes(); cfg=tomllib.loads(raw.decode('utf8'))
    cfg['__config_dir__']=str(p.parent)
    report=bi.preflight(cfg)
    cfg['__mppg_r13_biblio_preflight__']=True
    with patch.object(native,'load_search_environment'),patch.object(native,'_provider_email',return_value=''):
        result=native._query_config(cfg)
    s=scope(digest(raw),result['query_plans'],result.get('__mppg_variants__',{}),cfg['busca_prisma']['cobertura'],[result['year_start'],result['year_end']])
    need(p.read_bytes()==raw and len(s['consultas'])==report['consultas_planejadas'],'ESCOPO_ALTERADO')
    return s
