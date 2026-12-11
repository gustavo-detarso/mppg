"""R13-I.3C.3: native collectors with a strictly offline, exact-request cassette.
No live transport, credentials or production checkpoints. No global monkeypatches.
"""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit, parse_qsl
import copy, os
if __package__:
    from . import r13_bibliographic_authorization as auth
else:
    import r13_bibliographic_authorization as auth

SYNTHETIC_KEY='synthetic-r13-key-not-real'

def signature(url):
    u=urlsplit(url)
    return (u.scheme,u.netloc,u.path,tuple(sorted(parse_qsl(u.query,keep_blank_values=True,strict_parsing=True))))

class Cassette:
    def __init__(self, ledger, provider, query_id, entries):
        self.ledger=ledger; self.provider=provider; self.query_id=query_id
        self.entries=list(entries); self.consumed=0; self.failure=None
    def get(self,url,**kwargs):
        try:
            auth.endpoint(self.provider,url)
            auth.need(kwargs.get('max_redirects')==0,'REDIRECT_BLOQUEADO')
            auth.need(self.consumed<len(self.entries),'CASSETE_ESGOTADO')
            expected,raw,headers=self.entries[self.consumed]
            auth.need(signature(url)==signature(expected),'REQUISICAO_FORA_CASSETE')
            auth.need(type(raw) is bytes and type(headers) is dict,'CASSETE_INVALIDO')
            ticket=self.ledger.reserve(self.provider,self.query_id,url)
            self.consumed+=1
            self.ledger.settle(ticket,certain=True)
            return raw,dict(headers),url
        except Exception as e:
            self.failure=e
            raise
    def verify(self):
        if self.failure is not None: raise self.failure
        auth.need(self.consumed==len(self.entries),'CASSETE_NAO_CONSUMIDO')

def run_one(ledger, inputs, index, provider, entries, *, page_budget=None):
    from app_bundle.scripts.pipeline import prisma_busca_externa as native
    from app_bundle.scripts.pipeline import r13_openalex_cursor as oa,r13_scopus_offset as sc,r13_pubmed_pmid as pm,r13_crossref_cursor as cr
    config_sha,plans,variants,coverage,years=copy.deepcopy(inputs)
    s=auth.scope(config_sha,plans,variants,coverage,years)
    auth.need(s==ledger.scope,'ESCOPO_DIVERGENTE')
    auth.need(type(index) is int and 0<=index<len(plans),'INDICE_INVALIDO')
    auth.need(provider in auth.MOTORS,'PROVEDOR_INVALIDO')
    ledger.status() # validates authorization and persisted identity even on replay
    q=plans[index]['consulta']; ident=s['consultas'][index]
    limits={k:coverage[k] for k in ('limite_por_consulta','tamanho_pagina','max_paginas')}
    auth.need(all(type(v) is int and v>0 for v in limits.values()),'LIMITES_INVALIDOS')
    if page_budget is not None:
        auth.need(type(page_budget) is int and 0<page_budget<=limits['max_paginas'],'PAGINAS_INVALIDAS')
        limits['max_paginas']=page_budget
    # Do not pass arbitrary native configuration or production paths/credentials.
    cfg={'year_start':years[0],'year_end':years[1],'__mppg_variants__':variants,'__mppg_rsl_origem__':True,'emails':{}}
    base=ledger.root/'checkpoints'; base.mkdir(mode=0o700,exist_ok=True);auth.private(base,True)
    folder=base/provider;folder.mkdir(mode=0o700,exist_ok=True);auth.private(folder,True)
    opts={'dir':str(folder)}
    if provider=='openalex':
        keyfile=ledger.root/'fixture-openalex.txt'
        if not keyfile.exists():
            fd=os.open(keyfile,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
            with os.fdopen(fd,'w') as f:f.write('OPENALEX_API_KEY='+SYNTHETIC_KEY+'\n')
        auth.private(keyfile,False)
        auth.need(keyfile.read_text()=='OPENALEX_API_KEY='+SYNTHETIC_KEY+'\n','FIXTURE_INVALIDA')
        opts['env']=str(keyfile)
    if provider=='scopus':opts['split']=coverage.get('scopus_particionar_r13',False)
    if provider=='crossref':opts['field']=coverage.get('crossref_query_field','bibliographic')
    cassette=Cassette(ledger,provider,ident,entries)
    ns={k:getattr(native,k) for k in ('_record','_preserve_source','_openalex_abstract','_scopus_query_expression','ProviderUnavailableError')}
    ns.update(safe_http=SimpleNamespace(get=cassette.get),_env=lambda *a:'',_first_env=lambda *a:SYNTHETIC_KEY if 'SCOPUS_API_KEY' in a else '')
    modules=dict(openalex=oa,scopus=sc,pubmed=pm,crossref=cr)
    try: records,log=modules[provider].run(ns,q,cfg,limits,opts)
    finally: cassette.verify()
    auth.need(log['http_attempts']==cassette.consumed,'CONTAGEM_TRANSPORTE_DIVERGENTE')
    return records,{'modo':'SIMULACAO_OFFLINE','consulta_id':ident,'provedor':provider,'tentativas_simuladas':cassette.consumed,'cobertura_simulada':bool(log['coverage_exhausted']),'cobertura_homologada':False,'log_nativo':log}
