"""Native, explicitly offline R13 runtime. No provider transport or AI authorization."""
from __future__ import annotations
import json, os, tomllib, uuid, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from urllib.parse import urlencode
from unittest.mock import patch
from . import r13_bibliographic_authorization as auth
from . import r13_bibliographic_orchestration as orch
from . import r13_bibliographic_consolidation as consolidation
from . import r13_bibliographic_interface as bi

FILES = ('ocorrencias_normalizadas.jsonl','candidatos_brutos.json','candidatos_deduplicados_provisorios.json','triagem_nativa_provisoria.csv')

def plan_inputs(config):
    from app_bundle.scripts.pipeline import prisma_busca_externa as native
    p=bi.regular(config); raw=p.read_bytes()
    cfg=tomllib.loads(raw.decode('utf8')); cfg['__config_dir__']=str(p.parent)
    report=bi.preflight(cfg); cfg['__mppg_r13_biblio_preflight__']=True
    with patch.object(native,'load_search_environment'),patch.object(native,'_provider_email',return_value=''):
        result=native._query_config(cfg)
    inputs=(auth.digest(raw),result['query_plans'],result.get('__mppg_variants__',{}),cfg['busca_prisma']['cobertura'],[result['year_start'],result['year_end']])
    scope=auth.scope(*inputs)
    auth.need(scope==auth.native_scope(p) and len(scope['consultas'])==report['consultas_planejadas'] and p.read_bytes()==raw,'PLANO_DIVERGENTE')
    return inputs,scope

def new_destination(path,config,*protected):
    p=Path(path).expanduser().absolute()
    auth.need('..' not in p.parts and not any(x.is_symlink() for x in (p,*p.parents)) and not p.exists(),'DESTINO_NOVO_SEM_LINK_OBRIGATORIO')
    roots=[Path(__file__).resolve().parents[1],Path(config).resolve().parent,*map(lambda x:Path(x).resolve(),protected)]
    auth.need(not any(p.is_relative_to(r) or r.is_relative_to(p) for r in roots),'DESTINO_FORA_DAS_ORIGENS')
    auth.need(p.parent.is_dir(),'PASTA_PAI_AUSENTE')
    return p

def _raw(x):return json.dumps(x).encode()
def _item(url,params,data,headers=None):return (url+('?' + urlencode(params) if params else ''),_raw(data),headers or {})

def empty_cassette(inputs,index,provider):
    """Fabricated zero-result fixture, never presented as actual coverage."""
    from app_bundle.scripts.pipeline import prisma_busca_externa as native,r13_openalex_cursor as oa,r13_scopus_offset as sc,r13_pubmed_pmid as pm,r13_crossref_cursor as cr
    _,plans,variants,cov,years=inputs;q=plans[index]['consulta'];cfg={'year_start':years[0],'year_end':years[1],'__mppg_variants__':variants};size=min(cov['tamanho_pagina'],cov['limite_por_consulta'])
    if provider=='openalex':
        p=oa.plan(variants.get(q,{}).get(provider,q),cfg,size)
        return [_item('https://api.openalex.org/rate-limit',{}, {'rate_limit':{'daily_budget_usd':1,'daily_remaining_usd':1,'prepaid_balance_usd':0,'endpoint_costs_usd':{'search':.001}}}),_item('https://api.openalex.org/works',{**p,'cursor':'*'},{'meta':{'count':0,'next_cursor':None},'results':[]})]
    if provider=='scopus':
        auth.need(cov.get('scopus_particionar_r13') is False,'SIMULACAO_SEM_PARTICIONAMENTO_OBRIGATORIA')
        expr=sc.effective_query({'_scopus_query_expression':native._scopus_query_expression},q,cfg)
        return [_item(sc.URL,{'query':expr,'count':min(25,size),'start':0,'httpAccept':'application/json'},{'search-results':{'opensearch:totalResults':'0','opensearch:startIndex':'0','entry':[]}}, {'X-RateLimit-Limit':'100','X-RateLimit-Remaining':'99','X-RateLimit-Reset':str(int(time.time()+3600))})]
    if provider=='pubmed':return [_item(pm.BASE+'esearch.fcgi',pm.search_params(q,cfg),{'esearchresult':{'count':'0','idlist':[],'querytranslation':'synthetic','errorlist':{},'warninglist':{}}})]
    if provider=='crossref':return [_item(cr.BASE,{**cr.plan(q,cfg,min(100,size),cov['crossref_query_field']),'cursor':'*'},{'status':'ok','message-type':'work-list','message':{'total-results':0,'items':[],'next-cursor':'next'}})]
    raise auth.Blocked('PROVEDOR_INVALIDO')

def simulate(config,destination,index):
    inputs,scope=plan_inputs(config)
    auth.need(type(index) is int and 0<=index<len(scope['consultas']),'INDICE_INVALIDO')
    p=new_destination(destination,config)
    # A new private session per planned query. No production checkpoints or credentials.
    p.mkdir(mode=0o700)
    session=p/'sessao'; now=datetime.now(timezone.utc); fmt=lambda t:t.isoformat().replace('+00:00','Z')
    contract={'versao':1,'modo':'SIMULACAO_OFFLINE','id':str(uuid.uuid4()),'escopo':scope,'sessao':str(session),'inicio_utc':fmt(now-timedelta(seconds=5)),'fim_utc':fmt(now+timedelta(hours=1)),'limites':{'openalex':2,'scopus':1,'pubmed':1,'crossref':1},'limite_global':5,'ia_autorizada':False,'cobranca_autorizada':False}
    ledger=auth.Ledger(session,contract,scope,auth.pin(contract),initialize=True)
    batches=[]; per={}
    for provider in auth.MOTORS:
        records,report=orch.run_one(ledger,inputs,index,provider,empty_cassette(inputs,index,provider))
        auth.need(not records and report['cobertura_simulada'],'SIMULACAO_INCOMPLETA')
        again=auth.Ledger(session,contract,scope,auth.pin(contract))
        replay,rr=orch.run_one(again,inputs,index,provider,[])
        auth.need(replay==records and rr['tentativas_simuladas']==0 and rr['cobertura_simulada'],'REPLAY_DIVERGENTE')
        batches.append((records,report));per[provider]={'tentativas_simuladas':report['tentativas_simuladas'],'novas_no_replay':0}
    c=consolidation.consolidate(scope,batches)
    auth.need(ledger.status()['tentativas_simuladas']==5 and c['resumo']['pares_exercitados']==4,'SIMULACAO_DIVERGENTE')
    auth.need(plan_inputs(config)[1]==scope,'PLANO_ALTERADO')
    with (p/'cobertura_simulada.json').open('xb') as f:f.write(auth.canon(c)+b'\n')
    return {'estado':'SIMULACAO_OFFLINE_CONCLUIDA','consulta_indice':index,'config_sha256':scope['config_sha256'],'plano_sha256':scope['plano_sha256'],'provedores':per,'resumo':c['resumo'],'tentativas_simuladas':5,'novas_no_replay':0,'consultas_externas':0,'chamadas_api':0,'autorizacao_real':False,'financeiro_bloqueado':True,'integracao_runtime_ativa':False,'cobertura_homologada':False}

def replay_corpus(config,source,manifest,destination):
    """Reproduce a previously audited corpus, never mix it with simulation data."""
    from . import r13_bibliographic_replay as replay
    p=bi.regular(config); raw=p.read_bytes(); scope=auth.native_scope(p)
    source=Path(source).expanduser().absolute(); manifest=bi.regular(manifest)
    auth.need(source.is_dir() and not any(x.is_symlink() for x in (source,*source.parents)) and manifest.suffix=='.json','ORIGEM_INVALIDA')
    pins=json.loads(manifest.read_text(encoding='utf8'))
    auth.need(type(pins) is dict and set(pins)==set(FILES) and all(auth.hexsha(v) for v in pins.values()),'MANIFESTO_INVALIDO')
    dst=new_destination(destination,p,source,manifest)
    def read_verified():
        return {n:bi.regular(source/n).read_bytes() for n in FILES}
    before=read_verified();auth.need({n:auth.digest(b) for n,b in before.items()}==pins,'CORPUS_ORIGEM_DIVERGENTE')
    rows=[json.loads(x) for x in before[FILES[0]].decode('utf8').splitlines()]
    records,groups,summary=replay.materialize(rows)
    hashes,guarded=replay.write_outputs(dst,rows,records,groups)
    auth.need(hashes==pins and read_verified()==before and p.read_bytes()==raw and auth.native_scope(p)==scope,'REPLAY_DIVERGENTE')
    return {'estado':'CORPUS_HISTORICO_REPRODUZIDO_OFFLINE','corpus':summary,'hashes':hashes,'celulas_csv_protegidas':guarded,'config_sha256':scope['config_sha256'],'plano_sha256':scope['plano_sha256'],'vinculo_historico_com_plano_homologado':False,'consultas_externas':0,'chamadas_api':0,'autorizacao_real':False,'financeiro_bloqueado':True,'integracao_runtime_ativa':False,'cobertura_homologada':False}
