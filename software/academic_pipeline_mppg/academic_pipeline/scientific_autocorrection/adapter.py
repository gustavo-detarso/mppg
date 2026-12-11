"""Adaptador de entrada nativa. F.1 prepara unidades; nenhuma seleção ou promoção."""
from copy import deepcopy
import re
from pathlib import Path
from app_bundle.scripts.pipeline import prisma_avaliacao_reuso as av
from .segmentacao_adaptativa import segment, digest
from .revisao_semantica import initial, verify_state, require
from .motor_autonomo import detect
from .motor_e3b6 import run_case

VERSION = 'r13f-1'


def prepare_document(doc):
    """Recebe um documento do av.prepare, ou fixture declarada. Não certifica o PDF."""
    require(type(doc) is dict and {'id','sha256','paginas'} <= set(doc), 'Contrato de entrada nativa inválido')
    require(type(doc['id']) is str and bool(doc['id'].strip()), 'ID de documento inválido')
    require(type(doc['sha256']) is str and re.fullmatch(r'[0-9a-f]{64}',doc['sha256']), 'SHA PDF inválido')
    pages=deepcopy(doc['paginas'])
    require(type(pages) is list and bool(pages), 'Páginas ausentes')
    for p in pages:
        require(type(p) is dict and {'pagina_pdf','texto'} <= set(p) <= {'pagina_pdf','texto','pagina_editorial'}, 'Contrato de página nativa inválido')
        require(type(p['pagina_pdf']) is int and p['pagina_pdf'] > 0 and type(p['texto']) is str, 'Página inválida')
        if 'pagina_editorial' in p:
            require(type(p['pagina_editorial']) is int and p['pagina_editorial']>0, 'Página editorial inválida')
    base=segment(pages,doc['sha256']); state=initial(pages,base)
    return {'versao':VERSION,'documento':doc['id'],'paginas':pages,'baseline':base,'estado':state,'sinais':detect(state),'natureza':'CANDIDATO_NAO_HOMOLOGADO'}


def validate_bundle(bundle):
    require(type(bundle) is dict and set(bundle)=={'versao','documento','paginas','baseline','estado','sinais','natureza'}, 'Contrato de pacote inválido')
    expected=prepare_document({'id':bundle['documento'],'sha256':bundle['baseline']['pdf_sha256_declarado'],'paginas':bundle['paginas']})
    require(bundle==expected,'Pacote inicial divergente')
    return True


def run_candidate_offline(bundle, problem, scope, memory, bridge, attempts=2):
    """Integra o motor reproduzido; F.1 deliberadamente não habilita transporte real."""
    validate_bundle(bundle)
    require(bridge.transport=='TRANSPORTE_SIMULADO','F.1 não autoriza API real')
    result,report=run_case(bundle['paginas'],bundle['baseline'],bundle['estado'],problem,scope,memory,bridge.plan,bridge.review,bridge,attempts,origin='SIMULACAO_OFFLINE',transport='TRANSPORTE_SIMULADO')
    verify_state(bundle['paginas'],bundle['baseline'],result)
    require(report['aprovacao_semantica'] is False and not any(u['aprovada'] for u in result['unidades']),'Promoção indevida')
    return result,report


def prepare_workflow(w):
    """Entrada do Workflow nativo, somente leitura; exige aquisição completa."""
    w.verify_inputs(); history=w.completed_history(); plan,_=w.base_files()
    rounds=[(w.root/'cientifico'/h['execucao']/'aquisicao',w.root/'cientifico'/h['execucao']/'autorizacao') for h in history]
    _,docs,failed=av.prepare(w.paths['config'],plan,rounds,w.data.get('intervalos',{}))
    require(bool(docs),'Nenhum documento verificável')
    bundles=[]; seen=set()
    for i,doc in enumerate(docs,1):
        require(doc['id'] not in seen,'ID duplicado'); seen.add(doc['id'])
        require(av.sha(Path(doc['arquivo']))==doc['sha256'],'PDF divergente após preparo')
        saved=w.path(f'avaliacao/{i:03d}/paginas.json')
        if saved.exists():
            require(saved.is_file() and av.read(saved)==doc['paginas'],'Páginas da avaliação nativa divergentes')
        bundles.append(prepare_document(doc))
    w.verify_inputs(); require(w.completed_history()==history,'Aquisição mudou durante preparo')
    for doc in docs:
        require(av.sha(Path(doc['arquivo']))==doc['sha256'],'PDF alterado durante segmentação')
    return bundles, {'execucao':w.data['execucao'],'plano_sha256':w.identity['plano_sha256'],'rodadas_digest':digest(history),'falhas_aquisicao':len(failed),'natureza':'DIAGNOSTICO_CANDIDATOS_NAO_HOMOLOGADOS'}


def summary(bundle):
    validate_bundle(bundle)
    units=bundle['estado']['unidades']
    return {'documento':bundle['documento'],'pdf_sha256':bundle['baseline']['pdf_sha256_declarado'],'hash_paginas':digest(bundle['paginas']),'hash_estado':digest(bundle['estado']),'paginas':len(bundle['paginas']),'unidades':len(units),'multipagina':sum(len(u['origem'])>1 for u in units),'acima_500_caracteres':sum(len(u['texto'])>500 for u in units),'intervalos_quarentena':len(bundle['estado']['quarentena_original']),'sinais':len(bundle['sinais']),'evidencias_aprovadas':sum(u['aprovada'] for u in units),'natureza':bundle['natureza']}
