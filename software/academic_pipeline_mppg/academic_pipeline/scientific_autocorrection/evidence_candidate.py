"""F.2 preliminary contract: candidate projection only, never approved evidence."""
from copy import deepcopy
from .adapter import validate_bundle
from .revisao_semantica import verify_state, require, digest, source, key

VERSION='r13f-2-candidato-v1'

def project_candidates(bundle, state=None):
    validate_bundle(bundle)
    state=bundle['estado'] if state is None else state
    verify_state(bundle['paginas'],bundle['baseline'],state)
    texts=source(bundle['paginas']); entries=[]; excluded=[]
    for u in state['unidades']:
        if u['status']!='PENDENTE_REVISAO_SEMANTICA':
            excluded.append({'id_unidade':u['id_unidade'],'status':u['status'],'categoria':u['categoria']}); continue
        spans=[]
        for s in u['origem']:
            p,a,b=key(s); spans.append({**deepcopy(s),'trecho_normalizado':texts[p][a:b]})
        entry={'id_unidade':u['id_unidade'],'texto':u['texto'],'origem':spans,'status':'CANDIDATO_NAO_HOMOLOGADO','aprovada':False}
        entries.append(entry)
    return {'versao':VERSION,'documento':bundle['documento'],'pdf_sha256_declarado':bundle['baseline']['pdf_sha256_declarado'],'hash_paginas':digest(bundle['paginas']),'hash_estado':digest(state),'candidatos':entries,'excluidos_da_projecao':excluded,'natureza':'NAO_AUTORIZADO_PARA_REDACAO','aprovacao_semantica':False}

def verify_projection(bundle, projection, state=None):
    require(projection==project_candidates(bundle,state),'Projeção adulterada ou obsoleta'); return True
