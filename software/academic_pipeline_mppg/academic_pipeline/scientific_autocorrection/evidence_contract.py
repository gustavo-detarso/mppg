"""F.2a: versioned review and explicit authorization contract; no native handoff.
Pins must come from a trusted operator outside the AI response. A hash is not a signature.
"""
from copy import deepcopy
from datetime import datetime
import re
from .adapter import validate_bundle
from .evidence_candidate import project_candidates
from .revisao_semantica import apply, digest, require

VERSION='r13f-2a-v1'
ROUTES={'WORKFLOW_ESTRUTURADO','RSL_ESTRITA','REVISAO_SISTEMATIZADA_PESQUISADOR_UNICO'}

def exact(obj, fields):
    require(type(obj) is dict and set(obj)==set(fields.split()),'Campos inválidos')

def text(x):
    return type(x) is str and bool(x.strip())

def sha(x):
    return type(x) is str and re.fullmatch('[a-f0-9]{64}',x) is not None

def date(x):
    try: return text(x) and datetime.fromisoformat(x).utcoffset() is not None
    except ValueError: return False

def replay(bundle, plans=()):
    validate_bundle(bundle); state=deepcopy(bundle['estado'])
    for plan in plans:
        state,_=apply(bundle['paginas'],bundle['baseline'],state,plan,origin='PROPOSTA_EXTERNA_NAO_VERIFICADA')
    return state

def prepare(bundle, route, protocol_hash, plans=()):
    require(type(route) is str and route in ROUTES and sha(protocol_hash),'Rota ou protocolo inválido')
    plans=list(plans); state=replay(bundle,plans); projection=project_candidates(bundle,state); entries=[]
    for row in projection['candidatos']:
        physical=list(dict.fromkeys(s['pagina_pdf'] for s in row['origem']))
        editorial=list(dict.fromkeys(s['pagina_editorial'] for s in row['origem'] if s['pagina_editorial'] is not None))
        item={'documento':projection['documento'],'pdf_sha256':projection['pdf_sha256_declarado'],'hash_paginas':projection['hash_paginas'],'hash_estado':projection['hash_estado'],'id_unidade':row['id_unidade'],'texto':row['texto'],'origem':deepcopy(row['origem']),'paginas_pdf':physical,'paginas_editoriais':editorial,'editorial_completa':all(s['pagina_editorial'] is not None for s in row['origem'])}
        entries.append({'id_evidencia':'ev2-'+digest(item),**item})
    return {'versao':VERSION,'rota':route,'protocolo_sha256':protocol_hash,'hash_planos':digest(list(plans)),'hash_projecao':digest(projection),'evidencias':entries,'estado':'CANDIDATO_NAO_HOMOLOGADO'}

def verify_packet(bundle, packet, route, protocol_hash, plans=()):
    require(packet==prepare(bundle,route,protocol_hash,plans),'Pacote divergente ou obsoleto'); return True

def _index(packet):
    return {e['id_evidencia']:e for e in packet['evidencias']}

def review(packet, decisions):
    """Reviews are claims, not authenticated provider attestations, never approval."""
    idx=_index(packet); seen=set(); out=[]
    require(type(decisions) is list,'Revisões inválidas')
    for r in decisions:
        exact(r,'id_evidencia hash_pacote decisao justificativa origem')
        eid=r['id_evidencia']; require(text(eid) and eid in idx and eid not in seen,'ID ausente ou duplicado'); seen.add(eid)
        require(r['hash_pacote']==digest(packet),'Revisão obsoleta')
        require(r['decisao'] in ('PERTINENTE','NAO_PERTINENTE','INCERTO') and text(r['justificativa']) and r['origem'] in ('IA_DECLARADA','SIMULACAO','HUMANA_DECLARADA'),'Parecer inválido')
        out.append(deepcopy(r))
    return {'hash_pacote':digest(packet),'revisoes':out,'estado':'REVISAO_SEM_AUTORIZACAO'}

def authorize(bundle, packet, route, protocol_hash, plans, reviews, manifest, trusted_manifest_hash):
    """Evaluate externally pinned *declarations*, not proof of operator identity or eligibility.
    Deliberately no productive authorization or legacy handoff in F.2a.
    """
    verify_packet(bundle,packet,route,protocol_hash,plans)
    require(reviews==review(packet,reviews['revisoes']),'Envelope de revisão divergente')
    require(sha(trusted_manifest_hash) and digest(manifest)==trusted_manifest_hash,'Manifesto sem vínculo externo válido')
    exact(manifest,'hash_pacote hash_revisoes rota protocolo_sha256 natureza decisoes')
    require(manifest['hash_pacote']==digest(packet) and manifest['hash_revisoes']==digest(reviews) and manifest['rota']==route and manifest['protocolo_sha256']==protocol_hash,'Manifesto obsoleto')
    require(manifest['natureza']=='DECLARACAO_HUMANA_EXTERNA_NAO_AUTENTICADA','Natureza inválida')
    idx=_index(packet); rev={r['id_evidencia']:r for r in reviews['revisoes']}; seen=set(); entries=[]
    require(type(manifest['decisoes']) is list,'Decisões inválidas')
    for d in manifest['decisoes']:
        exact(d,'id_evidencia decisao responsaveis justificativa data escopo hash_revisao')
        eid=d['id_evidencia']; require(text(eid) and eid in idx and eid not in seen and eid in rev,'Decisão duplicada ou sem revisão'); seen.add(eid)
        require(d['hash_revisao']==digest(rev[eid]),'Parecer divergente')
        require(d['decisao'] in ('AUTORIZAR','RECUSAR') and text(d['justificativa']) and date(d['data']),'Decisão inválida')
        people=d['responsaveis']; require(type(people) is list and all(text(x) for x in people) and len(set(x.strip().casefold() for x in people))==len(people),'Responsáveis inválidos')
        require(len(people)==(2 if route=='RSL_ESTRITA' else 1),'Quantidade de responsáveis incompatível com rota')
        require(d['escopo'] in ('CONTEXTUAL','ESTUDO_ELEGIVEL','NORMATIVO'),'Escopo inválido')
        if d['decisao']=='AUTORIZAR':
            require(rev[eid]['decisao']=='PERTINENTE','Parecer não favorável')
            require(rev[eid]['origem']!='SIMULACAO','Parecer simulado não admite declaração de autorização')
            entries.append({'id_evidencia':eid,'hash_decisao':digest(d),'escopo_declarado':d['escopo'],'estado':'AUTORIZACAO_DECLARADA_PENDENTE_GATE_NATIVO'})
    return {'versao':VERSION,'hash_pacote':digest(packet),'hash_manifesto':trusted_manifest_hash,'declaracoes':entries,'autorizadas_para_redacao':0,'handoff_nativo':False,'estado':'PENDENTE_VALIDACAO_METODOLOGICA_E_IDENTIDADE'}

def citations(packet, ids):
    """Candidate location inventory only; does not create publishable citations."""
    idx=_index(packet); require(type(ids) is list and all(text(i) and i in idx for i in ids) and len(set(ids))==len(ids),'IDs de citação inválidos')
    return [{'id_evidencia':i,'documento':idx[i]['documento'],'pdf_sha256':idx[i]['pdf_sha256'],'paginas_pdf':deepcopy(idx[i]['paginas_pdf']),'paginas_editoriais':deepcopy(idx[i]['paginas_editoriais']),'editorial_completa':idx[i]['editorial_completa'],'status':'LOCALIZADOR_CANDIDATO_NAO_PUBLICAVEL'} for i in ids]
