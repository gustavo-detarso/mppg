"""F.2B.1: isolated structural exercise of the native semantic audit consumer.
Never emits approved corpus, writing plan, or a publishable citation. No API.
"""
from copy import deepcopy
from . import evidence_contract as contract
from academic_pipeline import scientific_semantic_audit as audit
from app_bundle.scripts.pipeline import scientific_provenance as prov

VERSION='r13f-2b1-v1'
MARKER='Parágrafo sintético de teste estrutural, sem afirmação científica.'


def locator(row):
    """Separate physical coordinates from confirmed editorial folios; no guessed folios."""
    pages=deepcopy(row['paginas_pdf']); editorial=deepcopy(row['paginas_editoriais'])
    return {'paginas_pdf':pages,'paginas_editoriais':editorial,
            'editorial_completa':row['editorial_completa'],
            'localizador_editorial_preliminar':', '.join(map(str,editorial)) if row['editorial_completa'] and editorial else None,
            'status':'NAO_PUBLICAVEL'}


def preview(bundle, packet, route, protocol_hash, plans=(), ids=None):
    """Replay before consuming. Only a synthetic paragraph per candidate is constructed.
    Use actual native audit.packet/schema_for, not a second implementation of them.
    """
    contract.verify_packet(bundle,packet,route,protocol_hash,plans)
    index={r['id_evidencia']:r for r in packet['evidencias']}
    ids=list(index) if ids is None else ids
    contract.require(type(ids) is list and all(type(i) is str and i in index for i in ids) and len(set(ids))==len(ids),'Seleção diagnóstica inválida')
    rows=[]; blocks=[]; locations=[]
    for n,eid in enumerate(ids,1):
        r=index[eid]; loc=locator(r)
        raw={'trecho':r['texto'],'contrato_adaptativo':deepcopy(r),'localizador':deepcopy(loc), 'estado':'CANDIDATO_NAO_HOMOLOGADO'}
        blocks.append({'type':'paragraph','content':[{'type':'text','text':MARKER}]})
        rows.append({'secao_id':'teste','id':f'teste:{n}','texto_sha256':prov.digest(MARKER),'evidencias':[{'id':eid,'fonte_id':r['documento'],'tipo':'CANDIDATA_DIAGNOSTICA','proveniencia_evidencia':raw}]})
        locations.append({'id_evidencia':eid,**loc})
    if rows:
        native=audit.packet('teste',{'sections':[{'id':'teste','blocks':blocks}]},{'paragrafos':rows})
        schema=audit.schema_for(native)
        for p,eid in zip(native['paragrafos'],ids):
            ev=p['evidencias'][0]; r=index[eid]
            contract.require(ev['id']==eid and ev['literal']==r['texto'] and ev['proveniencia_evidencia']['contrato_adaptativo']==r and ev['identidade_aprovada']=={},'Consumidor nativo perdeu dados ou atribuiu aprovação')
    else:
        native=None; schema=None
    return {'versao':VERSION,'natureza':'SIMULACAO_ESTRUTURAL_NAO_PUBLICAVEL','rota':route,'hash_pacote':contract.digest(packet),'localizadores':locations,'auditoria_nativa_diagnostica':native,'schema_diagnostico':schema,'autorizadas_para_redacao':0,'handoff_nativo':False,'chamadas_api':0}


def validate_simulated_response(bundle, packet, route, protocol_hash, diagnostic, response, plans=(), ids=None):
    expected=preview(bundle,packet,route,protocol_hash,plans,ids)
    contract.require(diagnostic==expected and expected['auditoria_nativa_diagnostica'] is not None,'Diagnóstico ausente, obsoleto ou adulterado')
    result=audit.validate_response(response,expected['auditoria_nativa_diagnostica'])
    return {'natureza':'PARECER_SIMULADO_SEM_VALOR_DE_HOMOLOGACAO','resultado':result,'autorizadas_para_redacao':0,'handoff_nativo':False}
