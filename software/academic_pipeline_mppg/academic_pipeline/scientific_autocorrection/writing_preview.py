"""F.2B.2: multi-document candidate selection and lossless diagnostic trace.
Never creates a productive corpus, approved evidence, or final article.
The native writer is only invoked for explicitly synthetic prose and citation identities.
"""
from copy import deepcopy
from . import evidence_contract as e
from .consumer_preview import locator
from app_bundle.scripts.pipeline import scientific_provenance as prov

VERSION='r13f-2b2-v1'
MARKER='Parágrafo sintético para teste técnico. Não constitui afirmação científica.'
NATURE='DIAGNOSTICO_SINTETICO_NAO_PUBLICAVEL'


def index_candidates(inputs, route, protocol_hash):
    """Each input must carry the source bundle, packet, and exact replay plans."""
    e.require(type(inputs) is list and inputs,'Corpus candidato vazio')
    docs=set(); idx={}; packets=[]
    for item in inputs:
        e.exact(item,'bundle packet plans')
        b,p,plans=item['bundle'],item['packet'],item['plans']
        e.require(type(plans) is list,'Planos inválidos')
        e.verify_packet(b,p,route,protocol_hash,plans)
        doc=b['documento']; e.require(doc not in docs,'Documento duplicado'); docs.add(doc)
        packets.append({'documento':doc,'hash_pacote':e.digest(p)})
        for row in p['evidencias']:
            eid=row['id_evidencia']; e.require(eid not in idx,'Evidência duplicada')
            idx[eid]=deepcopy(row)
    return {'versao':VERSION,'natureza':NATURE,'rota':route,'protocolo_sha256':protocol_hash,'pacotes':packets,'evidencias':idx,'autorizadas_para_redacao':0,'handoff_nativo':False}


def selection(inputs,route,protocol_hash,specs):
    idx=index_candidates(inputs,route,protocol_hash)
    e.require(type(specs) is list and specs,'Seções ausentes')
    seen=set(); sections=[]
    for s in specs:
        e.exact(s,'id evidencias')
        import re
        sid=s['id']; ids=s['evidencias']
        e.require(type(sid) is str and re.fullmatch('[A-Za-z0-9_-]+',sid) and sid not in seen,'Seção inválida ou duplicada'); seen.add(sid)
        e.require(type(ids) is list and ids and all(type(i) is str and i in idx['evidencias'] for i in ids) and len(set(ids))==len(ids),'Seleção inválida')
        sections.append({'id':sid,'evidencias':deepcopy(ids)})
    return {'versao':VERSION,'natureza':NATURE,'hash_indice':e.digest(idx),'rota':route,'protocolo_sha256':protocol_hash,'secoes':sections,'autorizadas_para_redacao':0,'handoff_nativo':False}


def trace(inputs,route,protocol_hash,specs,selected,responses):
    e.require(selected==selection(inputs,route,protocol_hash,specs),'Seleção obsoleta ou adulterada')
    idx=index_candidates(inputs,route,protocol_hash)['evidencias']
    e.require(type(responses) is dict and set(responses)=={s['id'] for s in specs},'Resposta incompleta ou excedente')
    out=[]
    for s in specs:
        sid=s['id']; value=responses[sid]; e.exact(value,'paragrafos')
        paragraphs=value['paragrafos']; e.require(type(paragraphs) is list and paragraphs,'Parágrafos ausentes')
        for n,p in enumerate(paragraphs,1):
            e.exact(p,'texto evidencias natureza_afirmacao')
            e.require(p['texto']==MARKER and p['natureza_afirmacao']=='NAO_DECLARADA','Somente prosa sintética fixa permitida')
            ids=p['evidencias']; e.require(type(ids) is list and ids and all(type(i) is str and i in s['evidencias'] for i in ids) and len(set(ids))==len(ids),'Evidência fora da seção ou repetida')
            sources=[]
            for i in ids:
                row=idx[i]
                sources.append({'id':i,'fonte_id':row['documento'],'tipo':'CANDIDATA_DIAGNOSTICA','proveniencia_evidencia':{'trecho':row['texto'],'contrato_adaptativo':deepcopy(row),'localizador':locator(row)}})
            out.append({'id':f'{sid}:{n}','secao_id':sid,'ordem':n,'texto_sha256':prov.digest(MARKER),'natureza_afirmacao_declarada':'NAO_DECLARADA','evidencias':sources})
    return {'versao':VERSION,'natureza':NATURE,'hash_selecao':e.digest(selected),'hash_respostas':e.digest(responses),'paragrafos':out,'autorizadas_para_redacao':0,'handoff_nativo':False}


def verify_trace(inputs,route,protocol_hash,specs,selected,responses,saved):
    e.require(saved==trace(inputs,route,protocol_hash,specs,selected,responses),'Rastreabilidade divergente'); return True


def native_diagnostic(inputs,route,protocol_hash,specs,selected,responses):
    """Exercise actual native functions; output metrics only, never a draft/BibTeX file.
    Synthetic bibliographic identity is segregated from real source provenance.
    Requires complete native environment (no fallback or mocks).
    """
    from academic_pipeline import scientific_corpus as corpus, scientific_writing as writer, scientific_semantic_audit as audit
    t=trace(inputs,route,protocol_hash,specs,selected,responses)
    idx=index_candidates(inputs,route,protocol_hash)['evidencias']
    used={i for s in specs for p in responses[s['id']]['paragrafos'] for i in p['evidencias']}
    native={}
    for i in sorted(used):
        row=idx[i]; key='diagnostico-'+e.digest(row['documento']); loc=locator(row)
        meta=corpus.metadata({'titulo':'Fixture exclusivamente sintética','autores':['Autor sintético'],'ano':'s.d.','tipo':'misc','paginas_editoriais':'NAO_CONFIRMADA'})
        # Native citation locator may take the joined folios, only when complete.
        native[i]={'fonte':key,'metadados_aprovados':meta,'evidencia':{'trecho':row['texto'],'pagina_editorial':loc['localizador_editorial_preliminar'],'contrato_adaptativo':deepcopy(row)}}
    sections=[]
    for s in specs:
        ns={**s,'titulo':'Diagnóstico técnico não publicável'}
        v=writer.validate_section(responses[s['id']],ns,native)
        section=writer.section_from_response(v,ns,native); sections.append(section)
        for p,block in zip(v['paragrafos'],section['blocks']):
            actual=[(x['keys'],x['suffix']) for x in block['content'] if x['type']=='citation']
            expected=[]
            for i in p['evidencias']:
                loc=native[i]['evidencia']['pagina_editorial']; pair=([writer.bibliographic_key(native[i]['fonte'])],' — p. '+loc if loc else '')
                if pair not in expected: expected.append(pair)
            e.require(actual==expected,'Citações nativas divergentes')
    # Only synthetic records, never publishable bibliography.
    keys=sorted({writer.bibliographic_key(x['fonte']) for x in native.values()})
    bib=writer.approved_bibliography(native,keys)
    e.require(all(k in bib for k in keys),'Bibliografia sintética incompleta')
    for s in specs:
        pack=audit.packet(s['id'],{'sections':sections},t)
        rows=[r for r in t['paragrafos'] if r['secao_id']==s['id']]
        for p,r in zip(pack['paragrafos'],rows):
            for x,y in zip(p['evidencias'],r['evidencias']):
                e.require(x['literal']==y['proveniencia_evidencia']['trecho'] and x['proveniencia_evidencia']==y['proveniencia_evidencia'] and x['identidade_aprovada']=={},'Perda de proveniência ou aprovação indevida')
    return {'versao':VERSION,'natureza':NATURE,'secoes':len(sections),'paragrafos':len(t['paragrafos']),'evidencias_distintas':len(used),'citacoes_sinteticas':sum(sum(x['type']=='citation' for x in b['content']) for s in sections for b in s['blocks']),'chaves_sinteticas':len(keys),'hash_rastreabilidade':e.digest(t),'autorizadas_para_redacao':0,'handoff_nativo':False,'chamadas_api':0}
