"""R13-F.4A: exclusively synthetic, non-publishable selective correction trial.
Uses the native audit contract; never invokes the live transport or grants approval.
"""
from copy import deepcopy
import unicodedata
from . import evidence_contract as e, adapter, writing_preview as wp
from .consumer_preview import locator
from academic_pipeline import scientific_semantic_audit as audit
from app_bundle.scripts.pipeline import scientific_provenance as prov
from app_bundle.scripts.pipeline.document_model import AcademicDocument

VERSION='r13f-4a-v1'
NATURE='ENSAIO_SINTETICO_NAO_PUBLICAVEL'
ROUTE='REVISAO_SISTEMATIZADA_PESQUISADOR_UNICO'
PIN='a'*64
# All numbers and studies below are deliberately invented test fixtures.
SOURCES=(('fixture_associacao','Em uma amostra fictícia de cem registros, a exposição esteve associada ao desfecho. O desenho observacional não permite estabelecer causalidade.'),('fixture_estimativa','No cenário inteiramente simulado, a estimativa central foi de dez por cento. A amostra não representa a população e não permite generalização.'),('fixture_limite','O relatório fictício informa que não houve avaliação de mortalidade. O desfecho medido foi apenas a frequência de consultas.'),('fixture_qualidade','A revisão fictícia encontrou resultados divergentes entre os dois grupos. Não foi possível estabelecer um efeito uniforme.'),('fixture_controle','No exercício sintético, foram analisados vinte registros. A descrição não pretende representar dados de qualquer estudo real.'))
ORIGINAL=('A exposição causou o desfecho.','O efeito foi de cinquenta por cento em toda a população.','O relatório demonstrou redução da mortalidade.','Os resultados foram uniformes nos grupos.','Foram analisados vinte registros no exercício sintético.')
CORRECTED=('A exposição esteve associada ao desfecho, sem demonstração de causalidade.','A estimativa central simulada foi de dez por cento, sem possibilidade de generalização.','O relatório avaliou a frequência de consultas, não a mortalidade.','Os resultados foram divergentes e não demonstraram um efeito uniforme.',ORIGINAL[4])
TYPES=('SEM_SUPORTE','INCOMPATIBILIDADE','ATRIBUICAO','INCOMPATIBILIDADE')

def fixture():
    inputs=[]
    for n,(name,txt) in enumerate(SOURCES,1):
        b=adapter.prepare_document({'id':name,'sha256':prov.digest({'fixture':name,'texto':txt}),'paginas':[{'pagina_pdf':1,'pagina_editorial':n,'texto':txt}]})
        inputs.append({'bundle':b,'packet':e.prepare(b,ROUTE,PIN),'plans':[]})
    idx=wp.index_candidates(inputs,ROUTE,PIN)['evidencias']; ids=list(idx)
    e.require(len(ids)==5,'Fixture alterada')
    blocks=[]; rows=[]
    for n,(eid,text) in enumerate(zip(ids,ORIGINAL),1):
        r=idx[eid]; key=r['documento']; loc=locator(r)
        blocks.append({'type':'paragraph','content':[{'type':'text','text':text},{'type':'citation','keys':[key],'prefix':' ','suffix':' — p. '+loc['localizador_editorial_preliminar']}]})
        rows.append({'id':f'teste:{n}','secao_id':'teste','ordem':n,'texto_sha256':prov.digest(text),'natureza_afirmacao_declarada':'NAO_DECLARADA','evidencias':[{'id':eid,'fonte_id':key,'tipo':'CANDIDATA_DIAGNOSTICA','proveniencia_evidencia':{'trecho':r['texto'],'contrato_adaptativo':deepcopy(r),'localizador':loc}}]})
    doc=AcademicDocument.model_validate({'metadata':{'titulo':'Ensaio sintético não publicável','autor':'Fixture sintética','instituicao':'Fixture','programa':'','curso':'','nota_capa':'Não constitui pesquisa.'},'sections':[{'id':'teste','title':'Teste sintético','blocks':blocks}]}).model_dump(mode='json')
    trace={'natureza':NATURE,'paragrafos':rows,'autorizadas_para_redacao':0,'handoff_nativo':False}
    return doc,trace

def packets(doc,trace):return [audit.packet(s['id'],doc,trace) for s in doc['sections']]
def identity(doc,trace):return prov.digest({'documento':doc,'rastreabilidade':trace,'pacotes':packets(doc,trace)})
def report(doc,trace,responses):
    ps=packets(doc,trace); e.require(type(responses) is dict and set(responses)=={p['secao_id'] for p in ps},'Relatório incompleto')
    return {'versao':1,'entrada_sha256':identity(doc,trace),'estado':'RESOLUCAO_HUMANA_PENDENTE','natureza':trace.get('natureza',NATURE),'secoes':[{'secao_id':p['secao_id'],'resposta':audit.validate_response(responses[p['secao_id']],p)} for p in ps]}

def verify_report(doc,trace,r):
    e.require(type(r) is dict and type(r.get('secoes')) is list,'Relatório inválido')
    rs={s['secao_id']:s['resposta'] for s in r['secoes']}
    e.require(len(rs)==len(r['secoes']) and r==report(doc,trace,rs),'Relatório obsoleto ou adulterado')

def rows(r):return {p['paragrafo_id']:p for s in r['secoes'] for p in s['resposta']['paragrafos']}

def prose(text):
    e.require(type(text) is str and text.strip() and any(c.isalpha() for c in text),'Prosa vazia')
    # Conservative diagnostic grammar; the native grammar is checked separately on Debian.
    for form in (text,unicodedata.normalize('NFKC',text)):
        e.require(all(c in ' .,;:!?–—-’“”%' or unicodedata.category(c)[0] in 'LM' or unicodedata.category(c)=='Nd' for c in form),'Sintaxe reservada')
        compact=''.join(form.casefold().split())
        e.require(not any(x in compact for x in ('doi:','http:','https:','www.')),'Identificador externo')


def propose(doc,trace,r,changes):
    verify_report(doc,trace,r); original={p['id']:p for s in packets(doc,trace) for p in s['paragrafos']}; rr=rows(r)
    e.require(type(changes) is list and changes,'Plano vazio'); seen=set()
    for c in changes:
        e.exact(c,'paragrafo_id texto_anterior_sha256 texto'); i=c['paragrafo_id']
        e.require(type(i) is str and i in original and i not in seen and rr[i]['classificacao']!='SUSTENTADO','Alvo fora dos achados ou repetido'); seen.add(i)
        e.require(c['texto_anterior_sha256']==prov.digest(original[i]['texto']) and c['texto']!=original[i]['texto'],'Alteração obsoleta ou sem progresso'); prose(c['texto'])
    return {'entrada_sha256':identity(doc,trace),'relatorio_sha256':prov.digest(r),'alteracoes':deepcopy(changes)}


def candidate(doc,trace,r,plan):
    e.require(plan==propose(doc,trace,r,plan['alteracoes']),'Plano adulterado'); d,t=deepcopy(doc),deepcopy(trace); changes={c['paragrafo_id']:c['texto'] for c in plan['alteracoes']}
    for s in d['sections']:
        for n,b in enumerate(s['blocks'],1):
            i=f"{s['id']}:{n}"
            if i in changes:b['content'][0]['text']=changes[i]
    for p in t['paragrafos']:
        if p['id'] in changes:p['texto_sha256']=prov.digest(changes[p['id']]);p['interpretacao_semantica']='PENDENTE_REAUDITORIA'
    e.require(AcademicDocument.model_validate(d).model_dump(mode='json')==d,'Documento inválido')
    return d,t


def selective_packets(doc,trace,plan):
    ids={c['paragrafo_id'] for c in plan['alteracoes']}
    return [{'secao_id':p['secao_id'],'paragrafos':[x for x in p['paragrafos'] if x['id'] in ids]} for p in packets(doc,trace) if any(x['id'] in ids for x in p['paragrafos'])]


def reaudited(doc,trace,r,plan,answers):
    d,t=candidate(doc,trace,r,plan); ps=selective_packets(d,t,plan)
    e.require(type(answers) is dict and set(answers)=={p['secao_id'] for p in ps},'Reauditoria incompleta')
    changed={x['paragrafo_id']:x for p in ps for x in audit.validate_response(answers[p['secao_id']],p)['paragrafos']}
    before={p['id']:p for s in packets(doc,trace) for p in s['paragrafos']}; after={p['id']:p for s in packets(d,t) for p in s['paragrafos']}
    e.require(all(before[i]==after[i] for i in before if i not in changed),'Parágrafo não revisado alterado')
    e.require(all(before[i]['evidencias']==after[i]['evidencias'] and before[i]['conteudo_canonico'][1:]==after[i]['conteudo_canonico'][1:] for i in before),'Fonte ou citação alterada')
    previous=rows(r); new={**previous,**changed}; rr=report(d,t,{p['secao_id']:{'paragrafos':[new[x['id']] for x in p['paragrafos']]} for p in packets(d,t)})
    # Qualitative test gate: all altered paragraphs must receive a clean simulated audit.
    accepted=all(x['classificacao']=='SUSTENTADO' for x in changed.values())
    return {'versao':VERSION,'natureza':NATURE,'estado':'CANDIDATO_REAUDITADO_NAO_HOMOLOGADO' if accepted else 'BLOQUEADO_REAUDITORIA','entrada_sha256':identity(doc,trace),'proposta_sha256':prov.digest(plan),'candidato_sha256':identity(d,t),'relatorio_reauditado_sha256':prov.digest(rr),'alterados':sorted(changed),'preservados':sorted(set(before)-set(changed)),'documento':d if accepted else deepcopy(doc),'rastreabilidade':t if accepted else deepcopy(trace),'relatorio':rr if accepted else deepcopy(r),'autorizadas_para_redacao':0,'handoff_nativo':False,'chamadas_api_reais':0}


def initial_answers(doc,trace):
    ps=packets(doc,trace)[0]['paragrafos']; out=[]
    for n,p in enumerate(ps):
        finding=[] if n==4 else [{'tipo':TYPES[n],'trecho_paragrafo':p['texto'],'justificativa':'Achado programado do cenário sintético.','evidencias':[p['evidencias'][0]['id']]}]
        out.append({'paragrafo_id':p['id'],'classificacao':'REVISAR' if finding else 'SUSTENTADO','justificativa':'Parecer simulado inicial.','achados':finding})
    return {'teste':{'paragrafos':out}}

def fixture_changes(doc,trace):
    ps=packets(doc,trace)[0]['paragrafos']; return [{'paragrafo_id':p['id'],'texto_anterior_sha256':prov.digest(p['texto']),'texto':CORRECTED[n]} for n,p in enumerate(ps) if n!=4]

def fixture_reaudit(doc,trace,plan):
    return {p['secao_id']:{'paragrafos':[{'paragrafo_id':x['id'],'classificacao':'SUSTENTADO','justificativa':'Parecer favorável programado, não comprova correção semântica.','achados':[]} for x in p['paragrafos']]} for p in selective_packets(doc,trace,plan)}
