"""D1: aprovação explícita, evidências e revalidação offline das rodadas."""
import copy
import json
from unittest.mock import Mock, patch
import pytest
from academic_pipeline import scientific_workflow as w, scientific_corpus as c
from app_bundle.scripts.pipeline import prisma_avaliacao_reuso as av, prisma_sintese_reuso as sy
from test_m03c1_scientific_workflow import project, args
from test_m03c4_incremental_workflow import seed, acquire, dispatch, child, argv
from test_m03a22_proveniencia import PAGE, EVIDENCE, synth_result

META={'titulo':'Título editorial confirmado','autores':['Autor, A.'],'ano':'2024','tipo':'article','paginas_editoriais':'SEM_FOLIO'}

@pytest.fixture
def ready(project):
    seed(project); acquire(project); name=child(project); x=acquire(project,name)
    fake=Mock();fake.with_options.return_value=fake
    with patch.object(w.subprocess,'run',side_effect=dispatch),patch.object(av,'extract',return_value=[PAGE]),patch('academic_pipeline.default_runtime.make_client',return_value=(fake,'modelo-teste')),patch.object(av,'request',side_effect=lambda *a:copy.deepcopy(EVIDENCE)),patch.object(sy,'request',side_effect=lambda client,model,cfg,packet,rejected:synth_result(packet)):
        assert w.main(argv(project,name,'avaliar','--esperados','2','--executar'))==0
        assert w.main(argv(project,name,'sintetizar','--executar'))==0
    with patch.object(av,'extract',return_value=[PAGE]),patch('academic_pipeline.default_runtime.make_client',side_effect=AssertionError('API proibida')):
        yield x,name


def decisions(p):
    d=c.template(p)
    d['decisoes'][0].update(decisao='INCLUIR',justificativa='Conferido',metadados=copy.deepcopy(META),evidencias=[p['documentos'][0]['evidencias'][0]['id_evidencia']])
    d['decisoes'][1].update(decisao='EXCLUIR',justificativa='Não atende aos critérios')
    return d


def prepare(x,name):
    assert w.main(argv(x.root,name,'revisar-corpus','--executar'))==0
    p=av.read(x.path('corpus/proposta.json'));d=decisions(p)
    f=x.root/'decisoes.json';f.write_text(json.dumps(d,ensure_ascii=False))
    return p,d,f


def approve(x,name,f,*extra):
    return w.main(argv(x.root,name,'aprovar-corpus','--decisoes',f.name,'--executar','--responsavel','Pesquisador','--confirmar-sha256',w.sha(x.path('corpus/proposta.json')),'--decisoes-sha256',w.sha(f),*extra))


def test_full_approval_and_readonly(ready):
    x,name=ready
    assert w.main(argv(x.root,name,'revisar-corpus'))==0
    assert not x.path('corpus').exists()
    p,d,f=prepare(x,name)
    assert w.main(argv(x.root,name,'aprovar-corpus','--decisoes',f.name))==0
    assert not x.path('corpus/corpus_aprovado.json').exists()
    assert approve(x,name,f)==0
    target=x.path('corpus/corpus_aprovado.json');h=w.sha(target);out=av.read(target)
    assert out['contagens']=={'avaliados_externos':2,'incluidos_externos':1,'excluidos_externos':1,'locais_obrigatorios':0,'evidencias_autorizadas':1}
    assert out['aprovacao']['decisoes_sha256']==w.sha(f)
    assert out['incluidos'][0]['evidencias'][0]['trecho']==PAGE['texto']
    assert w.main(argv(x.root,name,'corpus'))==0
    assert x.state()['inclusao_final']=='ARTEFATO_APROVADO_PRESENTE_REQUER_VALIDACAO'
    assert out['incluidos'][0]['evidencias'][0]['autorizacao_redacao']=='AUTORIZADA_PELO_RESPONSAVEL'
    assert approve(x,name,f)==0 and w.sha(target)==h
    assert av.read(x.path('corpus/modelo_decisoes.json'))['decisoes'][0]['decisao']=='PENDENTE'


@pytest.mark.parametrize('kind',['pending','missing','duplicate','foreign','no_justification','bad_metadata','wrong_evidence','repeated_evidence','empty_evidence','all_excluded','excluded_evidence','wrong_digest','non_substantive','mandatory'])
def test_decision_contract(ready,kind):
    x,_=ready;p=c.proposal(x);d=decisions(p);r=d['decisoes'][0]
    if kind=='pending':r['decisao']='PENDENTE'
    elif kind=='missing':d['decisoes'].pop()
    elif kind=='duplicate':d['decisoes'][1]['id']=r['id']
    elif kind=='foreign':r['id']='missing'
    elif kind=='no_justification':r['justificativa']=' '
    elif kind=='bad_metadata':r['metadados']['ano']='ano desconhecido'
    elif kind=='wrong_evidence':r['evidencias']=[p['documentos'][1]['evidencias'][0]['id_evidencia']]
    elif kind=='repeated_evidence':r['evidencias']*=2
    elif kind=='empty_evidence':r['evidencias']=[]
    elif kind=='all_excluded':r.update(decisao='EXCLUIR',metadados={},evidencias=[])
    elif kind=='excluded_evidence':d['decisoes'][1]['evidencias']=['E002-001']
    elif kind=='wrong_digest':d['proposta_digest']='0'*64
    elif kind=='non_substantive':p['documentos'][0]['evidencias'][0]['elegivel']=False;d['proposta_digest']=c.digest(p)
    elif kind=='mandatory':p['documentos'][1]['documento']['origem']='OBRIGATORIA_LOCAL';d['proposta_digest']=c.digest(p)
    with pytest.raises(ValueError):c.finalize(p,d,'Pesquisador')


@pytest.mark.parametrize('path',['sintese/documento_001.json','sintese/recomendacoes_002.json','avaliacao/001/paginas.json','avaliacao/evidencias_002.json','aquisicao/0001.json'])
def test_tampering_refused(ready,path):
    x,name=ready;p,d,f=prepare(x,name)
    target=x.path(path);target.write_text('{}')
    assert approve(x,name,f)==2
    assert not x.path('corpus/corpus_aprovado.json').exists()


def test_wrong_hash_and_no_overwrite(ready):
    x,name=ready;p,d,f=prepare(x,name)
    assert approve(x,name,f,'--decisoes-sha256','0'*64)==2
    assert approve(x,name,f)==0
    target=x.path('corpus/corpus_aprovado.json');h=w.sha(target)
    d['decisoes'][0]['justificativa']='Nova decisão';f.write_text(json.dumps(d))
    assert approve(x,name,f)==2 and w.sha(target)==h


def test_approved_tamper_refused(ready):
    x,name=ready;p,d,f=prepare(x,name);assert approve(x,name,f)==0
    target=x.path('corpus/corpus_aprovado.json');v=av.read(target);v['contagens']['incluidos_externos']=99;target.write_text(json.dumps(v))
    assert w.main(argv(x.root,name,'corpus'))==2


def test_duplicate_json_key():
    with pytest.raises(ValueError):c.read_decisions(b'{"a":1,"a":2}')


def test_chapter_requires_book():
    with pytest.raises(ValueError):c.metadata(dict(META,tipo='incollection'))
