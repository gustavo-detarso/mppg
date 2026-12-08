import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from academic_pipeline import scientific_workflow as w
from academic_pipeline import cli
from app_bundle.scripts.pipeline import prisma_consolidacao_reuso as cons

@pytest.fixture
def project(tmp_path):
    (tmp_path/'fontes').mkdir()
    (tmp_path/'candidatos.json').write_text('[{"id_registro":"a"}]')
    (tmp_path/'manifesto.json').write_text('[]')
    (tmp_path/'busca.toml').write_text('''[pipeline]\nexecutar_documento=false\n[pesquisa]\ntema="Educação"\nrecorte="Escolas"\nobjetivo="Avaliar"\npergunta_pesquisa="Como?"\n[busca_prisma]\ncriterios_inclusao=["Educação"]\ncriterios_exclusao=["Outros"]\n[openai]\nmodel="modelo-teste"\n[paths]\nresearch_prefix="estudo"\n''')
    d={'versao':1,'execucao':'teste','config':'busca.toml','candidatos':'candidatos.json','manifesto':'manifesto.json','fontes':'fontes','registros':1,'quotas':{'b1':1},'intervalos':{}}
    (tmp_path/'plano.json').write_text(json.dumps(d));return tmp_path

def args(project,*extra): return ['--projeto',str(project),'--plano','plano.json',*extra]
def wf(project): return w.Workflow(project,'plano.json')
def options(stage,**kw): return SimpleNamespace(**({'etapa':stage,'executar':False,'esperados':None,'confirmar_sha256':None,'responsavel':None,'todos':False,'id':None}|kw))

def test_native_route(project,capsys):
    assert cli.main(['cientifico',*args(project,'estado')])==0
    assert json.loads(capsys.readouterr().out)['inclusao_final']=='NAO_DECIDIDA_PELO_ORQUESTRADOR'
    assert not (project/'cientifico').exists()

def test_real_diagnostic(project):
    assert w.main(args(project,'pretriagem'))==0
    assert not (project/'cientifico').exists()

@pytest.mark.parametrize('stage',['consolidar','propor','aprovar','adquirir','avaliar','sintetizar'])
def test_missing_prerequisite(project,stage):
    with patch.object(w.subprocess,'run') as call:
        assert w.main(args(project,stage,'--executar',*(['--esperados','1'] if stage=='avaliar' else [])))==2
        call.assert_not_called()
    assert not (project/'cientifico').exists()

@pytest.mark.parametrize('key,value',[('execucao','../../a'),('fontes','..'),('registros',True),('quotas',{'b1':0}),('intervalos',{'x':[3,2,1]}),('config','/etc/passwd'),('versao',True)])
def test_bad_plan(project,key,value):
    p=project/'plano.json';d=json.loads(p.read_text());d[key]=value;p.write_text(json.dumps(d))
    with pytest.raises(ValueError): wf(project)

def test_symlink(project):
    (project/'candidatos.json').unlink();(project/'candidatos.json').symlink_to(project/'manifesto.json')
    with pytest.raises(ValueError):wf(project)

def test_immutable_plan(project):
    x=wf(project)
    with x.lock(): pass
    (project/'candidatos.json').write_text('[]')
    with pytest.raises(ValueError,match='alterados'):wf(project)

def test_concurrent_lock(project):
    x=wf(project)
    with x.lock():
        with pytest.raises(ValueError,match='Outra etapa'): 
            with wf(project).lock(): pass

def test_pretriage_route(project):
    x=wf(project);cmd,_=x.command(options('pretriagem',executar=True))
    assert cmd[2].endswith('prisma_pretriagem_reuso') and cmd[-1]=='--execute'
    assert cmd[cmd.index('--limit')+1]=='1'
    with patch.object(w.subprocess,'run',return_value=SimpleNamespace(returncode=7)):
        assert w.main(args(project,'pretriagem','--executar'))==7
    assert wf(project).state()['etapas']['pretriagem']=='SEM_ARTEFATO'

def seed_consolidation(project):
    x=wf(project)
    with x.lock():
        out=x.path('consolidacao');out.mkdir()
        r={k:'' for k in cons.REVIEW_FIELDS};r.update(id_registro='a',titulo='Estudo científico',recomendacao_ia='PRIORIDADE_ALTA',bloco_id='b1',escore_aderencia_ia='90',resumo='Resumo',autorizar_aquisicao='PENDENTE',**cons.HUMAN);r['url_pdf_aberto']='https://example.org/a.pdf'
        cons.write(out/'consolidacao.json',{'registros':[r],'candidatos_originais':[dict(r,tipo_publicacao='article')],'fontes_locais':[],'auditoria':{'registros':1}})
        cons.csv_write(out/'revisao_aquisicao.csv',[{k:cons.safe_cell(r.get(k,'')) for k in cons.REVIEW_FIELDS}],cons.REVIEW_FIELDS)
    return x

def test_real_proposal_approval_and_acquisition_diagnostic(project):
    x=seed_consolidation(project)
    assert w.main(args(project,'propor'))==0 and not x.path('proposta').exists()
    assert w.main(args(project,'propor','--executar'))==0
    assert w.main(args(project,'aprovar'))==0 and not x.path('autorizacao').exists()
    prop=x.path('proposta/proposta.json');digest=w.sha(prop)
    assert w.main(args(project,'aprovar','--executar','--confirmar-sha256','bad','--responsavel','Revisor','--todos'))==2
    assert not x.path('autorizacao').exists()
    assert w.main(args(project,'aprovar','--executar','--confirmar-sha256',digest,'--responsavel','Revisor'))==2
    assert w.main(args(project,'aprovar','--executar','--confirmar-sha256',digest,'--responsavel','Revisor','--id','a'))==0
    q=json.loads(x.path('autorizacao/fila_aquisicao.json').read_text());assert q['incluir_final']=='PENDENTE' and q['download_executado'] is False
    assert w.main(args(project,'adquirir'))==0 and not x.path('aquisicao').exists()
    assert x.state()['etapas']['aprovar']=='ARTEFATO_PRESENTE_REQUER_VALIDACAO'
    review=x.path('autorizacao/revisao_autorizada.csv');review.write_text('adulterado')
    assert w.main(args(project,'adquirir','--executar'))==2

def test_no_synthesis_on_partial_eval(project):
    x=seed_consolidation(project);out=x.path('avaliacao');out.mkdir();(out/'fingerprint.json').write_text('{"documentos":[{},{}]}');(out/'evidencias_001.json').write_text('[]')
    assert w.main(args(project,'sintetizar','--executar'))==2

def test_synthesis_routes_full_count(project):
    x=seed_consolidation(project);out=x.path('avaliacao');out.mkdir();x.checkpoint_store().mkdir(mode=0o700);(out/'fingerprint.json').write_text(json.dumps({'documentos':[{},{}],'checkpoint_protocol':w.prov.PROTOCOL}));(out/'evidencias_002.json').write_text('[]');(out/'revisao_002.csv').write_text('')
    cmd,_=x.command(options('sintetizar'));assert cmd[2].endswith('prisma_sintese_reuso');assert cmd[cmd.index('--expected')+1]=='2';assert '--execute' not in cmd

def test_existing_unbound_output(project):
    x=wf(project);x.out.mkdir(parents=True);(x.out/'existing').write_text('preserve')
    with pytest.raises(ValueError,match='sem plano'):wf(project)
