"""Rodadas incrementais: aquisição, evidências, cache e balanço sem IA real."""
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import pytest
from academic_pipeline import scientific_workflow as w
from academic_pipeline import scientific_incremental as inc
from app_bundle.scripts.pipeline import prisma_aquisicao_reuso as acq
from app_bundle.scripts.pipeline import prisma_consolidacao_reuso as cons
from app_bundle.scripts.pipeline import prisma_avaliacao_reuso as av
from app_bundle.scripts.pipeline import prisma_sintese_reuso as sy
from test_m03c1_scientific_workflow import project, args, wf, options
from test_prisma_aquisicao_reuso import row
from test_m03a22_proveniencia import EVIDENCE, PAGE, synth_result


def seed(project, rows=None):
    rows=rows or [row('a',99),row('b',98),row('c',97)]
    data=json.loads((project/'plano.json').read_text());data['registros']=len(rows)
    (project/'plano.json').write_text(json.dumps(data))
    x=wf(project)
    with x.lock():
        out=x.path('consolidacao');out.mkdir()
        cons.write(out/'consolidacao.json',{'registros':rows,'candidatos_originais':[dict(r,tipo_publicacao='article') for r in rows],'fontes_locais':[], 'auditoria':{'registros':len(rows),'fingerprint':{'config_sha256':w.sha(x.paths['config'])}}})
        cons.csv_write(out/'revisao_aquisicao.csv',[{k:cons.safe_cell(r.get(k,'')) for k in cons.REVIEW_FIELDS} for r in rows],cons.REVIEW_FIELDS)
    return x


def argv(project, name, stage,*rest):
    return ['--projeto',str(project),'--plano',name,stage,*rest]


def fake_acquire(item,i,out,email=''):
    out.mkdir();pdf=out/'001.pdf';pdf.write_bytes(('pdf-'+item['id_registro']).encode())
    url=item['candidato']['url_pdf_aberto']
    return {'id_registro':item['id_registro'],'responsavel':item['responsavel'],'link_pdf_autorizado':url,'link_pdf_utilizado':url,'status':inc.STATUS[0],'pdf_path':str(pdf.resolve()),'sha256':w.sha(pdf),'paginas':1,'incluir_final':'PENDENTE','decisao_texto_completo':'PENDENTE'}


def dispatch(cmd,**kw):
    with patch.object(sys,'argv',[cmd[2],*cmd[3:]]):
        (av.main if 'avaliacao' in cmd[2] else sy.main if 'sintese' in cmd[2] else acq.main)()
    return SimpleNamespace(returncode=0)


def acquire(project,name='plano.json'):
    x=w.Workflow(project,name)
    with patch.object(w.subprocess,'run',side_effect=dispatch),patch.object(acq,'acquire_one',side_effect=fake_acquire):
        assert w.main(argv(project,name,'propor','--executar'))==0
        assert w.main(argv(project,name,'aprovar','--executar','--responsavel','Revisor','--todos','--confirmar-sha256',w.sha(x.path('proposta/proposta.json'))))==0
        assert w.main(argv(project,name,'adquirir','--executar'))==0
    return w.Workflow(project,name)


def child(project, previous='plano.json', name='complementar.json', execution='complementar', **kwargs):
    d=json.loads((project/previous).read_text());d.update(execucao=execution,incremental_de=previous,**kwargs)
    (project/name).write_text(json.dumps(d));return name


def test_real_rounds_and_cache(project):
    x=seed(project);x=acquire(project)
    old={p.relative_to(x.out):w.sha(p) for p in x.out.rglob('*') if p.is_file()}
    cfg={'model':'modelo-teste'};fake=Mock();fake.with_options.return_value=fake
    with patch.object(w.subprocess,'run',side_effect=dispatch),patch.object(av,'extract',return_value=[PAGE]),patch('academic_pipeline.default_runtime.make_client',return_value=(fake,cfg['model'])),patch.object(av,'request',side_effect=lambda *a:copy.deepcopy(EVIDENCE)) as ev,patch.object(sy,'request',side_effect=lambda client,model,cfg,packet,rejected:synth_result(packet)) as syn:
        assert w.main(args(project,'avaliar','--esperados','1','--executar'))==0
        assert w.main(args(project,'sintetizar','--executar'))==0
        assert (ev.call_count,syn.call_count)==(1,1)
        name=child(project);y=acquire(project,name)
        assert y.base_files()==x.base_files()
        assert [r['id_registro'] for r in cons.read(y.path('proposta/proposta.json'))['selecionados']]==['b']
        assert w.main(argv(project,name,'avaliar','--esperados','2','--executar'))==0
        assert w.main(argv(project,name,'sintetizar','--executar'))==0
        assert (ev.call_count,syn.call_count)==(2,2)
        assert [d['id'] for d in av.read(y.path('avaliacao/fingerprint.json'))['documentos']]==['a','b']
        assert y.balance()['textos_procurados']==2 and y.balance()['incluidos_final'] is None
        assert y.balance()['pdf_recuperado_para_revisao']==2
        assert all(w.sha(x.out/p)==h for p,h in old.items())
        assert y.checkpoint_store()==x.checkpoint_store()


def test_three_rounds(project):
    seed(project);acquire(project);a=child(project);acquire(project,a)
    b=child(project,a,'terceira.json','terceira');z=acquire(project,b)
    assert z.balance()['rodadas']==['teste','complementar','terceira']
    assert z.balance()['textos_procurados']==3
    assert z.balance()['nao_autorizados_nestas_rodadas']==0
    assert z.balance()['textos_completos_avaliados'] is None


def test_excludes_duplicates_and_doi(project):
    x=seed(project,[row('a',99,doi='10.1234/x',possiveis_duplicatas='b'),row('b',98),row('c',97,doi='10.1234/x'),row('d',96)])
    x=acquire(project);n=child(project);y=acquire(project,n)
    assert [r['id_registro'] for r in cons.read(y.path('proposta/proposta.json'))['selecionados']]==['d']


@pytest.mark.parametrize('kind',['pdf','result','queue','base','review','plan'])
def test_prior_tampering_after_child_seal(project,kind):
    seed(project);x=acquire(project);n=child(project);y=w.Workflow(project,n)
    with y.lock(): pass
    paths={'pdf':x.path('aquisicao/0001/001.pdf'),'result':x.path('aquisicao/0001.json'),'queue':x.path('autorizacao/fila_aquisicao.json'),'base':x.base_files()[0],'review':x.base_files()[1],'plan':x.plan}
    p=paths[kind];p.write_bytes(p.read_bytes()+b' ')
    with pytest.raises(ValueError):w.Workflow(project,n)


def test_incomplete_prior_refused(project):
    seed(project);x=acquire(project);x.path('aquisicao/0001.json').unlink();n=child(project)
    with pytest.raises(ValueError,match='incompleta'):w.Workflow(project,n)
    assert not (project/'cientifico/complementar').exists()


@pytest.mark.parametrize('change',[{'registros':999},{'intervalos':{'l':[1,2,3]}},{'execucao':'teste'}])
def test_incompatible_child(project,change):
    seed(project);acquire(project);n=child(project);p=project/n;d=json.loads(p.read_text());d.update(change);p.write_text(json.dumps(d))
    with pytest.raises(ValueError):w.Workflow(project,n)


def test_cycle(project):
    n=child(project);p=project/'plano.json';d=json.loads(p.read_text());d['incremental_de']=n;p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='Ciclo'):w.Workflow(project,n)


def test_child_readonly_and_no_retriage(project,capsys):
    seed(project);x=acquire(project);n=child(project);capsys.readouterr()
    assert w.main(argv(project,n,'estado'))==0
    data=json.loads(capsys.readouterr().out);assert data['incremental']['ids_ja_autorizados']==['a']
    assert 'pretriagem' not in data['etapas']
    for stage in ('pretriagem','consolidar'):
        assert w.main(argv(project,n,stage,'--executar'))==2
    assert not (project/'cientifico/complementar').exists()


def test_failure_counts_not_inclusions(project):
    seed(project);x=acquire(project);p=x.path('aquisicao/0001.json');r=cons.read(p);r['status']='NAO_RECUPERADO';p.write_text(json.dumps(r))
    n=child(project);y=acquire(project,n);r=cons.read(y.path('aquisicao/0001.json'));r['status']='PDF_PENDENTE_REVISAO_MANUAL';y.path('aquisicao/0001.json').write_text(json.dumps(r))
    b=y.balance();assert (b['textos_procurados'],b['pdf_recuperado_para_revisao'],b['nao_recuperado'],b['pdf_pendente_revisao_manual'])==(2,0,1,1)
    assert b['incluidos_final'] is None


def test_duplicate_pdf_refused(project):
    seed(project);x=acquire(project);n=child(project);y=acquire(project,n)
    pdf=y.path('aquisicao/0001/001.pdf');pdf.write_bytes(x.path('aquisicao/0001/001.pdf').read_bytes())
    p=y.path('aquisicao/0001.json');r=cons.read(p);r['sha256']=w.sha(pdf);p.write_text(json.dumps(r))
    with pytest.raises(ValueError,match='PDF duplicado'):y.balance()


def test_proposal_exclusion_bound(project):
    seed(project);acquire(project);n=child(project);y=w.Workflow(project,n)
    with patch.object(w.subprocess,'run',side_effect=dispatch):
        assert w.main(argv(project,n,'propor','--executar'))==0
        p=y.path('proposta/proposta.json');r=cons.read(p);r['excluir_ids_anteriores']=[];p.write_text(json.dumps(r))
        assert w.main(argv(project,n,'aprovar','--executar','--responsavel','Revisor','--todos','--confirmar-sha256',w.sha(p)))==2
    assert not y.path('autorizacao').exists()


def test_evaluation_round_binding(project):
    seed(project);acquire(project);n=child(project);y=acquire(project,n)
    with y.lock(): y.evaluation_binding(create=True)
    p=y.path('aquisicao/0001.json');p.write_bytes(p.read_bytes()+b' ')
    with pytest.raises(ValueError,match='Rodadas de avaliação alteradas'):y.evaluation_binding(require=True)


def test_prior_nonapproval_preserved(project):
    x=seed(project)
    # Exemplo de revisão humana realizada diretamente no módulo de autorização.
    plan,base=x.base_files();auth=x.path('autorizacao');auth.mkdir()
    rows=cons.csv_read(base)
    for r in rows:
        if r['id_registro'] in ('a','b'):
            r.update(autorizar_aquisicao='ADQUIRIR' if r['id_registro']=='a' else 'NAO_ADQUIRIR',motivo_decisao_aquisicao='Decisão humana',responsavel_decisao='Revisor')
    review=auth/'revisao_autorizada.csv';cons.csv_write(review,rows,cons.REVIEW_FIELDS)
    cons.authorize(SimpleNamespace(plano=plan,revisao=review,out=auth/'fila_aquisicao.json'))
    with patch.object(w.subprocess,'run',side_effect=dispatch),patch.object(acq,'acquire_one',side_effect=fake_acquire):
        assert w.main(args(project,'adquirir','--executar'))==0
    n=child(project);y=acquire(project,n)
    assert inc.blocked_ids(y.history)==['a','b']
    assert [r['id_registro'] for r in cons.read(y.path('proposta/proposta.json'))['selecionados']]==['c']
    assert y.balance()['textos_procurados']==2
