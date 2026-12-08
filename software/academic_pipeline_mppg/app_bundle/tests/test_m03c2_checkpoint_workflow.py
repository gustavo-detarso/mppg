"""Integração do cache científico por projeto ao ponto de entrada nativo."""
import copy
import json
import os
import sys
import tomllib
from types import SimpleNamespace
from unittest.mock import Mock, patch
import pytest
from academic_pipeline import scientific_workflow as w
from app_bundle.scripts.pipeline import scientific_provenance as prov
from app_bundle.scripts.pipeline import prisma_avaliacao_reuso as av
from app_bundle.scripts.pipeline import prisma_sintese_reuso as sy
from test_m03c1_scientific_workflow import project, args, wf, options, seed_consolidation
from test_m03a22_proveniencia import doc_for, EVIDENCE, synth_result


def seed_eval(project):
    x=seed_consolidation(project)
    for rel in ('aquisicao/execucao.json','autorizacao/fila_aquisicao.json'):
        f=x.path(rel);f.parent.mkdir(exist_ok=True);f.write_text('{}')
    return x


def seed_syn(x,protocol=prov.PROTOCOL):
    out=x.path('avaliacao');out.mkdir(exist_ok=True)
    fp={'documentos':[{}]}
    if protocol is not None: fp['checkpoint_protocol']=protocol
    (out/'fingerprint.json').write_text(json.dumps(fp))
    (out/'evidencias_001.json').write_text('[]')
    (out/'revisao_001.csv').write_text('')


def cache_arg(cmd): return cmd[cmd.index('--checkpoint-store')+1]


def test_state_readonly(project,capsys):
    assert w.main(args(project,'estado'))==0
    d=json.loads(capsys.readouterr().out)['checkpoints']
    assert d['protocolo']==prov.PROTOCOL and not d['presente']
    assert d['avaliacao']==d['sintese']=='SEM_FINGERPRINT'
    assert not (project/'cientifico').exists()


def test_eval_diagnostic_routes_cache_without_writing(project):
    x=seed_eval(project)
    with patch.object(w.subprocess,'run',return_value=SimpleNamespace(returncode=0)) as call:
        assert w.main(args(project,'avaliar','--esperados','1'))==0
    cmd=call.call_args.args[0]
    assert cache_arg(cmd)==str(x.checkpoint_store()) and '--execute' not in cmd
    assert not x.checkpoint_store().exists()


def test_execution_initializes_private_cache_before_adapter(project):
    x=seed_eval(project)
    def run(cmd,**kw):
        assert cache_arg(cmd)==str(x.checkpoint_store())
        assert x.checkpoint_store().stat().st_mode & 0o777==0o700
        return SimpleNamespace(returncode=0)
    with patch.object(w.subprocess,'run',side_effect=run):
        assert w.main(args(project,'avaliar','--esperados','1','--executar'))==0


def test_other_stages_do_not_create_cache(project):
    x=wf(project)
    with patch.object(w.subprocess,'run',return_value=SimpleNamespace(returncode=0)):
        assert w.main(args(project,'pretriagem','--executar'))==0
    assert not x.checkpoint_store().exists()


@pytest.mark.parametrize('protocol',[None,'unsupported'])
@pytest.mark.parametrize('stage',['avaliar','sintetizar'])
def test_no_implicit_legacy_conversion(project,protocol,stage):
    x=seed_eval(project);seed_syn(x,protocol);f=x.path('avaliacao/fingerprint.json');original=f.read_bytes()
    with patch.object(w.subprocess,'run') as run:
        assert w.main(args(project,stage,'--executar',*(['--esperados','1'] if stage=='avaliar' else [])))==2
        run.assert_not_called()
    assert f.read_bytes()==original and not x.checkpoint_store().exists()


@pytest.mark.parametrize('stage',['avaliar','sintetizar'])
def test_missing_bound_cache_refused(project,stage):
    x=seed_eval(project);seed_syn(x)
    with patch.object(w.subprocess,'run') as run:
        assert w.main(args(project,stage,'--executar',*(['--esperados','1'] if stage=='avaliar' else [])))==2
        run.assert_not_called()
    assert not x.checkpoint_store().exists()


def test_synthesis_same_project_store(project):
    x=seed_eval(project);seed_syn(x);x.checkpoint_store().mkdir(mode=0o700)
    a,_=x.command(options('avaliar',esperados=1));s,_=x.command(options('sintetizar'))
    assert cache_arg(a)==cache_arg(s)==str(x.checkpoint_store())


def test_cache_path_stable_across_executions(project):
    first=wf(project);plan=project/'plano.json';data=json.loads(plan.read_text());data['execucao']='outra';plan.write_text(json.dumps(data))
    assert first.checkpoint_store()==wf(project).checkpoint_store()


@pytest.mark.parametrize('kind',['symlink','public','file'])
def test_unsafe_cache_refused(project,kind):
    x=seed_eval(project);p=x.checkpoint_store()
    if kind=='symlink':p.symlink_to(project/'fontes',target_is_directory=True)
    elif kind=='public':p.mkdir();p.chmod(0o755)
    else:p.write_text('not a directory')
    with patch.object(w.subprocess,'run') as run:
        assert w.main(args(project,'avaliar','--esperados','1','--executar'))==2
        run.assert_not_called()


def test_cache_input_overlap_refused(project):
    x=wf(project);p=project/'cientifico/.checkpoints';p.mkdir(mode=0o700,parents=True)
    plan=project/'plano.json';d=json.loads(plan.read_text());d['fontes']='cientifico/.checkpoints';plan.write_text(json.dumps(d))
    with pytest.raises(ValueError):wf(project).checkpoint_store()


def test_native_adapters_reuse_across_runs(project):
    # O comando nativo monta argv real; apenas subprocesso, extração de PDF e API
    # são simulados. Os dois adaptadores executam suas validações e persistência reais.
    x=seed_eval(project)
    docs=[doc_for(project,'a')]
    cfg=tomllib.loads(x.paths['config'].read_text());model=cfg['openai']['model']
    fake=Mock();fake.with_options.return_value=fake
    def dispatch(cmd,**kw):
        with patch.object(sys,'argv',[cmd[2],*cmd[3:]]):
            (av.main if 'avaliacao' in cmd[2] else sy.main)()
        return SimpleNamespace(returncode=0)
    with patch.object(w.subprocess,'run',side_effect=dispatch),patch.object(av,'prepare',return_value=(cfg,docs,[])),patch('academic_pipeline.default_runtime.make_client',return_value=(fake,model)),patch.object(av,'request',return_value=copy.deepcopy(EVIDENCE)) as evaluate,patch.object(sy,'request',side_effect=lambda client,model,cfg,packet,rejected:synth_result(packet)) as synthesize:
        for stage in ('avaliar','sintetizar','avaliar','sintetizar'):
            assert w.main(args(project,stage,'--executar',*(['--esperados','1'] if stage=='avaliar' else [])))==0
        assert (evaluate.call_count,synthesize.call_count)==(1,1)
        assert x.checkpoint_state('avaliacao')==x.checkpoint_state('sintese')=='PROTOCOLO_PRESENTE_REQUER_VALIDACAO'
        plan=project/'plano.json';d=json.loads(plan.read_text());d['execucao']='segunda';plan.write_text(json.dumps(d));y=seed_eval(project)
        for stage in ('avaliar','sintetizar'):
            assert w.main(args(project,stage,'--executar',*(['--esperados','1'] if stage=='avaliar' else [])))==0
        assert (evaluate.call_count,synthesize.call_count)==(1,1)
        assert y.checkpoint_store()==x.checkpoint_store()


def test_pending_blocks_adapter_retry(project):
    x=seed_eval(project);docs=[doc_for(project,'a')];cfg=tomllib.loads(x.paths['config'].read_text());model=cfg['openai']['model']
    fake=Mock();fake.with_options.return_value=fake
    def dispatch(cmd,**kw):
        with patch.object(sys,'argv',[cmd[2],*cmd[3:]]):av.main()
        return SimpleNamespace(returncode=0)
    with patch.object(w.subprocess,'run',side_effect=dispatch),patch.object(av,'prepare',return_value=(cfg,docs,[])),patch('academic_pipeline.default_runtime.make_client',return_value=(fake,model)),patch.object(av,'request',side_effect=RuntimeError('interrupção simulada')) as request:
        with pytest.raises(RuntimeError):w.main(args(project,'avaliar','--esperados','1','--executar'))
        assert w.main(args(project,'avaliar','--esperados','1','--executar'))==2
        assert request.call_count==1
        markers=list(x.checkpoint_store().glob('*.json'));assert len(markers)==1 and json.loads(markers[0].read_text())['body']['status']=='pending'
