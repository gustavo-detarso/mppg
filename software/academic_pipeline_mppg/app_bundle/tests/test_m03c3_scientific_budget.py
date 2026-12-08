import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import pytest
from academic_pipeline import scientific_budget as b, scientific_workflow as w
from test_m03c1_scientific_workflow import project, args

POLICY={'versao':1,'modelo':'modelo-teste','limite_tokens':20000,'limite_micro_usd':100000,'limite_chamadas':5,'max_completion_tokens':1000,'entrada_micro_usd_por_milhao':1000000,'saida_micro_usd_por_milhao':2000000}

def request(): return {'model':'modelo-teste','messages':[{'role':'user','content':'Texto de teste'}],'response_format':{'type':'json_object'}}
def response(i=100,o=50): return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=i,completion_tokens=o,total_tokens=i+o))

@pytest.fixture
def ledger(tmp_path):
    p=tmp_path/'policy.json';p.write_text(json.dumps(POLICY)); l=b.Ledger(tmp_path/'ledger',p,b.digest(p.read_bytes()));l.initialize();return l

def test_no_writes_status(tmp_path):
    p=tmp_path/'policy.json';p.write_text(json.dumps(POLICY)); l=b.Ledger(tmp_path/'ledger',p,b.digest(p.read_bytes()));assert l.status()['chamadas']==0 and not l.root.exists()

@pytest.mark.parametrize('field,value',[('versao',True),('modelo',''),('limite_tokens',True),('limite_tokens',0),('limite_micro_usd',-1),('limite_chamadas',1.5),('max_completion_tokens',20001),('entrada_micro_usd_por_milhao','1'),('saida_micro_usd_por_milhao',0)])
def test_bad_policy(tmp_path,field,value):
    p=tmp_path/'policy.json';p.write_text(json.dumps(POLICY|{field:value}));
    with pytest.raises(b.BudgetError): b.load_policy(p)

def test_cost_rounding(): assert b.cost(POLICY,100,50)==200 and b.cost(POLICY|{'entrada_micro_usd_por_milhao':1},1,0)==1

def test_reserve_settle(ledger):
    kw=request(); key=ledger.reserve('avaliar',kw); assert kw['max_completion_tokens']==1000
    s=ledger.status();assert s['pendentes']==1 and s['tokens_comprometidos']>1000
    ledger.settle(key,response()); s=ledger.status(); assert s['pendentes']==0 and s['input_confirmado']==100 and s['output_confirmado']==50 and s['tokens_comprometidos']==150 and s['micro_usd_estimados_confirmados']==200
    assert s['por_etapa']['avaliar']['chamadas']==1
    assert 'Texto de teste' not in ledger.path.read_text()

def test_pending_blocks(ledger):
    ledger.reserve('avaliar',request())
    with pytest.raises(b.BudgetError,match='indeterminado'):ledger.reserve('sintetizar',request())
    assert ledger.status()['chamadas']==1

@pytest.mark.parametrize('change',[{'limite_tokens':1000},{'limite_micro_usd':1},{'limite_chamadas':1}])
def test_limits(tmp_path,change):
    p=tmp_path/'p.json';p.write_text(json.dumps(POLICY|change));l=b.Ledger(tmp_path/'ledger',p,b.digest(p.read_bytes()));l.initialize()
    if 'limite_chamadas' in change:l.settle(l.reserve('avaliar',request()),response())
    with pytest.raises(b.BudgetError,match='insuficiente|atingido'):l.reserve('avaliar',request())

def test_actual_exceeds_reservation(ledger):
    key=ledger.reserve('avaliar',request());ledger.settle(key,response(3000,50)); assert ledger.status()['input_confirmado']==3000 and ledger.status()['reservas_excedidas']==1
    with pytest.raises(b.BudgetError):ledger.reserve('avaliar',request())

def test_usage_missing(ledger):
    key=ledger.reserve('avaliar',request())
    with pytest.raises(b.BudgetError,match='Uso ausente'):ledger.settle(key,SimpleNamespace())
    assert ledger.status()['pendentes']==1

def test_usage_inconsistent(ledger):
    key=ledger.reserve('avaliar',request()); r=response();r.usage.total_tokens=999
    with pytest.raises(b.BudgetError): ledger.settle(key,r)
    assert ledger.status()['pendentes']==1

def test_altered_policy(ledger):
    ledger.policy_path.write_text(json.dumps(POLICY|{'limite_chamadas':50}))
    with pytest.raises(b.BudgetError,match='alterada'):ledger.reserve('avaliar',request())

def test_new_policy_bound(ledger):
    ledger.policy_path.write_text(json.dumps(POLICY|{'limite_chamadas':50}));l=b.Ledger(ledger.root,ledger.policy_path,b.digest(ledger.policy_path.read_bytes()))
    with pytest.raises(b.BudgetError,match='vinculada'):l.status()

def test_corrupt_ledger(ledger):
    d=json.loads(ledger.path.read_text());d['body']['calls'].append({});ledger.path.write_text(json.dumps(d))
    with pytest.raises(b.BudgetError,match='corrompido'):ledger.status()

def test_missing_ledger(ledger):
    ledger.path.unlink()
    with pytest.raises(b.BudgetError):ledger.initialize()

@pytest.mark.parametrize('change',[{'model':'outro'},{'max_tokens':50},{'max_completion_tokens':False},{'messages':[{'content':[{}]}]},{'tools':[]}])
def test_unsupported_call(ledger,change):
    with pytest.raises(b.BudgetError):ledger.reserve('avaliar',request()|change)
    assert ledger.status()['chamadas']==0

def test_client_usage_and_no_sdk_retry(ledger):
    fake=Mock();fake.with_options.return_value=fake;fake.chat.completions.create.return_value=response()
    c=b.BudgetClient(fake,ledger,'avaliar');assert c.with_options(max_retries=0) is c
    c.chat.completions.create(**request());fake.with_options.assert_called_once_with(max_retries=0)
    assert fake.chat.completions.create.call_args.kwargs['max_completion_tokens']==1000
    assert ledger.status()['chamadas']==1

def test_api_failure_retains_reservation(ledger):
    fake=Mock();fake.with_options.return_value=fake;fake.chat.completions.create.side_effect=RuntimeError('remote failure')
    c=b.BudgetClient(fake,ledger,'pretriagem')
    with pytest.raises(RuntimeError):c.create(**request())
    with pytest.raises(b.BudgetError):c.create(**request())
    assert fake.chat.completions.create.call_count==1 and ledger.status()['pendentes']==1

def test_policy_endpoint_and_model(ledger):
    fake=Mock();fake.base_url='https://other.example/v1';fake.with_options.return_value=fake
    context=json.dumps({'root':str(ledger.root),'policy':str(ledger.policy_path),'sha':ledger.sha,'stage':'avaliar'})
    with pytest.raises(b.BudgetError,match='Endpoint'):b.wrap_from_context(fake,'modelo-teste',context)
    fake.base_url='https://api.openai.com/v1/'
    with pytest.raises(b.BudgetError,match='Modelo'):b.wrap_from_context(fake,'outro',context)
    assert isinstance(b.wrap_from_context(fake,'modelo-teste',context),b.BudgetClient)
    assert b.wrap_from_context(fake,'modelo-teste',None) is fake

def budget_project(project):
    p=project/'orcamento.json';p.write_text(json.dumps(POLICY)); f=project/'plano.json';f.write_text(json.dumps(json.loads(f.read_text())|{'orcamento':'orcamento.json'}));return b.digest(p.read_bytes())

def test_workflow_state_and_authorization(project,capsys):
    h=budget_project(project);assert w.main(args(project,'estado'))==0
    assert json.loads(capsys.readouterr().out)['orcamento']['policy_sha256']==h and not (project/'cientifico').exists()
    with patch.object(w.subprocess,'run') as run:
        assert w.main(args(project,'pretriagem','--executar'))==2;run.assert_not_called()
        assert w.main(args(project,'pretriagem','--executar','--autorizar-orcamento-sha256','0'*64))==2;run.assert_not_called()
    assert not (project/'cientifico').exists()

def test_workflow_passes_scoped_context(project):
    h=budget_project(project)
    def dispatch(cmd,**kw):
        d=json.loads(kw['env'][b.ENV]);assert d['sha']==h and d['stage']=='pretriagem'
        ledger=b.Ledger(d['root'],d['policy'],d['sha']);ledger.settle(ledger.reserve('pretriagem',request()),response());return SimpleNamespace(returncode=0)
    with patch.object(w.subprocess,'run',side_effect=dispatch):assert w.main(args(project,'pretriagem','--executar','--autorizar-orcamento-sha256',h))==0
    assert w.Workflow(project,'plano.json').budget.status()['chamadas']==1
    f=project/'plano.json';d=json.loads(f.read_text());d.pop('orcamento');d['execucao']='nova';f.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='orçamento vinculado'):w.Workflow(project,'plano.json')

def test_workflow_readonly_diagnostic(project):
    budget_project(project)
    with patch.object(w.subprocess,'run',return_value=SimpleNamespace(returncode=0)) as run:assert w.main(args(project,'pretriagem'))==0
    assert 'env' not in run.call_args.kwargs and not (project/'cientifico').exists()

def test_workflow_budget_no_calls_on_cache_reuse(project):
    h=budget_project(project)
    with patch.object(w.subprocess,'run',return_value=SimpleNamespace(returncode=0)):
        assert w.main(args(project,'pretriagem','--executar','--autorizar-orcamento-sha256',h))==0
    assert w.Workflow(project,'plano.json').budget.status()['chamadas']==0

def test_manual_reconciliation(ledger):
    key=ledger.reserve('avaliar',request());s=ledger.status();assert s['chamadas_pendentes'][0]['id']==key
    with pytest.raises(b.BudgetError,match='mudou'):ledger.reconcile(key,'0'*64,0,0,'Sem cobrança comprovada','Pesquisador')
    with pytest.raises(b.BudgetError):ledger.reconcile(key,s['ledger_body_sha256'],0,0,'','Pesquisador')
    ledger.reconcile(key,s['ledger_body_sha256'],100,50,'Conferido no extrato','Pesquisador')
    assert ledger.status()['pendentes']==0 and ledger.status()['input_confirmado']==100
    assert 'DECLARACAO_HUMANA' in ledger.path.read_text()
    with pytest.raises(b.BudgetError):ledger.reconcile(key,ledger.status()['ledger_body_sha256'],0,0,'x','Pesquisador')

def test_runtime_wrap(ledger,monkeypatch):
    from academic_pipeline import default_runtime as rt
    fake=Mock();fake.base_url='https://api.openai.com/v1/';fake.with_options.return_value=fake;fake.chat.completions.create.return_value=response()
    context=json.dumps({'root':str(ledger.root),'policy':str(ledger.policy_path),'sha':ledger.sha,'stage':'avaliar'})
    with patch('academic_pipeline.prisma_generic_orchestration.make_client_with_runtime',return_value=(fake,'modelo-teste')):
        monkeypatch.setenv(b.ENV,context);client,model=rt.make_client('modelo-teste');assert model=='modelo-teste';client.chat.completions.create(**request());assert ledger.status()['chamadas']==1
        monkeypatch.delenv(b.ENV);assert rt.make_client('modelo-teste')[0] is fake
