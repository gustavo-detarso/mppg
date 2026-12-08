"""Testes offline do protocolo M03-A2.2 e das integrações reais de avaliação/síntese."""
import copy
import json
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock
import pytest
from app_bundle.scripts.pipeline import scientific_provenance as p
from app_bundle.scripts.pipeline import prisma_avaliacao_reuso as av
from app_bundle.scripts.pipeline import prisma_sintese_reuso as sy


def identity(x):
    return x


def fail():
    raise AssertionError('Não deveria chamar API')


def test_canonical_key():
    assert p.unit_key('a', {'x': 1, 'y': 2}) == p.unit_key('a', {'y': 2, 'x': 1})
    assert p.unit_key('a', {'x': 1}) != p.unit_key('b', {'x': 1})
    assert p.unit_key('a', {'x': 1}) != p.unit_key('a', {'x': 2})


def test_resume_and_verify(tmp_path):
    store = p.CheckpointStore(tmp_path/'cache'); key=p.unit_key('a', {})
    result, reused = store.get_or_compute(key, identity, lambda: {'x':1})
    assert (result,reused)==({'x':1},False)
    assert p.CheckpointStore(store.root).get_or_compute(key, identity, fail)==({'x':1},True)
    assert store.require_saved(key, result, identity)==result
    with pytest.raises(p.ProvenanceError,match='diverge'):
        store.require_saved(key, {'x':2}, identity)


def test_pending_failure_and_authorized_recovery(tmp_path):
    store=p.CheckpointStore(tmp_path/'cache'); key=p.unit_key('a',{})
    with pytest.raises(RuntimeError):
        store.get_or_compute(key,identity,lambda: (_ for _ in ()).throw(RuntimeError('interrupção')))
    with pytest.raises(p.PendingCheckpoint): store.get_or_compute(key,identity,fail)
    with pytest.raises(p.ProvenanceError): store.abandon_pending(key,'')
    archive=store.abandon_pending(key,'Operador verificou execução e autorizou possível nova cobrança')
    assert archive.is_file() and 'Operador' in archive.read_text()
    assert store.get_or_compute(key,identity,lambda: 5)==(5,False)
    with pytest.raises(p.ProvenanceError): store.abandon_pending(key,'não apagar completo')


def test_validation_failure_preserves_pending(tmp_path):
    store=p.CheckpointStore(tmp_path/'cache'); key=p.unit_key('a',{})
    def invalid(x): raise ValueError('inválido')
    with pytest.raises(ValueError): store.get_or_compute(key,invalid,lambda: 1)
    with pytest.raises(p.PendingCheckpoint): store.get_or_compute(key,identity,fail)


def test_cache_hit_revalidates(tmp_path):
    store=p.CheckpointStore(tmp_path/'cache'); key=p.unit_key('a',{})
    store.get_or_compute(key,identity,lambda: 1)
    def invalid(x): raise ValueError('regra nova')
    with pytest.raises(ValueError,match='regra nova'): store.get_or_compute(key,invalid,fail)


@pytest.mark.parametrize('alteracao',['payload','checksum','json','key','status'])
def test_corruption_refused(tmp_path,alteracao):
    store=p.CheckpointStore(tmp_path/'cache'); key=p.unit_key('a',{})
    store.get_or_compute(key,identity,lambda: {'x':1})
    f=store.root/(key+'.json'); r=json.loads(f.read_text())
    if alteracao=='payload': r['body']['payload']['x']=2
    elif alteracao=='checksum': r['sha256']='0'*64
    elif alteracao=='key': r['body']['key']='0'*64; r['sha256']=p.digest(r['body'])
    elif alteracao=='status': r['body']['status']='other'; r['sha256']=p.digest(r['body'])
    f.write_text('{' if alteracao=='json' else json.dumps(r))
    with pytest.raises(p.ProvenanceError): store.get_or_compute(key,identity,fail)


def test_missing_readonly(tmp_path):
    store=p.CheckpointStore(tmp_path/'cache')
    with pytest.raises(p.ProvenanceError): store.require_saved(p.unit_key('a',{}),1,identity)
    assert not store.root.exists()


@pytest.mark.parametrize('key',['../x','abc','A'*64,'0'*63])
def test_bad_keys(tmp_path,key):
    with pytest.raises(p.ProvenanceError): p.CheckpointStore(tmp_path/'cache').get_or_compute(key,identity,fail)


def test_symlink_refused(tmp_path):
    actual=tmp_path/'actual';actual.mkdir(); link=tmp_path/'link';link.symlink_to(actual,target_is_directory=True)
    with pytest.raises(p.ProvenanceError): p.CheckpointStore(link)
    store=p.CheckpointStore(actual);key=p.unit_key('a',{}); (actual/(key+'.json')).symlink_to(tmp_path/'missing')
    with pytest.raises(p.ProvenanceError): store.get_or_compute(key,identity,fail)


def test_store_separation(tmp_path):
    for path in (tmp_path/'out', tmp_path/'out'/'cache',tmp_path):
        with pytest.raises(p.ProvenanceError): p.separate_store(path,tmp_path/'out')
    assert p.separate_store(tmp_path/'cache',tmp_path/'out')==tmp_path/'cache'


def _concurrent_worker(root,key,queue):
    def compute():
        with (Path(root)/'calls').open('a') as f: f.write('call\n')
        import time; time.sleep(.15)
        return {'x':1}
    queue.put(p.CheckpointStore(root).get_or_compute(key,identity,compute))


def test_concurrent_processes_single_producer(tmp_path):
    ctx=mp.get_context('spawn');queue=ctx.Queue();key=p.unit_key('a',{})
    procs=[ctx.Process(target=_concurrent_worker,args=(str(tmp_path/'cache'),key,queue)) for _ in range(2)]
    for proc in procs: proc.start()
    try:
        for proc in procs: proc.join(10); assert proc.exitcode==0
        assert sorted(queue.get(timeout=2)[1] for _ in procs)==[False,True]
        assert (tmp_path/'cache'/'calls').read_text()=='call\n'
    finally:
        for proc in procs:
            if proc.is_alive(): proc.terminate();proc.join()


def test_graph_transitive(tmp_path):
    names=['pdf1','pdf2','evidence1','evidence2','section1','section2','final']
    for name in names: (tmp_path/name).write_text(name)
    deps={'pdf1':[],'pdf2':[],'evidence1':['pdf1'],'evidence2':['pdf2'],'section1':['evidence1'],'section2':['evidence2'],'final':['section1','section2']}
    manifest=p.capture_graph(tmp_path,{n:{'path':n,'deps':deps[n]} for n in names})
    assert set(p.inspect_graph(tmp_path,manifest).values())=={'VALIDO'}
    (tmp_path/'pdf1').write_text('changed')
    statuses=p.inspect_graph(tmp_path,manifest)
    assert statuses=={'pdf1':'ALTERADO','pdf2':'VALIDO','evidence1':'DEPENDENCIA_INVALIDA','evidence2':'VALIDO','section1':'DEPENDENCIA_INVALIDA','section2':'VALIDO','final':'DEPENDENCIA_INVALIDA'}
    (tmp_path/'pdf2').unlink();assert p.inspect_graph(tmp_path,manifest)['pdf2']=='AUSENTE'


@pytest.mark.parametrize('nodes',[{'a':{'path':'a','deps':['b']}},{'a':{'path':'a','deps':['a']}},{'a':{'path':'../a','deps':[]}},{'a':{'path':'/tmp/a','deps':[]}}])
def test_graph_invalid(tmp_path,nodes):
    with pytest.raises(p.ProvenanceError): p.capture_graph(tmp_path,nodes)


CFG={'pesquisa':{'pergunta':'Questão'},'busca_prisma':{'criterios_inclusao':'C'},'openai':{'model':'fake'},'documento':{'layout':'paper'}}
PAGE={'pagina_pdf':1,'texto':'Este documento oferece uma evidência verificável para análise científica.'}
EVIDENCE={'observacao':'ok','evidencias':[{'pagina_pdf':1,'trecho':PAGE['texto'],'categoria':'RESULTADO','interpretacao':'Relato dos autores'}]}


def doc_for(tmp_path,name):
    pdf=tmp_path/(name+'.pdf');pdf.write_bytes(name.encode())
    return {'id':name,'origem':'EXTERNA','titulo':name,'autores':'Autor','ano':'2020','doi':'','periodico':'Teste','bloco':'b','link_pdf':'https://example.org/test.pdf','arquivo':str(pdf),'sha256':av.sha(pdf),'paginas':[PAGE.copy()]}


@pytest.mark.parametrize('change',['research','criteria','model','pdf','page','title'])
def test_key_invalidation(tmp_path,change):
    doc=doc_for(tmp_path,'a');cfg=copy.deepcopy(CFG);group=copy.deepcopy(doc['paginas']);model='fake'
    key=av.checkpoint_key(cfg,model,doc,group)
    if change=='research':cfg['pesquisa']['pergunta']='nova'
    if change=='criteria':cfg['busca_prisma']['criterios_inclusao']='novo'
    if change=='model':model='outro'
    if change=='pdf':doc['sha256']='0'*64
    if change=='page':group[0]['pagina_pdf']=2
    if change=='title':doc['titulo']='outro'
    assert av.checkpoint_key(cfg,model,doc,group)!=key


def test_key_ignores_format_and_path(tmp_path):
    doc=doc_for(tmp_path,'a');cfg=copy.deepcopy(CFG);key=av.checkpoint_key(cfg,'fake',doc,doc['paginas'])
    cfg['documento']['layout']='fgv';doc['arquivo']='outro'
    assert av.checkpoint_key(cfg,'fake',doc,doc['paginas'])==key


@pytest.fixture
def setup_case(tmp_path):
    cfg=tmp_path/'config.toml';cfg.write_text('[pesquisa]\npergunta="Questão"\n[busca_prisma]\ncriterios_inclusao="C"\n[openai]\nmodel="fake"\n[documento]\nlayout="paper"\n')
    plan=tmp_path/'plan.json';plan.write_text('{}')
    docs=[doc_for(tmp_path,'a'),doc_for(tmp_path,'b')];store=tmp_path/'cache'
    return cfg,plan,docs,store


def evaluate(case,out,docs=None,execute=True,legacy=False):
    cfg,plan,original,store=case;docs=original if docs is None else docs
    import tomllib
    args=SimpleNamespace(intervalo=[],rodada=['a::b'],config=cfg,plano=plan,expected=len(docs),limit=len(docs),out=out,execute=execute,checkpoint_store=None if legacy else store)
    fake=Mock();fake.with_options.return_value=fake
    with patch.object(av,'prepare',return_value=(tomllib.loads(cfg.read_text()),docs,[])), patch('academic_pipeline.default_runtime.make_client',return_value=(fake,'fake')) as client, patch.object(av,'request',return_value=copy.deepcopy(EVIDENCE)) as request:
        av.run(args)
        if client.call_count and not legacy: fake.with_options.assert_called_once_with(max_retries=0)
        return client.call_count,request.call_count


def test_evaluation_end_to_end_incremental(tmp_path,setup_case):
    case=setup_case;cfg,plan,docs,store=case;out=tmp_path/'eval1'
    assert evaluate(case,out)==(1,2)
    assert evaluate(case,out)==(0,0)
    assert evaluate(case,tmp_path/'eval2')==(0,0)
    cfg.write_text(cfg.read_text().replace('layout="paper"','layout="fgv"'))
    assert evaluate(case,tmp_path/'eval3')==(0,0)
    new=doc_for(tmp_path,'c')
    assert evaluate(case,tmp_path/'eval4',docs+[new])==(1,1)
    docs[1]['paginas'][0]['pagina_editorial']=9
    assert evaluate(case,tmp_path/'eval5')==(1,1)


def test_evaluation_rejects_tampered_local_valid_shape(tmp_path,setup_case):
    out=tmp_path/'eval';evaluate(setup_case,out)
    f=out/'001'/'lote_001.json';data=json.loads(f.read_text());data['observacao']='adulterado';f.write_text(json.dumps(data))
    with pytest.raises(p.ProvenanceError):evaluate(setup_case,out)


def test_diagnostic_no_writes(tmp_path,setup_case):
    assert evaluate(setup_case,tmp_path/'eval',execute=False)==(0,0)
    assert not (tmp_path/'eval').exists() and not setup_case[3].exists()


def synth_result(packet):
    ids=[x['id_evidencia'] for x in packet['evidencias']]
    return dict(recomendacao='RECOMENDAR_INCLUSAO',justificativa='J',metodo='M',contribuicao='C',limitacoes='L',eixos=['X'],classificacoes=[{'id_evidencia':i,'classe':'CONTEXTO'} for i in ids],fundamentos=ids)


def synthesize(case,source,out,execute=True,legacy=False):
    cfg,plan,docs,store=case
    args=['sintese','--config',str(cfg),'--plano',str(plan),'--avaliacao',str(source),'--out',str(out),'--expected',str(len(docs)),'--limit',str(len(docs))]
    if not legacy:args.extend(['--checkpoint-store',str(store)])
    if execute:args.append('--execute')
    fake=Mock();fake.with_options.return_value=fake
    with patch('sys.argv',args),patch('academic_pipeline.default_runtime.make_client',return_value=(fake,'fake')) as client,patch.object(sy,'request',side_effect=lambda client,model,cfg,packet,rejected:synth_result(packet)) as request:
        sy.main()
        if client.call_count and not legacy:fake.with_options.assert_called_once_with(max_retries=0)
        return client.call_count,request.call_count


def test_synthesis_end_to_end_reuse(tmp_path,setup_case):
    source=tmp_path/'eval';out=tmp_path/'syn';evaluate(setup_case,source)
    assert synthesize(setup_case,source,out,False)==(0,0);assert not out.exists()
    assert synthesize(setup_case,source,out)==(1,2)
    assert synthesize(setup_case,source,out)==(0,0)
    assert synthesize(setup_case,source,tmp_path/'syn2')==(0,0)
    f=out/'documento_001.json';data=json.loads(f.read_text());data['metodo']='alterado';f.write_text(json.dumps(data))
    with pytest.raises(p.ProvenanceError):synthesize(setup_case,source,out)


def test_strict_synthesis_rejects_downgrade_and_tampering(tmp_path,setup_case):
    cfg,plan,docs,store=setup_case;source=tmp_path/'eval';evaluate(setup_case,source)
    with pytest.raises(ValueError,match='protocolo'):sy.prepare(cfg,plan,source)
    f=source/'001'/'lote_001.json';data=json.loads(f.read_text());data['observacao']='adulterado';f.write_text(json.dumps(data))
    with pytest.raises(p.ProvenanceError):sy.prepare(cfg,plan,source,p.CheckpointStore(store))


def test_legacy_source_only_without_store(tmp_path,setup_case):
    cfg,plan,docs,store=setup_case;source=tmp_path/'eval';evaluate(setup_case,source)
    f=source/'fingerprint.json';data=json.loads(f.read_text());data.pop('checkpoint_protocol');data['modulo']=av.LEGACY_MODULE_SHA256;f.write_text(json.dumps(data))
    assert len(sy.prepare(cfg,plan,source)[1])==2
    with pytest.raises(ValueError,match='protocolo'):sy.prepare(cfg,plan,source,p.CheckpointStore(store))


def _crash_worker(root,key):
    import os
    p.CheckpointStore(root).get_or_compute(key,identity,lambda:os._exit(17))


def test_process_crash_leaves_durable_pending(tmp_path):
    key=p.unit_key('a',{});store=p.CheckpointStore(tmp_path/'cache')
    proc=mp.get_context('spawn').Process(target=_crash_worker,args=(str(store.root),key))
    proc.start();proc.join(10)
    try:
        assert proc.exitcode==17
        with pytest.raises(p.PendingCheckpoint):store.get_or_compute(key,identity,fail)
    finally:
        if proc.is_alive():proc.terminate();proc.join()


def test_provider_change_invalidates_key(tmp_path,monkeypatch):
    doc=doc_for(tmp_path,'a')
    monkeypatch.setenv('OPENAI_BASE_URL','https://api.openai.com/v1')
    before=av.checkpoint_key(CFG,'fake',doc,doc['paginas'])
    monkeypatch.setenv('OPENAI_BASE_URL','https://example.org/v1')
    assert av.checkpoint_key(CFG,'fake',doc,doc['paginas'])!=before


def test_manifest_corruption(tmp_path):
    (tmp_path/'a').write_text('a');m=p.capture_graph(tmp_path,{'a':{'path':'a','deps':[]}})
    m['nodes']['a']['sha256']='0'*64
    with pytest.raises(p.ProvenanceError,match='checksum'):p.inspect_graph(tmp_path,m)


def test_recovery_between_cache_and_output_write(tmp_path,setup_case):
    out=tmp_path/'eval';original=av.write
    def interrupted(path,data):
        if Path(path).name=='lote_001.json':raise OSError('simulated crash before local export')
        return original(path,data)
    with patch.object(av,'write',side_effect=interrupted),pytest.raises(OSError):evaluate(setup_case,out)
    # The first document's result already exists in the cache, not the output.
    assert not (out/'001'/'lote_001.json').exists()
    assert evaluate(setup_case,out)==(1,1)


def test_legacy_resume_exact_previous_fingerprint(tmp_path,setup_case):
    case=setup_case;out=tmp_path/'legacy'
    assert evaluate(case,out,legacy=True)==(1,2)
    f=out/'fingerprint.json';data=json.loads(f.read_text());data['modulo']=av.LEGACY_MODULE_SHA256;f.write_text(json.dumps(data))
    assert evaluate(case,out,legacy=True)==(0,0)
    assert json.loads(f.read_text())==data
    with pytest.raises(ValueError,match='Fingerprint'):evaluate(case,out)
    syn=tmp_path/'legacy_syn';assert synthesize(case,out,syn,legacy=True)==(1,2)
    f=syn/'fingerprint.json';data=json.loads(f.read_text());data['ponte']=sy.LEGACY_BRIDGE_SHA256;f.write_text(json.dumps(data))
    assert synthesize(case,out,syn,legacy=True)==(0,0)
    assert json.loads(f.read_text())==data
