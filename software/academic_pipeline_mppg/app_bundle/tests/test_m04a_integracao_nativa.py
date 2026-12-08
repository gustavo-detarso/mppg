"""Integração offline do planejamento com os serviços de corpus e redação."""
import json
import pytest
from academic_pipeline import scientific_workflow as wf, scientific_wizard as wizard, scientific_writing
from app_bundle.scripts.pipeline.document_model import DocumentMetadata
from test_m03c1_scientific_workflow import project as project_fixture
from test_m03d3_redacao_integrada import prepared, approve
from test_m04a_wizard_cientifico import answers


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def project(tmp_path, request):
    root = project_fixture.__wrapped__(tmp_path)
    planning_dir = root / 'planejamento'
    planning_dir.mkdir()
    config = planning_dir / 'config.toml'
    config.write_text('[pipeline]\nexecutar_documento=false\n[openai]\nmodel="modelo-teste"\n')
    overrides = {
        'Quantidade de fontes obrigatórias': '1',
        'Fonte obrigatória 1: identificador': 'mar',
        'Fonte obrigatória 1: papel (teorica, empirica, metodologica, normativa)': 'empirica'}
    if getattr(request, 'param', None) == 'sem_fontes':
        overrides = {}
    wizard.collect(config, answers('Oceanos', overrides=overrides))
    generated = (planning_dir / 'config_cientifica.toml').read_text()
    with (root / 'busca.toml').open('a') as out:
        out.write('\n' + generated[generated.index('[planejamento_cientifico]'):])
    return root


@pytest.mark.parametrize('project', ['sem_fontes'], indirect=True)
def test_fluxo_nativo_sem_fontes_obrigatorias(prepared):
    import tomllib
    from test_m03c4_incremental_workflow import argv
    x = prepared
    config = tomllib.loads((x.root / 'busca.toml').read_text())
    assert config['planejamento_cientifico']['fontes_obrigatorias'] == []
    assert wf.main(argv(x.root, 'plano.json', 'revisar-corpus', '--executar')) == 0
    guidance = json.loads(x.path('corpus/orientacoes_planejamento.json').read_text())
    assert guidance['orientacoes'][0]['papel_planejado'] is None
    assert guidance['modelo_decisoes']['decisoes'][0]['decisao'] == 'PENDENTE'
    corpus = approve(x)
    eid = corpus['incluidos'][0]['evidencias'][0]['id_evidencia']
    selection = {'metadata': DocumentMetadata(titulo='Estudo sintético').model_dump(),
                 'evidencias_por_secao': {'s1': [eid]}, 'usar_normas': False}
    path = x.root / 'selecao.json'
    path.write_text(json.dumps(selection))
    plan, _, evidence, _, _, _ = scientific_writing.prepare(x, path.name)
    assert plan['secoes'][0]['evidencias'] == [eid] and eid in evidence


def test_fluxo_nativo_orientacao_e_redacao(prepared):
    x = prepared
    from test_m03c4_incremental_workflow import argv
    assert wf.main(argv(x.root, 'plano.json', 'revisar-corpus', '--executar')) == 0
    guidance = json.loads(x.path('corpus/orientacoes_planejamento.json').read_text())
    assert guidance['orientacoes'][0]['id'] == 'mar'
    assert guidance['orientacoes'][0]['papel_planejado'] == 'empirica'
    assert guidance['modelo_decisoes']['decisoes'][0]['decisao'] == 'PENDENTE'
    c = approve(x)
    eid = c['incluidos'][0]['evidencias'][0]['id_evidencia']
    selection = {'metadata': DocumentMetadata(titulo='Estudo sintético').model_dump(),
                 'evidencias_por_secao': {'s1': [eid]}, 'usar_normas': False}
    path = x.root / 'selecao.json'
    path.write_text(json.dumps(selection))
    plan, _, evidence, _, _, _ = scientific_writing.prepare(x, path.name)
    assert plan['secoes'][0]['evidencias'] == [eid]
    assert plan['secoes'][0]['meta_palavras'] == 500 and eid in evidence
    selection['evidencias_por_secao']['s1'] = ['alheia']
    path.write_text(json.dumps(selection))
    with pytest.raises(ValueError, match='Evidências'):
        scientific_writing.prepare(x, path.name)


def test_fluxo_nativo_selecao_normativa(prepared):
    from test_m03c4_incremental_workflow import argv
    from test_m03d2_normative import inputs, decisions, dump
    x = prepared
    manifest = inputs(x.root)
    assert wf.main(argv(x.root, 'plano.json', 'adquirir-normas', '--manifesto-normativo', manifest.name, '--executar', '--confirmar-sha256', wf.sha(manifest), '--responsavel', 'Revisor')) == 0
    _, digest, _, choices = decisions(x)
    f = dump(x.root / 'decisoes_normas.json', choices)
    assert wf.main(argv(x.root, 'plano.json', 'aprovar-normas', '--decisoes', f.name, '--executar', '--confirmar-sha256', digest, '--decisoes-sha256', wf.sha(f), '--responsavel', 'Revisor')) == 0
    approve(x)
    selection = {'metadata': DocumentMetadata(titulo='Estudo sintético').model_dump(), 'evidencias_por_secao': {'s1': ['lei1:001']}, 'usar_normas': True}
    path = x.root / 'selecao.json'; path.write_text(json.dumps(selection))
    plan, _, evidence, _, _, norms = scientific_writing.prepare(x, path.name)
    assert plan['secoes'][0]['evidencias'] == ['lei1:001']
    assert 'evidencia_normativa' in evidence['lei1:001'] and norms
    selection['usar_normas'] = False; path.write_text(json.dumps(selection))
    with pytest.raises(ValueError, match='Evidências'):
        scientific_writing.prepare(x, path.name)
