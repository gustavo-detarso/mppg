"""Integração offline da TUI com serviços científicos nativos."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from academic_pipeline import cli, scientific_workflow as workflow
from app_bundle.scripts.pipeline import academic_pipeline_tui as tui
from app_bundle.scripts.pipeline import scientific_provenance as prov
from test_m03c1_scientific_workflow import project as project_fixture, seed_consolidation
from test_m03d3_redacao_integrada import prepared as prepared_fixture, plan, api


def run_menu(monkeypatch, root, choices, extras, confirms=()):
    monkeypatch.chdir(root)
    monkeypatch.setattr(tui, 'STATE_PATH', root / 'estado-tui.json')
    monkeypatch.setenv('PYTHONPATH', str(Path(__file__).resolve().parents[2]) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    messages = []
    inputs = iter([str(root), 'plano.json', *extras])
    selections, approvals = iter(choices), iter(confirms)
    monkeypatch.setattr(tui.ui, 'input_text', lambda *a, **k: next(inputs))
    monkeypatch.setattr(tui.ui, 'menu', lambda *a, **k: next(selections))
    monkeypatch.setattr(tui.ui, 'confirm', lambda *a, **k: next(approvals))
    monkeypatch.setattr(tui.ui, 'message', lambda title, text, **k: messages.append(text))
    tui.AcademicPipelineTUI().menu_cientifico()
    return messages


def test_tui_cientifica_navegacao_e_estado(monkeypatch, tmp_path):
    project = project_fixture.__wrapped__(tmp_path)
    monkeypatch.setenv('PYTHONPATH', str(Path(__file__).resolve().parents[2]) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    messages = run_menu(monkeypatch, project, ['estado','diagnostico','pretriagem','diagnostico','avaliar','diagnostico','back'], ['', '', '--esperados 1'])
    assert 'NAO_DECIDIDA_PELO_ORQUESTRADOR' in messages[0]
    assert 'pretriagem' in messages[0]
    state = json.loads(messages[0].split("\n\n", 1)[1])
    assert state["etapas"]["pretriagem"] == "SEM_ARTEFATO"
    assert state["checkpoints"]["avaliacao"] == "SEM_FINGERPRINT"
    assert state["checkpoints"]["presente"] is False
    assert "Tema: Educação" in messages[1] and "Modelo: modelo-teste" in messages[1]
    assert "Registros: 1" in messages[1] and "Limite acumulado: 1" in messages[1]
    assert "Diagnóstico sem chamadas à API; nenhum artefato escrito" in messages[1]
    assert 'Código: 2' in messages[2] and 'Pré-requisito ausente: aquisicao/execucao.json' in messages[2]
    assert not (project / 'cientifico').exists()


def test_tui_cientifica_reutiliza_servicos_cli(monkeypatch, tmp_path):
    project = project_fixture.__wrapped__(tmp_path)
    calls, original = [], cli.main
    def observe(argv):
        calls.append(argv)
        return original(argv)
    monkeypatch.setattr(cli, 'main', observe)
    messages = run_menu(monkeypatch, project, ['balanco','diagnostico','back'], [''])
    assert calls == [['cientifico','--projeto',str(project),'--plano','plano.json','balanco']]
    assert 'Código: 2' in messages[0] and 'Pré-requisito' in messages[0]


def test_tui_cientifica_aprovacao_hash(monkeypatch, tmp_path):
    project = project_fixture.__wrapped__(tmp_path)
    x = seed_consolidation(project)
    messages = run_menu(monkeypatch, project, ['propor','executar','back'], [''], [True])
    assert 'Código: 0' in messages[0]
    proposal = x.path('proposta/proposta.json')
    digest = workflow.sha(proposal)
    proposal.write_text(proposal.read_text() + ' ' )
    options = f'--confirmar-sha256 {digest} --responsavel Pesquisador --id a'
    rejected = run_menu(monkeypatch, project, ['aprovar','executar','back'], [options], [True])
    assert 'Código: 2' in rejected[0] and not x.path('autorizacao/fila_aquisicao.json').exists()
    options = f'--confirmar-sha256 {workflow.sha(proposal)} --responsavel Pesquisador --id a'
    messages = run_menu(monkeypatch, project, ['aprovar','executar','adquirir','diagnostico','back'], [options, ''], [True])
    assert 'Código: 0' in messages[0] and x.path('autorizacao/fila_aquisicao.json').exists()
    x.path('autorizacao/revisao_autorizada.csv').write_text('alterado')
    messages = run_menu(monkeypatch, project, ['adquirir','executar','back'], [''], [True])
    assert 'Código: 2' in messages[0]
    assert not x.path('aquisicao').exists()


def test_tui_cientifica_cancelamento_retomada(monkeypatch, tmp_path):
    project = project_fixture.__wrapped__(tmp_path)
    setup = prepared_fixture.__wrapped__(project, SimpleNamespace(param='oceanos'))
    x = next(setup)
    try:
        p, key = plan(x)
        opts = f'--plano-redacao redacao.json --responsavel Pesquisador --confirmar-sha256 {prov.digest(p)} --autorizar-orcamento-sha256 {x.budget.sha}'
        client = api(key)
        with patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
            messages = run_menu(monkeypatch, project, ['redigir','executar','redigir','executar','redigir','executar','balanco','diagnostico','estado','diagnostico','back'], [opts,opts,opts,'',''], [False,True,True])
        assert client.chat.completions.create.call_count == 1
        assert all('Código: 0' in m for m in messages)
        assert x.path('redacao/documento.json').exists()
        balance = json.loads(messages[-2].split("\n\n", 1)[1])
        assert balance['textos_procurados'] == 1
        assert balance['pdf_recuperado_para_revisao'] == 1
        assert balance['decisao_final'].startswith('PENDENTE')
        state = json.loads(messages[-1].split("\n\n", 1)[1])
        assert state['etapas']['avaliar'] == 'ARTEFATO_PRESENTE_REQUER_VALIDACAO'
        assert state['corpus']['aprovacao_presente'] is True
        assert state['checkpoints']['presente'] is True
        assert state['checkpoints']['avaliacao'] == 'PROTOCOLO_PRESENTE_REQUER_VALIDACAO'
        assert state['checkpoints']['sintese'] == 'PROTOCOLO_PRESENTE_REQUER_VALIDACAO'
        budget = state['orcamento']
        assert budget['policy_sha256'] == x.budget.sha
        assert (budget['chamadas'], budget['input_confirmado'], budget['output_confirmado']) == (1, 10, 10)
        assert (budget['tokens_comprometidos'], budget['tokens_restantes']) == (20, 999980)
        assert budget['micro_usd_estimados_confirmados'] == 1 and budget['pendentes'] == 0
        assert budget['por_etapa']['redigir']['chamadas'] == 1
        assert 'entrada estimada' in messages[0] and 'saída máxima 500' in messages[0]
        assert 'custo nominal máximo estimado 1 micro-USD' in messages[0]
        assert x.checkpoint_for('redigir').is_dir()
    finally:
        setup.close()


def test_tui_cientifica_preserva_bmais(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tui, 'STATE_PATH', tmp_path / 'estado-tui.json')
    assert any(key == 'dissertacao_local_fgv' for key, _ in tui.DOCUMENT_PROFILES)
    choices = iter(['general_documents','profiles','back','exit'])
    messages = []
    monkeypatch.setattr(tui.ui, 'menu', lambda *a, **k: next(choices))
    monkeypatch.setattr(tui.ui, 'message', lambda title, text, **k: messages.append(text))
    assert tui.AcademicPipelineTUI().main_menu() == 0
    assert 'dissertacao_local_fgv' in messages[0]


def test_tui_bloqueia_repeticao_indeterminada(monkeypatch, tmp_path):
    project = project_fixture.__wrapped__(tmp_path)
    setup = prepared_fixture.__wrapped__(project, SimpleNamespace(param='oceanos'))
    x = next(setup)
    try:
        p, key = plan(x)
        opts = f'--plano-redacao redacao.json --responsavel Pesquisador --confirmar-sha256 {prov.digest(p)} --autorizar-orcamento-sha256 {x.budget.sha}'
        client = api(key)
        client.chat.completions.create.side_effect = TimeoutError('transporte interrompido')
        with patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
            messages = run_menu(monkeypatch, project, ['redigir','executar','redigir','executar','back'], [opts,opts], [True,True])
        assert client.chat.completions.create.call_count == 1
        assert 'Código: 2' in messages[0] and 'Código: 2' in messages[1]
        assert 'indeterminada' in messages[1].lower()
        assert not x.path('redacao/documento.json').exists()
    finally:
        setup.close()


def test_tui_interfaces_dissertacao_e_minuta(monkeypatch, tmp_path):
    from academic_pipeline import minuta_tui
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(minuta_tui, '_STATE', tmp_path / 'estado-minuta.json')
    monkeypatch.setattr(tui, 'STATE_PATH', tmp_path / 'estado-tui.json')
    choices = iter(['general_documents','minuta','check','choose','back','original','profiles','back','exit'])
    messages = []
    monkeypatch.setattr(tui.ui, 'menu', lambda *a, **kw: next(choices))
    monkeypatch.setattr(tui.ui, 'input_text', lambda *a, **kw: str(tmp_path / 'ausente.toml'))
    monkeypatch.setattr(tui.ui, 'message', lambda title, text, **kw: messages.append(text))
    assert minuta_tui.run_with_minuta_menu(lambda: tui.AcademicPipelineTUI().main_menu()) == 0
    assert any('Selecione uma minuta' in text for text in messages)
    assert any('Arquivo não encontrado' in text for text in messages)
    assert any('dissertacao_local_fgv' in text for text in messages)
    assert not (tmp_path / 'estado-minuta.json').exists()


def test_tui_dissertacao_conferencia_de_insumos(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tui, 'STATE_PATH', tmp_path / 'estado-tui.json')
    config = tmp_path / 'dissertacao.toml'
    config.write_text('[documento]\ntipo_documento="dissertacao"\n[instituicao]\nperfil="fgv"\n')
    app = tui.AcademicPipelineTUI()
    app.state['active_config'] = str(config)
    messages = []
    choices = iter(['general_documents', 'resume', 'back', 'exit'])
    monkeypatch.setattr(tui.ui, 'menu', lambda *a, **kw: next(choices))
    monkeypatch.setattr(tui.ui, 'message', lambda title, text, **kw: messages.append(text))
    monkeypatch.setattr(tui.ui, 'confirm', lambda *a, **kw: False)
    assert app.main_menu() == 0
    assert any('TOML ativo:' in text and str(config) in text for text in messages)
    assert not (tmp_path / 'estado-tui.json').exists()


def test_tui_minuta_sintetica_valida(monkeypatch, tmp_path):
    from academic_pipeline import minuta_tui
    import hashlib
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(minuta_tui, '_STATE', tmp_path / 'estado-minuta.json')
    monkeypatch.setattr(tui, 'STATE_PATH', tmp_path / 'estado-tui.json')
    project = tmp_path / 'minuta'
    config = project / 'minuta.toml'
    choices = iter(['general_documents', 'minuta', 'new', 'check', 'back', 'back', 'exit'])
    answers = iter([str(project), 'estudo', 'Título sintético', 'Autora fictícia', 'Orientador fictício', '01/01/2025'])
    messages = []
    monkeypatch.setattr(tui.ui, 'menu', lambda *a, **kw: next(choices))
    monkeypatch.setattr(tui.ui, 'input_text', lambda *a, **kw: next(answers))
    monkeypatch.setattr(tui.ui, 'message', lambda title, text, **kw: messages.append((title, text)))
    assert minuta_tui.run_with_minuta_menu(lambda: tui.AcademicPipelineTUI().main_menu()) == 0
    source = project / 'conteudo.org'
    assert config.is_file() and source.is_file()
    title, result = next((title, text) for title, text in messages if title == 'Validação OK')
    check = json.loads(result)
    assert check['status'] == 'OK' and check['config'] == str(config)
    assert check['fonte_org'] == str(source) and check['destino'] == str(project / 'saida' / 'estudo')
    assert check['arquivo_fonte_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert not (project / 'saida').exists()
