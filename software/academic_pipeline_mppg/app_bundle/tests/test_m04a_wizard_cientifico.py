import json
import pytest
from academic_pipeline import scientific_wizard, scientific_workflow

@pytest.fixture(autouse=True)
def isolated_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


POLICY = {'versao': 1, 'modelo': 'modelo-ficticio', 'limite_tokens': 10000,
          'limite_micro_usd': 10000, 'limite_chamadas': 3, 'max_completion_tokens': 1000,
          'entrada_micro_usd_por_milhao': 1, 'saida_micro_usd_por_milhao': 1}


def setup_project(root):
    config = root / 'config.toml'
    config.write_text('[pipeline]\nexecutar_documento = false\n[openai]\nmodel = "modelo-ficticio"\n[paths]\nresearch_prefix = "estudo"\n', encoding='utf-8')
    (root / 'fontes').mkdir()
    import hashlib
    pdf = root / 'fontes' / 'fonte.pdf'
    pdf.write_bytes(b'%PDF-1.4\nfonte sintetica\n%%EOF')
    (root / 'candidatos.json').write_text(json.dumps([{'id_registro': 'r1', 'titulo': 'Estudo sintético'}]))
    (root / 'manifesto.json').write_text(json.dumps([{'id': 'fonte-1', 'titulo': 'Fonte sintética', 'sha256': hashlib.sha256(pdf.read_bytes()).hexdigest()}]))
    (root / 'orcamento.json').write_text(json.dumps(POLICY))
    return config


def answers(domain, normas='', overrides=None):
    values = {'Tema': domain, 'Pergunta de pesquisa': 'Como investigar?',
              'Objetivos': 'Investigar', 'Metodologia': 'Análise qualitativa',
              'Tipos de fontes (separados por vírgula)': 'artigos',
              'Buscas (separadas por ponto e vírgula)': 'busca sintética',
              'Seção 1: título': 'Introdução', 'Recorte científico': 'Recorte sintético', 'Critérios de inclusão (separados por ponto e vírgula)': 'Estudos pertinentes', 'Critérios de exclusão (separados por ponto e vírgula)': 'Estudos fora do recorte', 'Normas opcionais': normas}
    values.update(overrides or {})
    return lambda label, default: values.get(label, default)


def test_wizard_cientifico_plano_valido(tmp_path):
    config = setup_project(tmp_path)
    path = scientific_wizard.collect(config, answers('Educação'))
    workflow = scientific_workflow.Workflow(tmp_path, path.name)
    assert workflow.data['quotas'] == {'busca_1': 1}
    assert workflow.state()['orcamento']['chamadas'] == 0
    assert not (tmp_path / 'cientifico').exists()


def test_wizard_dois_dominios(tmp_path):
    for domain in ('Educação', 'Ecologia'):
        root = tmp_path / domain
        root.mkdir()
        scientific_wizard.collect(setup_project(root), answers(domain))
        data = json.loads((root / 'planejamento_cientifico.json').read_text())
        assert data['planejamento']['tema'] == domain
        assert data['estado'] == 'NAO_APROVADO'


def test_wizard_fontes_normativas_opcionais(tmp_path):
    scientific_wizard.collect(setup_project(tmp_path), answers('Ecologia'))
    data = json.loads((tmp_path / 'planejamento_cientifico.json').read_text())
    assert data['planejamento']['normas'] == ''
    assert 'normativo' not in json.loads((tmp_path / 'plano_cientifico.json').read_text())


def test_wizard_orcamento_sem_api(tmp_path):
    config = setup_project(tmp_path)
    (tmp_path / 'orcamento.json').write_text(json.dumps(POLICY | {'modelo': 'outro'}))
    with pytest.raises(ValueError, match='Modelo'):
        scientific_wizard.collect(config, answers('Educação'))
    assert not (tmp_path / 'cientifico').exists()


def test_wizard_preserva_layouts_legados(tmp_path):
    config = setup_project(tmp_path)
    original = config.read_bytes()
    scientific_wizard.collect(config, answers('Educação'))
    assert b'[pipeline]' in config.read_bytes()
    assert b'executar_documento = false' in original
    with pytest.raises(ValueError, match='já existe'):
        scientific_wizard.collect(config, answers('Educação'))


def test_wizard_recusa_papel_fonte_e_caminho_externo(tmp_path):
    config = setup_project(tmp_path)
    with pytest.raises(ValueError, match='Papel'):
        scientific_wizard.collect(config, answers('Educação', overrides={
            'Quantidade de fontes obrigatórias': '1',
            'Fonte obrigatória 1: identificador': 'fonte-1',
            'Fonte obrigatória 1: papel (teorica, empirica, metodologica, normativa)': 'inexistente'}))
    with pytest.raises(ValueError, match='relativo'):
        scientific_wizard.collect(config, answers('Educação', overrides={'Candidatos JSON, caminho relativo': '../fora.json'}))
    assert not (tmp_path / 'plano_cientifico.json').exists()


def test_wizard_isola_layout_na_configuracao_cientifica(tmp_path):
    import tomllib
    config = setup_project(tmp_path)
    with config.open('a') as file:
        file.write('\n[layout]\nmodelo = "fgv"\n')
    scientific_wizard.collect(config, answers('Educação'))
    cfg = tomllib.loads(config.read_text())
    assert cfg['layout']['modelo'] == 'fgv'
    assert cfg['pesquisa']['tema'] == 'Educação'
    assert cfg['planejamento_cientifico']['secoes'][0]['meta_palavras'] == 500
    before = scientific_workflow.Workflow(tmp_path, 'plano_cientifico.json').identity
    config.write_text(config.read_text().replace('modelo = "fgv"', 'modelo = "outro"'))
    assert scientific_workflow.Workflow(tmp_path, 'plano_cientifico.json').identity == before


def test_buscas_planejadas_chegam_ao_adaptador(tmp_path):
    import tomllib
    from app_bundle.scripts.pipeline.prisma_busca_externa import _strategy_rows
    config = setup_project(tmp_path)
    scientific_wizard.collect(config, answers('Ecologia'))
    cfg = tomllib.loads((tmp_path / 'config_cientifica.toml').read_text())
    rows = _strategy_rows(cfg['busca_prisma'], fallback_query='')
    assert [row['consulta'] for row in rows] == ['busca sintética']


def test_fonte_obrigatoria_verificada(tmp_path):
    import hashlib
    config = setup_project(tmp_path)
    pdf = tmp_path / 'fontes' / 'fonte.pdf'
    pdf.write_bytes(b'%PDF-1.4\nconteudo sintetico\n%%EOF')
    (tmp_path / 'manifesto.json').write_text(json.dumps([{'id': 'fonte-1', 'titulo': 'Fonte sintética', 'sha256': hashlib.sha256(pdf.read_bytes()).hexdigest()}]))
    opts = {'Quantidade de fontes obrigatórias': '1', 'Fonte obrigatória 1: identificador': 'ausente', 'Fonte obrigatória 1: papel (teorica, empirica, metodologica, normativa)': 'empirica'}
    with pytest.raises(ValueError, match='ausentes'):
        scientific_wizard.collect(config, answers('Ecologia', overrides=opts))
    opts['Fonte obrigatória 1: identificador'] = 'fonte-1'
    scientific_wizard.collect(config, answers('Ecologia', overrides=opts))
    data = json.loads((tmp_path / 'planejamento_cientifico.json').read_text())
    assert data['planejamento']['fontes_obrigatorias'] == [{'id': 'fonte-1', 'papel': 'empirica'}]
    assert data['planejamento']['secoes'][0]['evidencias'] == []


@pytest.mark.parametrize('dominio,consulta', [('Ecologia', 'conservação urbana'), ('Educação', 'aprendizagem escolar')])
def test_entrada_wizard_real(tmp_path, monkeypatch, dominio, consulta):
    import builtins
    import tomllib
    from app_bundle.scripts.pipeline import academic_pipeline_toml_generator_interativo as wizard
    monkeypatch.chdir(tmp_path)
    setup_project(tmp_path)
    (tmp_path / 'orcamento.json').write_text(json.dumps(POLICY | {'modelo': 'gpt-5.4'}))
    values = {'Tema': dominio, 'Pergunta de pesquisa': 'Como investigar?', 'Objetivos': 'Investigar conservação', 'Metodologia': 'Estudo qualitativo', 'Tipos de fontes': 'artigos', 'Buscas': consulta, 'Seção 1: título': 'Introdução', 'Caminho do document.json existente': 'documento.json', 'Recorte científico': 'Recorte sintético', 'Critérios de inclusão (separados': 'Estudos pertinentes', 'Critérios de exclusão (separados': 'Estudos fora do recorte'}
    seen = []
    def answer(prompt=''):
        seen.append(prompt)
        if len(seen) > 200: raise AssertionError('Perguntas repetidas: ' + prompt)
        for key, value in values.items():
            if prompt.startswith(key): return value
        return ''
    monkeypatch.setattr(builtins, 'input', answer)
    assert wizard.main(['--profile', 'somente_renderizar_fgv', '--project-dir', str(tmp_path), '--no-clear', '--planejamento-cientifico']) == 0
    cfg = tomllib.loads((tmp_path / 'paper_meu_tema.toml').read_text())
    assert cfg['busca_prisma']['estrategias'][0]['consultas'] == [consulta]
    assert json.loads((tmp_path / 'planejamento_cientifico.json').read_text())['estado'] == 'NAO_APROVADO'

    import subprocess, sys
    result = subprocess.run([sys.executable, '-m', 'academic_pipeline', '--config', str(tmp_path / 'config_cientifica.toml'), '--check-config'], capture_output=True, text=True, timeout=30, cwd=tmp_path, env={**__import__('os').environ, 'PYTHONPATH': str(__import__('pathlib').Path(__file__).resolve().parents[2])})
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'Status: OK' in result.stdout
    assert cfg['pesquisa']['tema'] == dominio
    assert cfg['pipeline']['executar_documento'] is True


def test_planejamento_usado_pela_consolidacao(tmp_path):
    import tomllib
    from app_bundle.scripts.pipeline.prisma_consolidacao_reuso import candidates
    config = setup_project(tmp_path)
    scientific_wizard.collect(config, answers('Ecologia'))
    cfg = tomllib.loads((tmp_path / 'config_cientifica.toml').read_text())
    row = {'id_registro': 'r1', 'titulo': 'Estudo sintético', 'doi': '', 'ano': '2024',
           'autores': 'Autor', 'resumo': 'Resumo', 'url_pdf_aberto': '',
           'bloco_tematico_ia': 'busca sintética', 'recomendacao_ia': 'REVISAR_HUMANO',
           'escore_aderencia_ia': '20'}
    result, pairs = candidates([row], [], cfg)
    assert result[0]['bloco_id'] == 'busca_1'
    assert result[0]['autorizar_aquisicao'] == 'PENDENTE'
    assert pairs == []


def test_layout_ficha_fgv_preservado():
    from app_bundle.scripts.pipeline import academic_pipeline_toml_generator_interativo as wizard
    preset = next(p for p in wizard.PRESETS if p.key == 'fichamento_fgv')
    layouts = wizard.available_layouts_for_institution('fgv')
    assert 'fichamento_qualitativo' in layouts
    assert wizard.default_layout_for_preset('fgv', preset) == 'atividade_fgv'


def test_diagnostico_entradas_reais_e_falhas(tmp_path):
    from app_bundle.scripts.pipeline import prisma_pretriagem_reuso as pre, prisma_consolidacao_reuso as cons
    config = setup_project(tmp_path)
    (tmp_path / 'candidatos.json').write_text('[]')
    with pytest.raises(ValueError, match='candidatos'):
        scientific_wizard.collect(config, answers('Ecologia'))
    (tmp_path / 'candidatos.json').write_text(json.dumps([{'id_registro': 'r1'}]))
    (tmp_path / 'manifesto.json').write_text('[]')
    with pytest.raises(ValueError, match='Manifesto'):
        scientific_wizard.collect(config, answers('Ecologia'))
    # Reconstituir entrada verificada e usar os adaptadores diretamente.
    import hashlib
    pdf = tmp_path / 'fontes' / 'fonte.pdf'
    (tmp_path / 'manifesto.json').write_text(json.dumps([{'id': 'fonte-1', 'titulo': 'Fonte', 'sha256': hashlib.sha256(pdf.read_bytes()).hexdigest()}]))
    scientific_wizard.collect(config, answers('Ecologia'))
    cfg, model, rows = pre.prepare(tmp_path / 'config_cientifica.toml', tmp_path / 'candidatos.json', 1)
    assert cfg['pesquisa']['recorte'] == 'Recorte sintético'
    assert cfg['busca_prisma']['criterios_inclusao'] and cfg['busca_prisma']['criterios_exclusao']
    assert model == 'modelo-ficticio' and rows[0]['id_registro'] == 'r1'
    assert cons.local_sources(tmp_path / 'manifesto.json', tmp_path / 'fontes')[0]['id'] == 'fonte-1'
    with pytest.raises(ValueError, match='Quantidade'):
        pre.prepare(tmp_path / 'config_cientifica.toml', tmp_path / 'candidatos.json', 2)


def test_vinculo_redacao_exige_corpus_e_evidencia(tmp_path):
    scientific_wizard.collect(setup_project(tmp_path), answers('Ecologia', overrides={
        'Quantidade de fontes obrigatórias': '1', 'Fonte obrigatória 1: identificador': 'fonte-1',
        'Fonte obrigatória 1: papel (teorica, empirica, metodologica, normativa)': 'empirica'}))
    planning = json.loads((tmp_path / 'planejamento_cientifico.json').read_text())
    corpus = {'natureza': 'CORPUS_ACADEMICO_APROVADO_PELO_RESPONSAVEL', 'incluidos': [
        {'documento': {'id': 'fonte-1'}, 'evidencias': [{'id_evidencia': 'e1', 'autorizacao_redacao': 'AUTORIZADA_PELO_RESPONSAVEL'}]}]}
    plan = scientific_wizard.bind_writing_plan(planning, corpus, {}, {'s1': ['e1']})
    assert plan['secoes'][0]['evidencias'] == ['e1']
    assert plan['secoes'][0]['meta_palavras'] == 500
    assert plan['corpus_digest'] == __import__('academic_pipeline.scientific_corpus', fromlist=['digest']).digest(corpus)
    with pytest.raises(ValueError, match='Evidências'):
        scientific_wizard.bind_writing_plan(planning, corpus, {}, {'s1': ['inexistente']})
    with pytest.raises(ValueError, match='Fonte obrigatória'):
        scientific_wizard.bind_writing_plan(planning, corpus | {'incluidos': []}, {}, {'s1': ['e1']})


def test_geracao_ficha_fgv_preserva_layout_com_planejamento(tmp_path, monkeypatch):
    import builtins
    import tomllib
    from app_bundle.scripts.pipeline import academic_pipeline_toml_generator_interativo as wizard
    configs = []
    for scientific in (False, True):
        root = tmp_path / str(scientific)
        root.mkdir()
        monkeypatch.chdir(root)
        setup_project(root)
        (root / 'orcamento.json').write_text(json.dumps(POLICY | {'modelo': 'gpt-5.4'}))
        values = {'Tema': 'Ecologia', 'Pergunta de pesquisa': 'Como investigar?', 'Objetivos': 'Investigar',
                  'Metodologia': 'Qualitativa', 'Tipos de fontes': 'artigos', 'Buscas': 'ecologia',
                  'Seção 1: título': 'Introdução', 'Recorte científico': 'Cidade',
                  'Critérios de inclusão (separados': 'Pertinentes', 'Critérios de exclusão (separados': 'Não pertinentes', 'Caminho do conteúdo local': str(root / 'fontes' / 'fonte.pdf'), 'Caminho da pasta de documentos': 'fontes', 'Caminho do documentos-base.zip': 'corpus.zip', 'Arquivo/pasta/ZIP com o modelo': 'roteiro.txt'}
        seen = []
        def answer(prompt=''):
            seen.append(prompt)
            if len(seen) > 150: raise AssertionError(prompt)
            return next((value for key, value in values.items() if prompt.startswith(key)), '')
        monkeypatch.setattr(builtins, 'input', answer)
        argv = ['--profile', 'fichamento_fgv', '--project-dir', str(root), '--no-clear']
        if scientific: argv.append('--planejamento-cientifico')
        assert wizard.main(argv) == 0
        generated = next(p for p in root.glob('*.toml') if p.name not in ('config.toml', 'config_cientifica.toml'))
        configs.append(tomllib.loads(generated.read_text()))
    for key in ('layout', 'docx', 'instituicao'):
        assert configs[0].get(key) == configs[1].get(key)
    assert configs[0].get('layout') or configs[0].get('docx')


def test_planejamento_inicial_sem_corpus_e_orientacao(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = tmp_path / 'config.toml'
    config.write_text('[pipeline]\nexecutar_documento = false\n[openai]\nmodel = "modelo-ficticio"\n')
    scientific_wizard.collect(config, answers('Ecologia', overrides={
        'Quantidade de fontes obrigatórias': '1', 'Fonte obrigatória 1: identificador': 'fonte-1',
        'Fonte obrigatória 1: papel (teorica, empirica, metodologica, normativa)': 'empirica'}))
    planning = json.loads((tmp_path / 'planejamento_cientifico.json').read_text())
    assert planning['diagnostico']['pretriagem'].startswith('PENDENTE')
    assert planning['diagnostico']['redacao'].startswith('PENDENTE')
    proposal = {'documentos': [{'documento': {'id': 'fonte-1'}}]}
    guidance = scientific_wizard.corpus_review_guidance(planning, proposal
    )
    assert guidance['modelo_decisoes']['decisoes'][0]['decisao'] == 'PENDENTE'
    assert guidance['orientacoes'][0]['papel_planejado'] == 'empirica'
    assert guidance['orientacoes'][0]['tipos_fontes_planejados'] == ['artigos']
    assert guidance['secoes_planejadas'][0]['evidencias'] == []
    with pytest.raises(ValueError, match='ausente'): scientific_wizard.corpus_review_guidance(planning, {'documentos': []})


def test_colisao_entrada_plano_pendente(tmp_path):
    config = tmp_path / 'config.toml'
    config.write_text('[pipeline]\nexecutar_documento = false\n[openai]\nmodel = "modelo-ficticio"\n')
    with pytest.raises(ValueError, match='colis'):
        scientific_wizard.collect(config, answers('Ecologia', overrides={'Candidatos JSON, caminho relativo': 'plano_cientifico.json'}))
    assert not (tmp_path / 'plano_cientifico.json').exists()


@pytest.mark.parametrize('label,value', [
    ('Candidatos JSON, caminho relativo', 'cientifico/pesquisa/candidatos.json'),
    ('Manifesto JSON, caminho relativo', 'cientifico/pesquisa/manifesto.json'),
    ('Diretório de fontes, caminho relativo', 'cientifico'),
    ('Política de orçamento JSON, caminho relativo', 'cientifico/pesquisa/orcamento.json'),
])
def test_entrada_pendente_sobrepoe_saida(tmp_path, label, value):
    config = tmp_path / 'config.toml'
    original = '[pipeline]\nexecutar_documento = false\n[openai]\nmodel = "modelo-ficticio"\n'
    config.write_text(original)
    with pytest.raises(ValueError, match='separadas'):
        scientific_wizard.collect(config, answers('Ecologia', overrides={label: value}))
    assert config.read_text() == original
    assert not (tmp_path / 'plano_cientifico.json').exists()
