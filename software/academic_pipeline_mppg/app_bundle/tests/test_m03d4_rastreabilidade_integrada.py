"""Integração offline dos vínculos estruturados D3/D4."""
import json
from unittest.mock import patch
from test_m03d3_redacao_integrada import prepared, plan, api, execute, authorized
from test_m03c4_incremental_workflow import argv
from test_m03c1_scientific_workflow import project
from academic_pipeline import scientific_workflow as w


def draft(x):
    p, key = plan(x)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(api(key), 'modelo-teste')):
        assert execute(x, p, *authorized(x, p)) == 0
    return p, key


def trace(x, *args):
    return w.main(argv(x.root, 'plano.json', 'rastrear', '--plano-redacao', 'redacao.json', *args))


def test_rastreabilidade_paragrafo_e_paginas(prepared):
    x = prepared; _, key = draft(x)
    assert trace(x, '--executar') == 0
    r = json.loads(x.path('redacao/rastreabilidade.json').read_text())
    p = r['paragrafos'][0]; e = p['evidencias'][0]
    assert p['id'] == 'analise:1' and e['id'] == key
    assert e['pagina_fisica_pdf'] == 1 and e['pagina_editorial'] is None
    assert e['paginas_editoriais_documento'] == 'SEM_FOLIO'
    assert e['tipo'] == 'RESULTADO' and e['proveniencia_documento']['sha256']
    assert p['citacoes_resolvidas'] and r['auditoria_semantica'] == 'PENDENTE_D5'
    assert trace(x, '--executar') == 0


def test_rastreabilidade_evidencia_alheia_recusada(prepared):
    x = prepared; draft(x)
    path = x.path('redacao/manifesto_minuta.json'); data = json.loads(path.read_text())
    data['paragrafos'][0]['evidencias'] = ['alheia:001']
    path.write_text(json.dumps(data))
    assert trace(x, '--executar') == 2
    assert not x.path('redacao/rastreabilidade.json').exists()


def test_rastreabilidade_citacao_deterministica(prepared):
    x = prepared; draft(x)
    assert trace(x, '--executar') == 0
    document = x.path('redacao/documento.json'); d = json.loads(document.read_text())
    d['sections'][0]['blocks'][0]['content'][1]['keys'] = ['inventada']
    document.write_text(json.dumps(d))
    assert trace(x) == 2


def test_rastreabilidade_alteracao_invalida_dependencias(prepared):
    x = prepared; draft(x)
    assert trace(x, '--executar') == 0
    path = x.root / 'redacao.json'; p = json.loads(path.read_text())
    p['secoes'][0]['contexto'] = 'Contexto modificado'
    path.write_text(json.dumps(p))
    assert trace(x, '--executar') == 2


def test_rastreabilidade_recorte_normativo(prepared):
    from test_m03d2_normative import inputs, decisions, dump
    x = prepared
    manifest = inputs(x.root)
    assert w.main(argv(x.root, 'plano.json', 'adquirir-normas', '--manifesto-normativo', manifest.name, '--executar', '--confirmar-sha256', w.sha(manifest), '--responsavel', 'Revisor')) == 0
    _, digest, _, choices = decisions(x)
    decision_file = dump(x.root / 'decisoes_normas.json', choices)
    assert w.main(argv(x.root, 'plano.json', 'aprovar-normas', '--decisoes', decision_file.name, '--executar', '--confirmar-sha256', digest, '--decisoes-sha256', w.sha(decision_file), '--responsavel', 'Revisor')) == 0
    p, key = plan(x)
    p['usar_normas'] = True; p['secoes'][0]['evidencias'].append('lei1:001')
    (x.root / 'redacao.json').write_text(json.dumps(p))
    client = api(key)
    body = {'paragrafos': [{'texto': 'Análise sintética.', 'evidencias': [key, 'lei1:001']}]}
    client.chat.completions.create.return_value.choices[0].message.content = json.dumps(body)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
        assert execute(x, p, *authorized(x, p)) == 0
    assert trace(x, '--executar') == 0
    report = json.loads(x.path('redacao/rastreabilidade.json').read_text())
    norm = report['paragrafos'][0]['evidencias'][1]
    assert norm['tipo'] == 'NORMATIVA' and norm['recorte']['dispositivo'] == 'art. 1º'
    doc = json.loads(x.path('redacao/documento.json').read_text())
    assert doc['sections'][0]['blocks'][0]['content'][2]['suffix'] == ' — art. 1º'


def test_rastreabilidade_multiplos_paragrafos_e_secoes(prepared, tmp_path):
    from test_m03d2_normative import inputs, decisions, dump
    from app_bundle.scripts.pipeline.document_model import AcademicDocument
    from app_bundle.scripts.pipeline.render_org_latex import render_org_latex
    from app_bundle.scripts.pipeline import scientific_provenance as prov
    x = prepared
    source = inputs(x.root)
    assert w.main(argv(x.root, 'plano.json', 'adquirir-normas', '--manifesto-normativo', source.name, '--executar', '--confirmar-sha256', w.sha(source), '--responsavel', 'Revisor')) == 0
    _, digest, _, choices = decisions(x)
    choice = dump(x.root / 'decisoes_normas.json', choices)
    assert w.main(argv(x.root, 'plano.json', 'aprovar-normas', '--decisoes', choice.name, '--executar', '--confirmar-sha256', digest, '--decisoes-sha256', w.sha(choice), '--responsavel', 'Revisor')) == 0
    p, key = plan(x)
    p['usar_normas'] = True
    p['secoes'][0]['evidencias'].append('lei1:001')
    p['secoes'].append(dict(p['secoes'][0], id='outra', titulo='Outra'))
    (x.root / 'redacao.json').write_text(json.dumps(p))
    client = api(key)
    answers = [
        {'paragrafos': [{'texto': 'Hipótese sintética.', 'evidencias': [key], 'natureza_afirmacao': 'HIPOTESE'}, {'texto': 'Inferência sintética.', 'evidencias': ['lei1:001'], 'natureza_afirmacao': 'INFERENCIA_AUTOR'}]},
        {'paragrafos': [{'texto': 'Achado sintético.', 'evidencias': [key], 'natureza_afirmacao': 'ACHADO_EMPIRICO'}]},
    ]
    def respond(**kwargs):
        from types import SimpleNamespace
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(answers.pop(0))))], usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10, total_tokens=20), id='ficticio')
    client.chat.completions.create.side_effect = respond
    with patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
        assert execute(x, p, *authorized(x, p)) == 0
    paths = [x.path('redacao/' + n) for n in ('documento.json', 'manifesto_minuta.json', 'referencias_aprovadas.bib')]
    original = [f.read_bytes() for f in paths]
    assert trace(x, '--executar') == 0
    assert [f.read_bytes() for f in paths] == original
    report = json.loads(x.path('redacao/rastreabilidade.json').read_text())
    assert [a['id'] for a in report['paragrafos']] == ['analise:1', 'analise:2', 'outra:1']
    assert [a['natureza_afirmacao_declarada'] for a in report['paragrafos']] == ['HIPOTESE', 'INFERENCIA_AUTOR', 'ACHADO_EMPIRICO']
    assert all(a['interpretacao_semantica'] == 'PENDENTE_D5' for a in report['paragrafos'])
    doc = AcademicDocument.model_validate_json(paths[0].read_text())
    org = render_org_latex(doc, tmp_path / 'minuta.org', 'referencias_aprovadas.bib', cfg={})
    assert 'Hipótese sintética.' in org and 'art. 1º' in org
    manifest = json.loads(paths[1].read_text())
    manifest['paragrafos'][0]['evidencias'] = ['lei1:001']
    paths[1].write_text(json.dumps(manifest))
    assert trace(x) == 2
    manifest['paragrafos'][0]['evidencias'] = ['outro-corpus:001']
    paths[1].write_text(json.dumps(manifest))
    assert trace(x) == 2
    paths[1].write_bytes(original[1])
    doc_data = json.loads(paths[0].read_text())
    doc_data['sections'][0]['blocks'][0]['content'][1]['keys'] = ['inexistente']
    paths[0].write_text(json.dumps(doc_data))
    manifest = json.loads(paths[1].read_text())
    manifest['documento_sha256'] = prov.digest(doc_data)
    paths[1].write_text(json.dumps(manifest))
    assert trace(x) == 2


def test_rastreabilidade_localizador_bibliografico_aprovado():
    from academic_pipeline import scientific_writing as writing
    evidence = {
        'emp:1': {'fonte': 'fonte_empirica', 'evidencia': {'pagina_editorial': 42}},
        'dou:1': {'fonte': 'fonte_doutrinaria', 'evidencia': {'pagina_editorial': '17'}},
        'norm:1': {'fonte': 'lei', 'evidencia_normativa': {'dispositivo': 'art. 1º'}},
    }
    spec = {'id': 's', 'titulo': 'Seção', 'evidencias': list(evidence)}
    value = {'paragrafos': [{'texto': 'Texto sintético.', 'evidencias': list(evidence)}]}
    result = writing.section_from_response(value, spec, evidence)
    assert result == writing.section_from_response(value, spec, evidence)
    citations = result['blocks'][0]['content'][1:]
    assert [(c['keys'], c['suffix']) for c in citations] == [(['fonte_empirica'], ' — p. 42'), (['fonte_doutrinaria'], ' — p. 17'), (['lei'], ' — art. 1º')]
    evidence['emp:1']['evidencia']['pagina_editorial'] = None
    assert writing.section_from_response(value, spec, evidence)['blocks'][0]['content'][1]['suffix'] == ''
    evidence['emp:1']['evidencia']['pagina_editorial'] = r'\input{falso}'
    import pytest
    with pytest.raises(ValueError):
        writing.section_from_response(value, spec, evidence)


def test_natureza_declarada_prosa_neutra_no_documento_e_org(prepared, tmp_path):
    from app_bundle.scripts.pipeline.document_model import AcademicDocument
    from app_bundle.scripts.pipeline.render_org_latex import render_org_latex
    x = prepared
    p, key = plan(x)
    client = api(key)
    naturezas = ['HIPOTESE', 'INFERENCIA_AUTOR', 'ACHADO_EMPIRICO', 'NAO_DECLARADA']
    textos = ['A relação permanece possível.', 'A relação apresenta variação.',
              'A relação foi observada.', 'A relação será examinada.']
    client.chat.completions.create.return_value.choices[0].message.content = json.dumps(
        {'paragrafos': [{'texto': texto, 'evidencias': [key], 'natureza_afirmacao': natureza}
                        for texto, natureza in zip(textos, naturezas)]})
    with patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
        assert execute(x, p, *authorized(x, p)) == 0
    assert trace(x, '--executar') == 0
    raw = json.loads(x.path('redacao/documento.json').read_text())
    blocks = raw['sections'][0]['blocks']
    labels = ['Hipótese', 'Inferência do autor', 'Achado empírico', 'Não declarada']
    for block, texto, label in zip(blocks, textos, labels):
        assert block['content'][0]['text'] == texto
        assert block['content'][-1]['text'] == ' [Natureza declarada: ' + label + ']'
    doc = AcademicDocument.model_validate(raw)
    org = render_org_latex(doc, tmp_path / 'naturezas.org', 'referencias_aprovadas.bib', cfg={})
    for texto, label in zip(textos, labels):
        assert texto in org
        assert 'Natureza declarada: ' + label in org
    blocks[0]['content'][-1]['text'] = ' [Natureza declarada: Achado empírico]'
    from app_bundle.scripts.pipeline import scientific_provenance as prov
    path = x.path('redacao/documento.json')
    path.write_text(json.dumps(raw))
    manifest_path = x.path('redacao/manifesto_minuta.json')
    manifest = json.loads(manifest_path.read_text())
    manifest['documento_sha256'] = prov.digest(raw)
    manifest_path.write_text(json.dumps(manifest))
    assert trace(x) == 2


def test_rastreabilidade_fluxo_classes_paginas_e_citacoes(project, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from academic_pipeline import scientific_corpus as corpus
    from app_bundle.scripts.pipeline import prisma_avaliacao_reuso as av
    from app_bundle.scripts.pipeline import scientific_provenance as prov
    from app_bundle.scripts.pipeline.document_model import AcademicDocument, DocumentMetadata
    from app_bundle.scripts.pipeline.render_org_latex import render_org_latex
    from test_m03c4_incremental_workflow import seed, acquire, dispatch
    from test_m03a22_proveniencia import synth_result
    from test_m03d2_normative import inputs, decisions, dump
    from test_prisma_aquisicao_reuso import row

    policy = {'versao': 1, 'modelo': 'modelo-teste', 'limite_tokens': 1000000,
              'limite_micro_usd': 1000000, 'limite_chamadas': 5, 'max_completion_tokens': 500,
              'entrada_micro_usd_por_milhao': 1, 'saida_micro_usd_por_milhao': 1}
    (project / 'orcamento.json').write_text(json.dumps(policy))
    config = json.loads((project / 'plano.json').read_text())
    config['orcamento'] = 'orcamento.json'
    (project / 'plano.json').write_text(json.dumps(config))
    seed(project, [row('fonte', 99)])
    x = acquire(project)
    page = {'pagina_pdf': 1, 'pagina_editorial': 42,
            'texto': ('Observação empírica sintética de uma amostra. ' * 12 +
                      'Argumento doutrinário sintético sobre o conceito. ' * 12)}
    client = Mock(); client.with_options.return_value = client
    client.base_url = 'https://api.openai.com/v1'
    def respond(**kwargs):
        data = json.loads(kwargs['messages'][1]['content'])
        if 'trechos' in data:
            segments = data['trechos']
            body = {'observacao': 'ok', 'evidencias': [
                {'id_trecho': segments[0]['id_trecho'], 'categoria': 'RESULTADO', 'interpretacao': 'Observação'},
                {'id_trecho': segments[1]['id_trecho'], 'categoria': 'ARGUMENTO', 'interpretacao': 'Argumento'}]}
        else:
            body = synth_result(data['dados'])
            body['classificacoes'][0]['classe'] = 'EMPIRICA_ORIGINAL'
            body['classificacoes'][1]['classe'] = 'DOUTRINARIA_NORMATIVA'
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(body)))],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10, total_tokens=20), id='ficticio')
    client.chat.completions.create.side_effect = respond
    with patch.object(w.subprocess, 'run', side_effect=dispatch), patch.object(av, 'extract', return_value=[page]), patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
        assert w.main(argv(project, 'plano.json', 'avaliar', '--esperados', '1', '--executar', '--autorizar-orcamento-sha256', x.budget.sha)) == 0
        assert w.main(argv(project, 'plano.json', 'sintetizar', '--executar', '--autorizar-orcamento-sha256', x.budget.sha)) == 0
        assert w.main(argv(project, 'plano.json', 'revisar-corpus', '--executar')) == 0
        proposal = json.loads(x.path('corpus/proposta.json').read_text())
        choices = corpus.template(proposal)
        ids = [e['id_evidencia'] for e in proposal['documentos'][0]['evidencias']]
        assert len(ids) == 2
        choices['decisoes'][0].update(decisao='INCLUIR', justificativa='Conferido', evidencias=ids,
            metadados={'titulo': 'Título sintético', 'autores': ['Autor, A.'], 'ano': '2024', 'tipo': 'article', 'paginas_editoriais': '42-50'})
        choice = project / 'decisoes.json'; choice.write_text(json.dumps(choices))
        assert w.main(argv(project, 'plano.json', 'aprovar-corpus', '--decisoes', choice.name, '--executar', '--responsavel', 'Revisor', '--confirmar-sha256', w.sha(x.path('corpus/proposta.json')), '--decisoes-sha256', w.sha(choice))) == 0
        source = inputs(project)
        assert w.main(argv(project, 'plano.json', 'adquirir-normas', '--manifesto-normativo', source.name, '--executar', '--confirmar-sha256', w.sha(source), '--responsavel', 'Revisor')) == 0
        _, digest, _, norm_choices = decisions(x)
        norm_file = dump(project / 'decisoes_normas.json', norm_choices)
        assert w.main(argv(project, 'plano.json', 'aprovar-normas', '--decisoes', norm_file.name, '--executar', '--confirmar-sha256', digest, '--decisoes-sha256', w.sha(norm_file), '--responsavel', 'Revisor')) == 0
        approved = json.loads(x.path('corpus/corpus_aprovado.json').read_text())
        plan_data = {'versao': 1, 'corpus_digest': prov.digest(approved), 'metadata': DocumentMetadata(titulo='Estudo sintético').model_dump(), 'usar_normas': True,
                     'secoes': [{'id': 'analise', 'titulo': 'Análise', 'tipo': 'analise', 'meta_palavras': 100, 'contexto': 'Sintético', 'evidencias': ids + ['lei1:001']}]}
        (project / 'redacao.json').write_text(json.dumps(plan_data))
        draft_client = api(ids[0])
        draft_client.chat.completions.create.return_value.choices[0].message.content = json.dumps({'paragrafos': [
            {'texto': 'Observação empírica.', 'evidencias': [ids[0]], 'natureza_afirmacao': 'ACHADO_EMPIRICO'},
            {'texto': 'Argumento doutrinário.', 'evidencias': [ids[1]], 'natureza_afirmacao': 'INFERENCIA_AUTOR'},
            {'texto': 'Hipótese normativa.', 'evidencias': ['lei1:001'], 'natureza_afirmacao': 'HIPOTESE'}]})
        with patch('academic_pipeline.default_runtime.make_client', return_value=(draft_client, 'modelo-teste')):
            assert execute(x, plan_data, *authorized(x, plan_data)) == 0
        assert trace(x, '--executar') == 0
        first = x.path('redacao/rastreabilidade.json').read_bytes()
        assert trace(x, '--executar') == 0
        assert x.path('redacao/rastreabilidade.json').read_bytes() == first
    report = json.loads(first)
    paragraphs = report['paragrafos']
    assert [p['id'] for p in paragraphs] == ['analise:1', 'analise:2', 'analise:3']
    assert [p['evidencias'][0]['id'] for p in paragraphs] == ids + ['lei1:001']
    empirical, doctrinal, normative = [p['evidencias'][0] for p in paragraphs]
    assert (empirical['tipo'], empirical['classe']) == ('RESULTADO', 'EMPIRICA_ORIGINAL')
    assert (doctrinal['tipo'], doctrinal['classe']) == ('ARGUMENTO', 'DOUTRINARIA_NORMATIVA')
    assert normative['tipo'] == 'NORMATIVA' and normative['recorte']['dispositivo'] == 'art. 1º'
    for evidence in (empirical, doctrinal):
        assert evidence['pagina_fisica_pdf'] == 1 and evidence['pagina_editorial'] == 42
        assert evidence['paginas_editoriais_documento'] == '42-50'
        assert evidence['proveniencia_evidencia']['pagina_editorial'] == 42
        assert evidence['proveniencia_documento'] == approved['incluidos'][0]['documento']
        assert evidence['proveniencia_documento']['sha256']
    assert all(p['citacoes_resolvidas'] and p['interpretacao_semantica'] == 'PENDENTE_D5' for p in paragraphs)
    doc = AcademicDocument.model_validate_json(x.path('redacao/documento.json').read_text())
    citations = [block.content[1] for block in doc.sections[0].blocks]
    assert [(c.keys, c.suffix) for c in citations] == [(['fonte'], ' — p. 42'), (['fonte'], ' — p. 42'), (['lei1'], ' — art. 1º')]
    org = render_org_latex(doc, tmp_path / 'minuta.org', 'referencias_aprovadas.bib', cfg={})
    assert org.count('p. 42') == 2 and 'art. 1º' in org
    assert r'\parencite{fonte}' in org and r'\parencite{lei1}' in org
    from app_bundle.scripts.pipeline.render_docx_canonico import parse_bib_entries, cite_keys
    entries = parse_bib_entries(x.path('redacao/referencias_aprovadas.bib'))
    assert cite_keys('fonte', entries) == '(Autor, 2024)'
    assert cite_keys('lei1', entries) == '(Autoridade de exemplo, s.d.)'


def _checkpoint_d3(x, p, key, pending=False):
    from academic_pipeline import scientific_writing as writing
    from app_bundle.scripts.pipeline import scientific_provenance as prov
    from types import SimpleNamespace
    plan_data, _, evidence, cfg, plan_hash, norms = writing.prepare(x, 'redacao.json')
    spec = plan_data['secoes'][0]
    prompt, schema = writing.legacy_contract()
    inputs = {'plano': plan_hash, 'secao': spec, 'evidencias': [evidence[i] for i in spec['evidencias']],
              'corpus': prov.digest(json.loads(x.require('corpus/corpus_aprovado.json').read_text())),
              'normas': prov.digest(norms), 'prompt': prompt, 'modelo': x.budget.policy['modelo'],
              'config': cfg, 'schema': schema, 'politica': x.budget.sha, 'politica_prosa': writing.PROSE_POLICY}
    checkpoint_key = prov.unit_key('redacao', inputs)
    store = prov.CheckpointStore(x.checkpoint_for('redigir'))
    response = {'paragrafos': [{'texto': 'Resultado sintético.', 'evidencias': [key]}]}
    def compute():
        if pending:
            raise RuntimeError('Resposta externa indeterminada')
        return response
    if pending:
        import pytest
        with pytest.raises(RuntimeError):
            store.get_or_compute(checkpoint_key, lambda v: writing.validate_section(v, spec, evidence), compute)
    else:
        store.get_or_compute(checkpoint_key, lambda v: writing.validate_section(v, spec, evidence), compute)
    return checkpoint_key


def test_checkpoint_d3_reutilizado_e_rastreado(prepared):
    x = prepared
    p, key = plan(x)
    _checkpoint_d3(x, p, key)
    with patch('academic_pipeline.default_runtime.make_client', side_effect=AssertionError('Chamada indevida')):
        assert execute(x, p, *authorized(x, p)) == 0
        before = [x.path('redacao/' + n).read_bytes() for n in ('documento.json', 'manifesto_minuta.json', 'referencias_aprovadas.bib')]
        assert execute(x, p, *authorized(x, p)) == 0
        assert trace(x, '--executar') == 0
    assert before == [x.path('redacao/' + n).read_bytes() for n in ('documento.json', 'manifesto_minuta.json', 'referencias_aprovadas.bib')]
    report = json.loads(x.path('redacao/rastreabilidade.json').read_text())
    assert report['paragrafos'][0]['evidencias'][0]['id'] == key


def test_checkpoint_d3_pendente_bloqueia_repeticao(prepared):
    x = prepared
    p, key = plan(x)
    checkpoint_key = _checkpoint_d3(x, p, key, pending=True)
    checkpoint = x.checkpoint_for('redigir') / (checkpoint_key + '.json')
    before = checkpoint.read_bytes()
    with patch('academic_pipeline.default_runtime.make_client', side_effect=AssertionError('Chamada indevida')):
        assert execute(x, p, *authorized(x, p)) == 2
    assert checkpoint.read_bytes() == before
    assert not x.path('redacao/documento.json').exists()
