import pytest

from academic_pipeline import scientific_semantic_audit as audit
from app_bundle.scripts.pipeline import scientific_provenance as prov


def example():
    texts = ['A teoria de Silva explica o fenômeno.', 'Outro resultado observado.']
    document = {'sections': [{'id': 's', 'blocks': [
        {'content': [{'text': text}]} for text in texts]}]}
    trace = {'paragrafos': [
        {'id': f's:{i}', 'secao_id': 's', 'texto_sha256': prov.digest(text),
         'evidencias': [{'id': f'e{i}', 'fonte_id': f'f{i}', 'tipo': 'RESULTADO',
                         'proveniencia_evidencia': {'trecho': f'Excerto literal {i}'}}]}
        for i, text in enumerate(texts, 1)]}
    return audit.packet('s', document, trace)


def test_auditoria_schema_ids_por_paragrafo():
    packet = example()
    variants = audit.schema_for(packet)['properties']['paragrafos']['items']['anyOf']
    assert [v['properties']['achados']['items']['properties']['evidencias']['items']['enum']
            for v in variants] == [['e1'], ['e2']]
    result = {'paragrafos': [
        {'paragrafo_id': 's:1', 'classificacao': 'REVISAR', 'justificativa': 'Examinar atribuição',
         'achados': [{'tipo': 'ATRIBUICAO', 'trecho_paragrafo': 'teoria de Silva',
                      'justificativa': 'Autoria não está no excerto', 'evidencias': ['e2']}]},
        {'paragrafo_id': 's:2', 'classificacao': 'SUSTENTADO', 'justificativa': 'Condiz', 'achados': []}]}
    with pytest.raises(ValueError, match='não autorizada'):
        audit.validate_response(result, packet)
    result['paragrafos'][0]['achados'][0]['evidencias'] = ['e1']
    assert audit.validate_response(result, packet) == result
    result['paragrafos'][0]['achados'][0]['trecho_paragrafo'] = 'citação inventada'
    with pytest.raises(ValueError, match='trecho literal'):
        audit.validate_response(result, packet)


def test_auditoria_atribuicao_livre_nao_autorizada():
    packet = example()
    result = {'paragrafos': [
        {'paragrafo_id': 's:1', 'classificacao': 'REVISAR', 'justificativa': 'Autoria não demonstrada',
         'achados': [{'tipo': 'FONTE_NAO_AUTORIZADA', 'trecho_paragrafo': 'teoria de Silva',
                      'justificativa': 'O excerto não identifica Silva', 'evidencias': []}]},
        {'paragrafo_id': 's:2', 'classificacao': 'SUSTENTADO', 'justificativa': 'Condiz', 'achados': []}]}
    assert audit.validate_response(result, packet)['paragrafos'][0]['achados'][0]['tipo'] == 'FONTE_NAO_AUTORIZADA'
    result['paragrafos'][0]['classificacao'] = 'SUSTENTADO'
    with pytest.raises(ValueError, match='revisão humana'):
        audit.validate_response(result, packet)

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch
from test_m03d3_redacao_integrada import prepared
from test_m03c1_scientific_workflow import project
from test_m03d4_rastreabilidade_integrada import draft, trace
from test_m03c4_incremental_workflow import argv
from academic_pipeline import scientific_workflow as workflow


def audit_args(x, *extra):
    return argv(x.root, 'plano.json', 'auditar', '--plano-redacao', 'redacao.json', *extra)


def setup_audit(x):
    draft(x)
    assert trace(x, '--executar') == 0
    a = SimpleNamespace(plano_redacao='redacao.json', executar=False)
    digest = audit.run(x, a)['entrada_sha256']
    return ('--executar', '--confirmar-sha256', digest, '--responsavel', 'Pesquisador',
            '--autorizar-orcamento-sha256', x.budget.sha)


def audit_client(response):
    client = Mock(); client.base_url = 'https://api.openai.com/v1'; client.with_options.return_value = client
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(response)))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10, total_tokens=20), id='ficticio')
    return client


def test_auditoria_recuperacao_sem_nova_chamada(prepared):
    x = prepared; options = setup_audit(x)
    response = {'paragrafos': [{'paragrafo_id': 'analise:1', 'classificacao': 'SUSTENTADO',
                                'justificativa': 'O excerto descreve o resultado.', 'achados': []}]}
    client = audit_client(response)
    raw = '```json\n' + json.dumps(response) + '\n```'
    client.chat.completions.create.return_value.choices[0].message.content = raw
    with patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
        assert workflow.main(audit_args(x, *options)) == 2
        assert workflow.main(audit_args(x, *options)) == 0
    assert client.chat.completions.create.call_count == 1
    rejection = json.loads(next(x.path('auditoria/rejeicoes').glob('*.json')).read_text())
    recovery = json.loads(next(x.path('auditoria/recuperacoes').glob('*.json')).read_text())
    assert rejection['resposta_original'] == raw
    assert recovery['rejeicao_sha256'] == prov.digest(rejection)
    assert recovery['resposta_recuperada'] == response
    assert json.loads(x.path('auditoria/relatorio.json').read_text())['secoes'][0]['resposta'] == response


def test_auditoria_orcamento_checkpoint(prepared):
    x = prepared; options = setup_audit(x)
    response = {'paragrafos': [{'paragrafo_id': 'analise:1', 'classificacao': 'REVISAR',
                                'justificativa': 'Há dúvida.', 'achados': []}]}
    client = audit_client(response)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
        assert workflow.main(audit_args(x, *options)) == 2
        assert workflow.main(audit_args(x, *options)) == 2
    assert client.chat.completions.create.call_count == 1
    assert x.budget.status()['por_etapa']['auditar']['chamadas'] == 1
    rejection = list(x.path('auditoria/rejeicoes').glob('*.json'))
    assert len(rejection) == 1 and json.loads(rejection[0].read_text())['resposta_original'] == json.dumps(response)


def test_atribuicao_livre_fronteira_modelo(prepared):
    from test_m03d3_redacao_integrada import plan, api, execute, authorized
    x = prepared; p, key = plan(x)
    writer = api(key, 'A teoria de Silva explica o fenômeno.')
    with patch('academic_pipeline.default_runtime.make_client', return_value=(writer, 'modelo-teste')):
        assert execute(x, p, *authorized(x, p)) == 0
    assert trace(x, '--executar') == 0
    digest = audit.run(x, SimpleNamespace(plano_redacao='redacao.json', executar=False))['entrada_sha256']
    response = {'paragrafos': [{'paragrafo_id': 'analise:1', 'classificacao': 'REVISAR',
        'justificativa': 'A atribuição não está demonstrada.',
        'achados': [{'tipo': 'FONTE_NAO_AUTORIZADA', 'trecho_paragrafo': 'teoria de Silva',
                     'justificativa': 'O excerto não identifica Silva.', 'evidencias': []}]}]}
    client = audit_client(response)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
        assert workflow.main(audit_args(x, '--executar', '--confirmar-sha256', digest,
            '--responsavel', 'Pesquisador', '--autorizar-orcamento-sha256', x.budget.sha)) == 0
    sent = json.loads(client.chat.completions.create.call_args.kwargs['messages'][1]['content'])
    assert sent['paragrafos'][0]['texto'] == 'A teoria de Silva explica o fenômeno.'
    report = json.loads(x.path('auditoria/relatorio.json').read_text())
    assert report['estado'] == 'RESOLUCAO_HUMANA_PENDENTE'
    assert report['secoes'][0]['resposta'] == response


def revision_example():
    import copy
    from app_bundle.scripts.pipeline.document_model import AcademicDocument
    p = example()
    doc = AcademicDocument.model_validate({'metadata': {'titulo': 'Exemplo'}, 'sections': [
        {'id': 's', 'title': 'Seção', 'blocks': [
            {'type': 'paragraph', 'content': [{'type': 'text', 'text': row['texto']}]} for row in p['paragrafos']]}]}).model_dump(mode='json')
    trace = {'paragrafos': [
        {'id': row['id'], 'secao_id': 's', 'texto_sha256': prov.digest(row['texto']),
         'evidencias': [{'id': e['id'], 'fonte_id': e['fonte_id'], 'tipo': e['tipo'],
                         'proveniencia_evidencia': {'trecho': e['literal']}} for e in row['evidencias']]}
        for row in p['paragrafos']]}
    packets = [audit.packet('s', doc, trace)]
    result = {'paragrafos': [{'paragrafo_id': row['id'], 'classificacao': 'SUSTENTADO',
                              'justificativa': 'Verificar com pesquisador.', 'achados': []}
                             for row in packets[0]['paragrafos']]}
    report = {'entrada_sha256': prov.digest({'documento': doc, 'rastreabilidade': trace, 'pacotes': packets}),
              'estado': 'RESOLUCAO_HUMANA_PENDENTE', 'secoes': [{'secao_id': 's', 'resposta': result}]}
    changes = [{'paragrafo_id': 's:1', 'texto_anterior_sha256': prov.digest(p['paragrafos'][0]['texto']),
                'texto': 'O fenômeno requer investigação adicional.'}]
    return doc, trace, report, changes


def test_auditoria_revisao_exige_aprovacao():
    doc, trace, report, changes = revision_example()
    _, digest = audit.prepare_revision(doc, trace, report, changes)
    for approval, name in [(None, 'Pesquisador'), ('0' * 64, 'Pesquisador'), (digest, '')]:
        with pytest.raises(ValueError, match='aprovação explícita'):
            audit.apply_revision(doc, trace, report, changes, approval_sha256=approval, responsible=name)
    altered = [dict(changes[0], texto='Texto modificado após aprovação.')]
    with pytest.raises(ValueError, match='aprovação explícita'):
        audit.apply_revision(doc, trace, report, altered, approval_sha256=digest, responsible='Pesquisador')
    revised = audit.apply_revision(doc, trace, report, changes, approval_sha256=digest, responsible='Pesquisador')
    assert revised['aprovacao']['sha256'] == digest
    assert doc['sections'][0]['blocks'][0]['content'][0]['text'] == 'A teoria de Silva explica o fenômeno.'


def test_auditoria_revisao_seletiva_preserva_inalterados():
    doc, trace, report, changes = revision_example()
    _, digest = audit.prepare_revision(doc, trace, report, changes)
    revised = audit.apply_revision(doc, trace, report, changes, approval_sha256=digest, responsible='Pesquisador')
    assert revised['documento']['sections'][0]['blocks'][1] == doc['sections'][0]['blocks'][1]
    assert revised['rastreabilidade']['paragrafos'][1] == trace['paragrafos'][1]
    assert revised['rastreabilidade']['paragrafos'][0]['texto_sha256'] == prov.digest(changes[0]['texto'])
    assert revised['rastreabilidade']['paragrafos'][0]['interpretacao_semantica'] == 'PENDENTE_REAUDITORIA'


def test_revisao_operacional_persistencia_e_retomada(prepared, tmp_path, monkeypatch):
    monkeypatch.setenv("TEXMFVAR", str(tmp_path / "tex-cache"))
    x = prepared
    options = setup_audit(x)
    original_response = {'paragrafos': [{'paragrafo_id': 'analise:1', 'classificacao': 'SUSTENTADO',
        'justificativa': 'O excerto descreve o resultado.', 'achados': []}]}
    original_client = audit_client(original_response)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(original_client, 'modelo-teste')):
        assert workflow.main(audit_args(x, *options)) == 0
    paths = [x.path('redacao/documento.json'), x.path('redacao/rastreabilidade.json'), x.path('auditoria/relatorio.json')]
    originals = [p.read_bytes() for p in paths]
    doc, matrix, report = [json.loads(b) for b in originals]
    old = doc['sections'][0]['blocks'][0]['content'][0]['text']
    changes = [{'paragrafo_id': 'analise:1', 'texto_anterior_sha256': prov.digest(old),
                'texto': 'O resultado requer avaliação adicional.'}]
    _, digest = audit.prepare_revision(doc, matrix, report, changes)
    response = {'paragrafos': [{'paragrafo_id': 'analise:1', 'classificacao': 'REVISAR',
        'justificativa': 'A afirmação requer avaliação.', 'achados': [{'tipo': 'INCERTEZA',
        'trecho_paragrafo': 'avaliação adicional', 'justificativa': 'Examinar alcance.', 'evidencias': []}]}]}
    client = audit_client(response)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
        result = audit.revise(x, changes, approval_sha256=digest, responsible='Pesquisador', budget_sha256=x.budget.sha)
        again = audit.revise(x, changes, approval_sha256=digest, responsible='Pesquisador', budget_sha256=x.budget.sha)
    from pathlib import Path
    folder = Path(result['diretorio'])
    revised = json.loads((folder / 'documento.json').read_text())
    revised_trace = json.loads((folder / 'rastreabilidade.json').read_text())
    assert revised['sections'][0]['blocks'][0]['content'][0]['text'] == changes[0]['texto']
    assert revised_trace['paragrafos'][0]['texto_sha256'] == prov.digest(changes[0]['texto'])
    assert json.loads((folder / 'relatorio.json').read_text())['secoes'][0]['resposta'] == response
    assert changes[0]['texto'] in Path(result['org']).read_text()
    assert Path(result['pdf']).read_bytes().startswith(b'%PDF-')
    assert again['diretorio'] == result['diretorio'] and client.chat.completions.create.call_count == 1
    assert [p.read_bytes() for p in paths] == originals
    assert x.budget.status()['por_etapa']['auditar']['chamadas'] == 2


def test_revisoes_encadeadas_multiplos_paragrafos_e_interrupcao(prepared, tmp_path, monkeypatch):
    from test_m03d3_redacao_integrada import plan, api, execute, authorized
    from pathlib import Path
    monkeypatch.setenv('TEXMFVAR', str(tmp_path / 'tex-cache'))
    x = prepared
    p, key = plan(x)
    writer = api(key)
    writer.chat.completions.create.return_value.choices[0].message.content = json.dumps({'paragrafos': [
        {'texto': 'A teoria de Autor explica o fenômeno.', 'evidencias': [key]},
        {'texto': 'A teoria de Silva explica o fenômeno.', 'evidencias': [key]}]})
    with patch('academic_pipeline.default_runtime.make_client', return_value=(writer, 'modelo-teste')):
        assert execute(x, p, *authorized(x, p)) == 0
    assert trace(x, '--executar') == 0
    digest = audit.run(x, SimpleNamespace(plano_redacao='redacao.json', executar=False))['entrada_sha256']
    original = {'paragrafos': [
        {'paragrafo_id': 'analise:1', 'classificacao': 'SUSTENTADO', 'justificativa': 'Autoria e conteúdo examinados.', 'achados': []},
        {'paragrafo_id': 'analise:2', 'classificacao': 'REVISAR', 'justificativa': 'Fonte não autorizada.', 'achados': [
            {'tipo': 'FONTE_NAO_AUTORIZADA', 'trecho_paragrafo': 'teoria de Silva', 'justificativa': 'Silva não consta da identidade aprovada.', 'evidencias': []}]}]}
    client = audit_client(original)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
        assert workflow.main(audit_args(x, '--executar', '--confirmar-sha256', digest, '--responsavel', 'Pesquisador', '--autorizar-orcamento-sha256', x.budget.sha)) == 0
    sent = json.loads(client.chat.completions.create.call_args.kwargs['messages'][1]['content'])
    assert sent['paragrafos'][0]['evidencias'][0]['identidade_aprovada']['autores'] == ['Autor, A.']
    assert sent['paragrafos'][1]['evidencias'][0]['identidade_aprovada']['autores'] == ['Autor, A.']
    paths = [x.path('redacao/documento.json'), x.path('redacao/rastreabilidade.json'), x.path('auditoria/relatorio.json')]
    before = [path.read_bytes() for path in paths]
    doc, matrix, report = map(json.loads, before)
    changes = [{'paragrafo_id': 'analise:2', 'texto_anterior_sha256': prov.digest('A teoria de Silva explica o fenômeno.'), 'texto': 'O fenômeno requer avaliação adicional.'}]
    _, approval = audit.prepare_revision(doc, matrix, report, changes)
    answer = {'paragrafos': [{'paragrafo_id': 'analise:2', 'classificacao': 'PARCIAL', 'justificativa': 'Exige avaliação.', 'achados': [{'tipo': 'INCERTEZA', 'trecho_paragrafo': 'avaliação adicional', 'justificativa': 'Examinar alcance.', 'evidencias': []}]}]}
    revised_client = audit_client(answer)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(revised_client, 'modelo-teste')):
        with patch('app_bundle.scripts.pipeline.latex_compile.run_compile_sequence', side_effect=RuntimeError('interrupção')):
            with pytest.raises(RuntimeError, match='interrupção'):
                audit.revise(x, changes, approval_sha256=approval, responsible='Pesquisador', budget_sha256=x.budget.sha)
        result = audit.revise(x, changes, approval_sha256=approval, responsible='Pesquisador', budget_sha256=x.budget.sha)
    assert revised_client.chat.completions.create.call_count == 1
    sent = json.loads(revised_client.chat.completions.create.call_args.kwargs['messages'][1]['content'])
    assert [row['id'] for row in sent['paragrafos']] == ['analise:2']
    folder = Path(result['diretorio'])
    doc2, matrix2, report2 = [json.loads((folder / name).read_text()) for name in ('documento.json', 'rastreabilidade.json', 'relatorio.json')]
    assert matrix2['dependencias']['documento_sha256'] == prov.digest(doc2)
    assert report2['secoes'][0]['resposta']['paragrafos'] == [original['paragrafos'][0], answer['paragrafos'][0]]
    assert x.budget.status()['por_etapa']['auditar']['chamadas'] == 2
    second = [{'paragrafo_id': 'analise:1', 'texto_anterior_sha256': prov.digest('A teoria de Autor explica o fenômeno.'), 'texto': 'A teoria requer exame adicional.'}]
    _, approval2 = audit.prepare_revision(doc2, matrix2, report2, second)
    parent_bib = folder / 'referencias_aprovadas.bib'
    parent_original = parent_bib.read_bytes()
    parent_bib.write_bytes(parent_original + b'\n% adulterado\n')
    with patch('academic_pipeline.default_runtime.make_client') as blocked_client:
        with pytest.raises(ValueError, match='[Bb]ibliografia'):
            audit.revise(x, second, approval_sha256=approval2, responsible='Pesquisador', budget_sha256=x.budget.sha, revision_parent=approval)
    blocked_client.assert_not_called()
    assert not x.path('auditoria/revisoes/' + approval2).exists()
    parent_bib.write_bytes(parent_original)
    answer2 = {'paragrafos': [{'paragrafo_id': 'analise:1', 'classificacao': 'SUSTENTADO', 'justificativa': 'Examinado.', 'achados': []}]}
    client2 = audit_client(answer2)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(client2, 'modelo-teste')):
        result2 = audit.revise(x, second, approval_sha256=approval2, responsible='Pesquisador', budget_sha256=x.budget.sha, revision_parent=approval)
    folder2 = Path(result2['diretorio'])
    report3 = json.loads((folder2 / 'relatorio.json').read_text())
    assert report3['revisao_anterior_sha256'] == approval
    assert report3['relatorio_anterior_sha256'] == prov.digest(report2)
    assert report3['secoes'][0]['resposta']['paragrafos'][1] == answer['paragrafos'][0]
    assert [path.read_bytes() for path in paths] == before
    assert x.budget.status()['por_etapa']['auditar']['chamadas'] == 3


def test_contexto_canonico_e_natureza_na_fronteira(prepared):
    x = prepared
    options = setup_audit(x)
    doc = json.loads(x.path('redacao/documento.json').read_text())
    matrix = json.loads(x.path('redacao/rastreabilidade.json').read_text())
    response = {'paragrafos': [{'paragrafo_id': 'analise:1', 'classificacao': 'SUSTENTADO',
                                'justificativa': 'Examinado.', 'achados': []}]}
    client = audit_client(response)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
        assert workflow.main(audit_args(x, *options)) == 0
    sent = json.loads(client.chat.completions.create.call_args.kwargs['messages'][1]['content'])['paragrafos'][0]
    assert sent['conteudo_canonico'] == doc['sections'][0]['blocks'][0]['content']
    assert any(c['type'] == 'citation' for c in sent['conteudo_canonico'])
    assert sent['natureza_afirmacao_declarada'] == matrix['paragrafos'][0]['natureza_afirmacao_declarada']
    assert {e['id'] for e in sent['evidencias']} == {e['id'] for e in matrix['paragrafos'][0]['evidencias']}
    invalid = json.loads(json.dumps(response))
    invalid['paragrafos'][0].update(classificacao='REVISAR', achados=[{'tipo': 'INCERTEZA',
        'trecho_paragrafo': 'trecho inexistente', 'justificativa': 'Examinar', 'evidencias': []}])
    with pytest.raises(ValueError):
        audit.validate_response(invalid, {'paragrafos': [sent]})


def test_recuperacao_recusa_ambiguidade_e_alteracao(prepared):
    x = prepared
    item = example()
    valid = {'paragrafos': [{'paragrafo_id': p['id'], 'classificacao': 'SUSTENTADO',
        'justificativa': 'Examinado', 'achados': []} for p in item['paragrafos']]}
    encoded = json.dumps(valid)
    for n, raw in enumerate(['texto\n```json\n' + encoded + '\n```',
                             '```json\n' + encoded + '\n```\n```json\n' + encoded + '\n```',
                             '```json\n' + encoded.replace('SUSTENTADO', 'INVALIDO', 1) + '\n```',
                             '```json\n{"paragrafos": [], "paragrafos": []}\n```']):
        key = str(n) * 64
        with pytest.raises(ValueError):
            audit._validated_checkpoint(x, key, raw, False, item)
        with pytest.raises(ValueError):
            audit._validated_checkpoint(x, key, raw, True, item)
        assert json.loads(x.path('auditoria/rejeicoes/' + key + '.json').read_text())['resposta_original'] == raw
        assert not x.path('auditoria/recuperacoes/' + key + '.json').exists()


def test_contexto_misto_normativo_na_fronteira(prepared):
    from test_m03d2_normative import inputs, decisions, dump
    from test_m03d3_redacao_integrada import plan, api, execute, authorized
    x = prepared
    manifest = inputs(x.root)
    assert workflow.main(argv(x.root, 'plano.json', 'adquirir-normas', '--manifesto-normativo', manifest.name, '--executar', '--confirmar-sha256', workflow.sha(manifest), '--responsavel', 'Revisor')) == 0
    _, digest, _, choices = decisions(x)
    decision_file = dump(x.root / 'decisoes_normas.json', choices)
    assert workflow.main(argv(x.root, 'plano.json', 'aprovar-normas', '--decisoes', decision_file.name, '--executar', '--confirmar-sha256', digest, '--decisoes-sha256', workflow.sha(decision_file), '--responsavel', 'Revisor')) == 0
    p, key = plan(x)
    p['usar_normas'] = True
    p['secoes'][0]['evidencias'].append('lei1:001')
    (x.root / 'redacao.json').write_text(json.dumps(p))
    writer = api(key)
    body = json.loads(writer.chat.completions.create.return_value.choices[0].message.content)
    body['paragrafos'][0]['evidencias'].append('lei1:001')
    writer.chat.completions.create.return_value.choices[0].message.content = json.dumps(body)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(writer, 'modelo-teste')):
        assert execute(x, p, *authorized(x, p)) == 0
    assert trace(x, '--executar') == 0
    matrix = json.loads(x.path('redacao/rastreabilidade.json').read_text())
    digest = audit.run(x, SimpleNamespace(plano_redacao='redacao.json', executar=False))['entrada_sha256']
    response = {'paragrafos': [{'paragrafo_id': 'analise:1', 'classificacao': 'REVISAR', 'justificativa': 'Examinar alcance.', 'achados': [{'tipo': 'INCERTEZA', 'trecho_paragrafo': body['paragrafos'][0]['texto'], 'justificativa': 'Conferir o contexto.', 'evidencias': ['lei1:001']}]}]}
    client = audit_client(response)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
        assert workflow.main(audit_args(x, '--executar', '--confirmar-sha256', digest, '--responsavel', 'Revisor', '--autorizar-orcamento-sha256', x.budget.sha)) == 0
    sent = json.loads(client.chat.completions.create.call_args.kwargs['messages'][1]['content'])['paragrafos'][0]
    sources = {e['id']: e for e in sent['evidencias']}
    original = {e['id']: e for e in matrix['paragrafos'][0]['evidencias']}
    assert sources['lei1:001']['recorte_aprovado'] == original['lei1:001']['recorte']
    assert sources['lei1:001']['proveniencia'] == original['lei1:001']['proveniencia']
    assert sources[key]['classe'] == original[key]['classe']
    assert sources[key]['proveniencia_documento'] == original[key]['proveniencia_documento']
    assert audit.validate_response(response, {'paragrafos': [sent]}) == response
    response['paragrafos'][0]['achados'][0]['evidencias'] = ['nao-autorizada']
    with pytest.raises(ValueError):
        audit.validate_response(response, {'paragrafos': [sent]})


def test_revisao_bibliografia_adulterada_bloqueia_antes_de_publicar(prepared):
    x = prepared
    options = setup_audit(x)
    response = {'paragrafos': [{'paragrafo_id': 'analise:1', 'classificacao': 'SUSTENTADO', 'justificativa': 'Examinado.', 'achados': []}]}
    client = audit_client(response)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
        assert workflow.main(audit_args(x, *options)) == 0
    doc, matrix, report = [json.loads(x.path(p).read_text()) for p in ('redacao/documento.json', 'redacao/rastreabilidade.json', 'auditoria/relatorio.json')]
    old = doc['sections'][0]['blocks'][0]['content'][0]['text']
    changes = [{'paragrafo_id': 'analise:1', 'texto_anterior_sha256': prov.digest(old), 'texto': 'O resultado requer exame adicional.'}]
    _, approval = audit.prepare_revision(doc, matrix, report, changes)
    bib = x.path('redacao/referencias_aprovadas.bib')
    bib.write_bytes(bib.read_bytes() + b'\n% adulterado\n')
    with patch('academic_pipeline.default_runtime.make_client') as call:
        with pytest.raises(ValueError, match='[Bb]ibliografia'):
            audit.revise(x, changes, approval_sha256=approval, responsible='Revisor', budget_sha256=x.budget.sha)
    call.assert_not_called()
    assert not x.path('auditoria/revisoes/' + approval).exists()
