import json
from unittest.mock import patch

import pytest

from academic_pipeline import scientific_closure as closure, scientific_workflow as workflow
from app_bundle.scripts.pipeline import scientific_provenance as prov
from test_m03d3_redacao_integrada import prepared
from test_m03c1_scientific_workflow import project
from test_m03d5_auditoria_integrada import setup_audit, audit_client, audit_args


def audited(x, response):
    options = setup_audit(x)
    client = audit_client(response)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
        assert workflow.main(audit_args(x, *options)) == 0


def supported():
    return {'paragrafos': [{'paragrafo_id': 'analise:1', 'classificacao': 'SUSTENTADO',
                           'justificativa': 'Examinado.', 'achados': []}]}


def test_fechamento_paginacao_pdf_invalido(tmp_path):
    from pypdf import PdfWriter

    pdf = tmp_path / 'artigo.pdf'
    writer = PdfWriter()
    for _ in range(3):
        writer.add_blank_page(width=595, height=842)
    with pdf.open('wb') as stream:
        writer.write(stream)
    original = pdf.read_bytes()
    result = closure.verificar_paginacao(pdf, limite_paginas=2)
    assert result['paginas'] == 3
    assert result['entrega_permitida'] is False
    assert result['docx_complementar_necessario'] is True
    assert pdf.read_bytes() == original
    assert closure.verificar_paginacao(pdf, limite_paginas=3)['entrega_permitida'] is True
    with pytest.raises(ValueError):
        closure.verificar_paginacao(pdf, limite_paginas=0)
    pdf.write_bytes(b'PDF invalido')
    with pytest.raises(ValueError, match='paginação'):
        closure.verificar_paginacao(pdf, limite_paginas=3)


def test_fechamento_preserva_limitacoes_e_fontes(prepared):
    from test_m03d3_redacao_integrada import plan, api, execute, authorized
    from test_m03d4_rastreabilidade_integrada import trace
    from academic_pipeline import scientific_semantic_audit as audit
    from types import SimpleNamespace

    x = prepared
    p, key = plan(x)
    limitation = 'O resultado é limitado ao contexto observado.'
    writer = api(key, limitation)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(writer, 'modelo-teste')):
        assert execute(x, p, *authorized(x, p)) == 0
    assert trace(x, '--executar') == 0
    digest = audit.run(x, SimpleNamespace(plano_redacao='redacao.json', executar=False))['entrada_sha256']
    client = audit_client(supported())
    with patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
        assert workflow.main(audit_args(x, '--executar', '--confirmar-sha256', digest,
            '--responsavel', 'Pesquisador', '--autorizar-orcamento-sha256', x.budget.sha)) == 0
    document = json.loads(x.path('redacao/documento.json').read_text())
    matrix = json.loads(x.path('redacao/rastreabilidade.json').read_text())
    report = json.loads(x.path('auditoria/relatorio.json').read_text())
    proposal = closure.prepare(x, 'redacao.json')
    assert proposal['documento'] == document
    assert proposal['rastreabilidade'] == matrix
    assert proposal['limitacao_auditoria'] == report['limitacao']
    content = proposal['documento']['sections'][0]['blocks'][0]['content']
    assert content[0]['text'] == limitation
    assert content[1]['keys'] == document['bibliography']['entries_used'] == ['mar']
    assert proposal['rastreabilidade']['paragrafos'][0]['evidencias'][0]['id'] == key
    decision = {'proposta_sha256': prov.digest(proposal), 'aprovado': True, 'pendencias': []}
    changed = json.loads(json.dumps(proposal))
    changed['documento']['sections'][0]['blocks'][0]['content'][0]['text'] = 'Resultado.'
    with pytest.raises(ValueError, match='vinculada'):
        closure.validate_decision(changed, decision, approval_sha256=prov.digest(decision), responsible='Pesquisador')


def test_fechamento_exige_aprovacao_e_hash(prepared):
    x = prepared
    audited(x, supported())
    proposal = closure.prepare(x, 'redacao.json')
    decision = {'proposta_sha256': prov.digest(proposal), 'aprovado': True, 'pendencias': ['Inspeção visual pendente']}
    with pytest.raises(ValueError):
        closure.validate_decision(proposal, decision, approval_sha256='0' * 64, responsible='Pesquisador')
    with pytest.raises(ValueError):
        closure.validate_decision(proposal, decision, approval_sha256=prov.digest(decision), responsible='')
    result = closure.validate_decision(proposal, decision, approval_sha256=prov.digest(decision), responsible='Pesquisador')
    assert result['estado'] == 'VALIDACAO_PARCIAL_SEM_PROMOCAO'
    decision['pendencias'].append('Outra pendência')
    with pytest.raises(ValueError):
        closure.validate_decision(proposal, decision, approval_sha256=result['decisao_sha256'], responsible='Pesquisador')


def test_fechamento_bloqueia_minuta_sem_auditoria(prepared):
    from test_m03d4_rastreabilidade_integrada import draft, trace
    x = prepared
    draft(x)
    assert trace(x, '--executar') == 0
    with pytest.raises((ValueError, FileNotFoundError)):
        closure.prepare(x, 'redacao.json')


def test_fechamento_bloqueia_atribuicao_e_dependencia_alterada(prepared):
    x = prepared
    response = {'paragrafos': [{'paragrafo_id': 'analise:1', 'classificacao': 'REVISAR',
        'justificativa': 'Fonte não autorizada.', 'achados': [{'tipo': 'FONTE_NAO_AUTORIZADA',
        'trecho_paragrafo': 'Resultado', 'justificativa': 'Não demonstrado.', 'evidencias': []}]}]}
    audited(x, response)
    proposal = closure.prepare(x, 'redacao.json')
    decision = {'proposta_sha256': prov.digest(proposal), 'aprovado': True, 'pendencias': []}
    with pytest.raises(ValueError, match='Achados bloqueantes'):
        closure.validate_decision(proposal, decision, approval_sha256=prov.digest(decision), responsible='Pesquisador')
    bib = x.path('redacao/referencias_aprovadas.bib')
    bib.write_bytes(bib.read_bytes() + b'\n% divergente\n')
    with pytest.raises(ValueError):
        closure.prepare(x, 'redacao.json')


def test_fechamento_rejeita_relatorio_sem_checkpoint_correspondente(prepared):
    x = prepared
    audited(x, supported())
    report_path = x.path('auditoria/relatorio.json')
    report = json.loads(report_path.read_text())
    report['secoes'][0]['resposta']['paragrafos'][0]['justificativa'] = 'Resposta adulterada.'
    report_path.write_text(json.dumps(report), encoding='utf-8')
    with pytest.raises(ValueError):
        closure.prepare(x, 'redacao.json')


def test_fechamento_renderizacao_sem_api(prepared, tmp_path):
    x = prepared
    audited(x, supported())
    proposal = closure.prepare(x, 'redacao.json')
    decision = {'proposta_sha256': prov.digest(proposal), 'aprovado': True, 'pendencias': []}
    with patch('academic_pipeline.default_runtime.make_client', side_effect=AssertionError('API chamada')):
        result = closure.renderizar_previa(x, 'redacao.json', decision,
            approval_sha256=prov.digest(decision), responsible='Pesquisador',
            output_dir=tmp_path / 'previa', limite_paginas=100, pdf_engine='xelatex')
    assert result['paginacao']['paginas'] > 0
    assert (tmp_path / 'previa' / 'documento.org').exists()
    assert (tmp_path / 'previa' / 'documento.pdf').exists()
    assert 'Resultado' in (tmp_path / 'previa' / 'documento.org').read_text()
    assert result['integridade']['integro'] is True
    assert closure.verificar_integridade(tmp_path / 'previa', result['manifesto'])['integro']


def test_fechamento_manifesto_reproduzivel(prepared, tmp_path):
    x = prepared
    audited(x, supported())
    proposal = closure.prepare(x, 'redacao.json')
    decision = {'proposta_sha256': prov.digest(proposal), 'aprovado': True, 'pendencias': []}
    directory = tmp_path / 'previa'
    result = closure.renderizar_previa(x, 'redacao.json', decision,
        approval_sha256=prov.digest(decision), responsible='Pesquisador',
        output_dir=directory, limite_paginas=100, pdf_engine='xelatex')
    manifest = result['manifesto']
    assert json.loads((directory / 'manifesto.json').read_text()) == manifest
    rebuilt = closure.manifesto_artefatos(directory,
        [item['arquivo'] for item in reversed(manifest['artefatos'])],
        proposal_sha256=prov.digest(proposal), decision_sha256=prov.digest(decision),
        pagination=result['paginacao'])
    assert rebuilt == manifest
    assert closure.verificar_integridade(directory, rebuilt)['integro']
    (directory / 'documento.org').write_text('alterado', encoding='utf-8')
    assert not closure.verificar_integridade(directory, manifest)['integro']
    with pytest.raises(FileExistsError):
        closure.renderizar_previa(x, 'redacao.json', decision,
            approval_sha256=prov.digest(decision), responsible='Pesquisador',
            output_dir=directory, limite_paginas=100, pdf_engine='xelatex')


def decisao_final(x, proposal):
    import hashlib
    accesses = []
    sources = {}
    for row in proposal['rastreabilidade']['paragrafos']:
        for source in row['evidencias']:
            meta = source.get('metadados_aprovados', source.get('proveniencia', {}).get('fonte', {}))
            if meta.get('url'):
                sources[source['fonte_id']] = (meta, source.get('proveniencia', {}).get('data_acesso'))
    for index, (ident, (meta, normative_date)) in enumerate(sources.items()):
        day = normative_date or meta.get('urldate') or '2024-01-01'
        data = (meta['url'] + ' ' + day).encode()
        path = 'comprovante-' + str(index) + '.txt'
        x.path(path).write_bytes(data)
        accesses.append({'fonte_id': ident, 'data': day, 'comprovante': path, 'sha256': hashlib.sha256(data).hexdigest()})
    return {'proposta_sha256': prov.digest(proposal), 'aprovado': True,
            'pendencias': ['Conferência visual pendente'], 'resolucoes': [],
            'declaracao_ia': {'etapas': proposal['etapas_ia'], 'supervisao_humana': True},
            'acessos': accesses, 'prisma': {'aplicavel': False, 'justificativa': 'Pesquisa sem seleção PRISMA.'},
            'revisao': {'documento_sha256': proposal['documento_sha256'],
                        'auditoria_sha256': proposal['auditoria_sha256'], 'aprovada': True}}


def test_fechamento_paginacao_bloqueia_entrega(prepared, tmp_path):
    x = prepared
    from test_m03d3_redacao_integrada import plan, api, execute, authorized
    from test_m03d4_rastreabilidade_integrada import trace
    from academic_pipeline import scientific_semantic_audit as audit
    from types import SimpleNamespace
    p, key = plan(x)
    writer = api(key, 'Resultado exige avaliação adicional. ' * 1000)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(writer, 'modelo-teste')):
        assert execute(x, p, *authorized(x, p)) == 0
    assert trace(x, '--executar') == 0
    digest = audit.run(x, SimpleNamespace(plano_redacao='redacao.json', executar=False))['entrada_sha256']
    with patch('academic_pipeline.default_runtime.make_client', return_value=(audit_client(supported()), 'modelo-teste')):
        assert workflow.main(audit_args(x, '--executar', '--confirmar-sha256', digest, '--responsavel', 'Pesquisador', '--autorizar-orcamento-sha256', x.budget.sha)) == 0
    proposal = closure.prepare(x, 'redacao.json')
    decision = decisao_final(x, proposal)
    with patch('academic_pipeline.default_runtime.make_client', side_effect=AssertionError('API chamada')):
        result = closure.fechar(x, 'redacao.json', decision, approval_sha256=prov.digest(decision),
                                responsible='Pesquisador', output_dir=tmp_path / 'final',
                                limite_paginas=100, pdf_engine='xelatex')
    assert result['estado'] == 'ENTREGA_PERMITIDA'
    final = json.loads((tmp_path / 'final' / 'documento.json').read_text())
    assert final['sections'][0] == proposal['documento']['sections'][0]
    assert final['bibliography'] == proposal['documento']['bibliography']
    assert 'inteligência artificial' in final['sections'][-1]['blocks'][0]['content'][0]['text']
    assert closure.verificar_integridade(tmp_path / 'final', result['manifesto'])['integro']
    # O mesmo documento realmente renderizado ultrapassa limite institucional menor.
    # Um limite de uma página é efetivo quando o PDF renderizado contém mais de uma página.
    pages = result['paginacao']['paginas']
    assert pages > 1
    if pages > 1:
        exceeded = closure.fechar(x, 'redacao.json', decision, approval_sha256=prov.digest(decision),
                                  responsible='Pesquisador', output_dir=tmp_path / 'excesso',
                                  limite_paginas=pages - 1, pdf_engine='xelatex')
        assert exceeded['estado'] == 'ENTREGA_BLOQUEADA'
        assert (tmp_path / 'excesso' / 'documento.docx').is_file()
    with pytest.raises(FileExistsError):
        closure.fechar(x, 'redacao.json', decision, approval_sha256=prov.digest(decision),
                       responsible='Pesquisador', output_dir=tmp_path / 'final', limite_paginas=100)


def test_fechamento_decisoes_editoriais_ausentes(prepared, tmp_path):
    x = prepared
    audited(x, supported())
    proposal = closure.prepare(x, 'redacao.json')
    decision = decisao_final(x, proposal)
    for field, invalid in [('declaracao_ia', ''), ('revisao', {}), ('prisma', {'aplicavel': False})]:
        bad = dict(decision, **{field: invalid})
        with pytest.raises(ValueError):
            closure.fechar(x, 'redacao.json', bad, approval_sha256=prov.digest(bad),
                           responsible='Pesquisador', output_dir=tmp_path / field, limite_paginas=100)


def test_fechamento_recusa_prisma_sem_relatorio_e_revisao_divergente(prepared, tmp_path):
    x = prepared
    audited(x, supported())
    proposal = closure.prepare(x, 'redacao.json')
    decision = decisao_final(x, proposal)
    bad_prisma = dict(decision, prisma={'aplicavel': True, 'relatorio': 'ausente.json', 'sha256': '0' * 64, 'estudos_citados': ['mar']})
    with pytest.raises(ValueError, match='ausente'):
        closure.fechar(x, 'redacao.json', bad_prisma, approval_sha256=prov.digest(bad_prisma),
                       responsible='Pesquisador', output_dir=tmp_path / 'prisma', limite_paginas=100)
    bad_revision = dict(decision, revisao={'documento_sha256': '0' * 64,
                                           'auditoria_sha256': proposal['auditoria_sha256'], 'aprovada': True})
    with pytest.raises(ValueError, match='Revisão'):
        closure.fechar(x, 'redacao.json', bad_revision, approval_sha256=prov.digest(bad_revision),
                       responsible='Pesquisador', output_dir=tmp_path / 'revisao', limite_paginas=100)


def test_fechamento_revisao_reauditada_cadeia(prepared, tmp_path, monkeypatch):
    from academic_pipeline import scientific_semantic_audit as audit
    monkeypatch.setenv('TEXMFVAR', str(tmp_path / 'tex-cache'))
    x = prepared
    finding = {'paragrafos': [{'paragrafo_id': 'analise:1', 'classificacao': 'REVISAR',
        'justificativa': 'Fonte não autorizada.', 'achados': [{'tipo': 'FONTE_NAO_AUTORIZADA',
        'trecho_paragrafo': 'Resultado', 'justificativa': 'Conferir.', 'evidencias': []}]}]}
    audited(x, finding)
    original_proposal = closure.prepare(x, 'redacao.json')
    original_decision = decisao_final(x, original_proposal)
    row = original_proposal['achados'][0]
    original_decision['resolucoes'] = [{'paragrafo_id': row['paragrafo_id'], 'achado_sha256': row['achado_sha256'], 'justificativa': 'Tentativa de aceitação.'}]
    with pytest.raises(ValueError, match='reatuditoria|reauditoria'):
        closure.fechar(x, 'redacao.json', original_decision, approval_sha256=prov.digest(original_decision), responsible='Pesquisador', output_dir=tmp_path / 'nao-autorizada', limite_paginas=100)
    paths = ('redacao/documento.json', 'redacao/rastreabilidade.json', 'auditoria/relatorio.json')
    originals = [x.path(p).read_bytes() for p in paths]
    doc, trace, report = [json.loads(data) for data in originals]
    changes = [{'paragrafo_id': 'analise:1', 'texto_anterior_sha256': prov.digest(doc['sections'][0]['blocks'][0]['content'][0]['text']), 'texto': 'O resultado exige avaliação adicional.'}]
    _, revision = audit.prepare_revision(doc, trace, report, changes)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(audit_client(supported()), 'modelo-teste')):
        audit.revise(x, changes, approval_sha256=revision, responsible='Pesquisador', budget_sha256=x.budget.sha)
    proposal = closure.prepare(x, 'redacao.json', revisao_sha256=revision)
    decision = decisao_final(x, proposal)
    with patch('academic_pipeline.default_runtime.make_client', side_effect=AssertionError('API chamada')):
        result = closure.fechar(x, 'redacao.json', decision, approval_sha256=prov.digest(decision), responsible='Pesquisador', output_dir=tmp_path / 'final-revisado', limite_paginas=100, pdf_engine='xelatex', revisao_sha256=revision)
    assert result['estado'] == 'ENTREGA_PERMITIDA'
    final = json.loads((tmp_path / 'final-revisado' / 'documento.json').read_text())
    assert final['sections'][0]['blocks'][0]['content'][0]['text'] == changes[0]['texto']
    assert final['bibliography'] == doc['bibliography']
    assert [x.path(p).read_bytes() for p in paths] == originals
    path = x.path('auditoria/revisoes/' + revision + '/aprovacao.json')
    approval = json.loads(path.read_text())
    approval['responsavel'] = ''
    path.write_text(json.dumps(approval))
    with pytest.raises(ValueError):
        closure.prepare(x, 'redacao.json', revisao_sha256=revision)
    approval['responsavel'] = 'Pesquisador'
    path.write_text(json.dumps(approval))
    revised_report_path = x.path('auditoria/revisoes/' + revision + '/relatorio.json')
    revised_report = json.loads(revised_report_path.read_text())
    revised_report['secoes'][0]['resposta']['paragrafos'][0]['justificativa'] = 'Resposta adulterada.'
    revised_report_path.write_text(json.dumps(revised_report))
    with pytest.raises(ValueError):
        closure.prepare(x, 'redacao.json', revisao_sha256=revision)


def test_fechamento_decisoes_resolucoes_e_acessos(prepared, tmp_path):
    x = prepared
    response = {'paragrafos': [{'paragrafo_id': 'analise:1', 'classificacao': 'PARCIAL',
        'justificativa': 'Limitação a examinar.', 'achados': [{'tipo': 'INCERTEZA',
        'trecho_paragrafo': 'Resultado', 'justificativa': 'Alcance limitado.', 'evidencias': []}]}]}
    from academic_pipeline import scientific_corpus as corpus, scientific_semantic_audit as audit
    from app_bundle.scripts.pipeline import prisma_avaliacao_reuso as av
    from app_bundle.scripts.pipeline.document_model import DocumentMetadata
    from test_m03c4_incremental_workflow import argv
    from test_m03d3_redacao_integrada import api, execute, authorized
    from test_m03d4_rastreabilidade_integrada import trace
    from types import SimpleNamespace
    assert workflow.main(argv(x.root, 'plano.json', 'revisar-corpus', '--executar')) == 0
    corpus_proposal = av.read(x.path('corpus/proposta.json'))
    choices = corpus.template(corpus_proposal)
    choices['decisoes'][0].update(decisao='INCLUIR', justificativa='Conferido', metadados={
        'titulo': 'Título sintético', 'autores': ['Autor, A.'], 'ano': '2024', 'tipo': 'article',
        'paginas_editoriais': 'SEM_FOLIO', 'url': 'https://example.org/fonte', 'urldate': '2024-01-01'},
        evidencias=[corpus_proposal['documentos'][0]['evidencias'][0]['id_evidencia']])
    choice_file = x.root / 'decisoes.json'
    choice_file.write_text(json.dumps(choices))
    assert workflow.main(argv(x.root, 'plano.json', 'aprovar-corpus', '--decisoes', choice_file.name, '--executar', '--responsavel', 'Revisor', '--confirmar-sha256', workflow.sha(x.path('corpus/proposta.json')), '--decisoes-sha256', workflow.sha(choice_file))) == 0
    approved = json.loads(x.path('corpus/corpus_aprovado.json').read_text())
    key = approved['incluidos'][0]['evidencias'][0]['id_evidencia']
    plan = {'versao': 1, 'corpus_digest': prov.digest(approved), 'metadata': DocumentMetadata(titulo='Estudo sintético').model_dump(), 'usar_normas': False, 'secoes': [{'id': 'analise', 'titulo': 'Análise', 'tipo': 'analise', 'meta_palavras': 100, 'contexto': 'exemplo', 'evidencias': [key]}]}
    (x.root / 'redacao.json').write_text(json.dumps(plan))
    with patch('academic_pipeline.default_runtime.make_client', return_value=(api(key), 'modelo-teste')):
        assert execute(x, plan, *authorized(x, plan)) == 0
    assert trace(x, '--executar') == 0
    digest = audit.run(x, SimpleNamespace(plano_redacao='redacao.json', executar=False))['entrada_sha256']
    with patch('academic_pipeline.default_runtime.make_client', return_value=(audit_client(response), 'modelo-teste')):
        assert workflow.main(audit_args(x, '--executar', '--confirmar-sha256', digest, '--responsavel', 'Pesquisador', '--autorizar-orcamento-sha256', x.budget.sha)) == 0
    proposal = closure.prepare(x, 'redacao.json')
    decision = decisao_final(x, proposal)
    def close(value, name, responsible='Pesquisador'):
        return closure.fechar(x, 'redacao.json', value, approval_sha256=prov.digest(value), responsible=responsible,
                              output_dir=tmp_path / name, limite_paginas=100, pdf_engine='xelatex')
    with pytest.raises(ValueError, match='resolução'):
        close(decision, 'sem-resolucao')
    finding = proposal['achados'][0]
    decision['resolucoes'] = [{'paragrafo_id': finding['paragrafo_id'], 'achado_sha256': finding['achado_sha256'], 'justificativa': 'Limitação reconhecida e documentada.'}]
    with pytest.raises(ValueError):
        close(decision, 'sem-humano', '')
    for invalid in ('Não houve uso de IA.', {'etapas': [], 'supervisao_humana': True}):
        with pytest.raises(ValueError, match='IA'):
            close(dict(decision, declaracao_ia=invalid), 'ia')
    assert decision['acessos']
    with pytest.raises(ValueError, match='acesso'):
        close(dict(decision, acessos=[]), 'sem-acesso')
    bad = [dict(a) for a in decision['acessos']]
    bad[0]['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='Comprovante'):
        close(dict(decision, acessos=bad), 'acesso-adulterado')
    result = close(decision, 'aprovado')
    assert result['estado'] == 'ENTREGA_PERMITIDA'
    final = json.loads((tmp_path / 'aprovado' / 'documento.json').read_text())
    assert final['sections'][0] == proposal['documento']['sections'][0]
    assert final['bibliography'] == proposal['documento']['bibliography']
    assert json.loads((tmp_path / 'aprovado' / 'decisao.json').read_text())['decisao']['resolucoes'] == decision['resolucoes']


def test_fechamento_prisma_reconcilia_estudos_e_outras_fontes(prepared, tmp_path):
    import hashlib
    from test_m03d2_normative import inputs, decisions, dump
    from test_m03d3_redacao_integrada import plan, api, execute, authorized
    from test_m03d4_rastreabilidade_integrada import trace
    from test_m03c4_incremental_workflow import argv
    from academic_pipeline import scientific_semantic_audit as audit
    from types import SimpleNamespace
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
    digest = audit.run(x, SimpleNamespace(plano_redacao='redacao.json', executar=False))['entrada_sha256']
    with patch('academic_pipeline.default_runtime.make_client', return_value=(audit_client(supported()), 'modelo-teste')):
        assert workflow.main(audit_args(x, '--executar', '--confirmar-sha256', digest, '--responsavel', 'Revisor', '--autorizar-orcamento-sha256', x.budget.sha)) == 0
    proposal = closure.prepare(x, 'redacao.json')
    assert len(proposal['documento']['bibliography']['entries_used']) > 1
    raw = json.dumps({'metadata': {'titulo': 'Pesquisa'}, 'flow': {'identificados': 1, 'incluidos': 1},
        'included_studies': [{'bib_key': 'mar', 'titulo': 'Estudo', 'decisao': 'incluido'}]}).encode()
    x.path('prisma.json').write_bytes(raw)
    decision = decisao_final(x, proposal)
    decision['prisma'] = {'aplicavel': True, 'relatorio': 'prisma.json', 'sha256': hashlib.sha256(raw).hexdigest(), 'estudos_citados': ['mar']}
    normative = next(a for a in decision['acessos'] if a['fonte_id'] == 'lei1')
    assert normative['data'] == '2020-01-01'
    bad_accesses = [dict(a) for a in decision['acessos']]
    wrong = next(a for a in bad_accesses if a['fonte_id'] == 'lei1')
    wrong['data'] = '2024-01-01'
    proof = x.path(wrong['comprovante']).read_bytes().replace(b'2020-01-01', b'2024-01-01')
    x.path('comprovante-divergente.txt').write_bytes(proof)
    wrong.update(comprovante='comprovante-divergente.txt', sha256=hashlib.sha256(proof).hexdigest())
    bad = dict(decision, acessos=bad_accesses)
    with pytest.raises(ValueError, match='Data de acesso diverge'):
        closure.fechar(x, 'redacao.json', bad, approval_sha256=prov.digest(bad), responsible='Revisor', output_dir=tmp_path / 'data-divergente', limite_paginas=100)
    assert not (tmp_path / 'data-divergente').exists()
    for invalid in ([], ['fonte-inexistente']):
        bad = dict(decision, prisma=dict(decision['prisma'], estudos_citados=invalid))
        with pytest.raises(ValueError, match='PRISMA'):
            closure.fechar(x, 'redacao.json', bad, approval_sha256=prov.digest(bad), responsible='Revisor', output_dir=tmp_path / 'invalido', limite_paginas=100)
    result = closure.fechar(x, 'redacao.json', decision, approval_sha256=prov.digest(decision), responsible='Revisor', output_dir=tmp_path / 'prisma', limite_paginas=100, pdf_engine='xelatex')
    assert result['estado'] == 'ENTREGA_PERMITIDA'
    assert json.loads((tmp_path / 'prisma' / 'documento.json').read_text())['bibliography'] == proposal['documento']['bibliography']
