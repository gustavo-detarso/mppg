import json

from academic_pipeline.cli import main
from app_bundle.scripts.pipeline import prisma_busca_externa as search


def test_cli_pesquisa_deduplicacao_e_zero(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'config.toml').write_text('[pipeline]\nexecutar_documento = false\n[pesquisa]\ntema = "tema"\n[busca_prisma]\nbases = ["crossref"]\n', encoding='utf-8')
    monkeypatch.setattr(search, 'load_search_environment', lambda: None)
    monkeypatch.setattr(search.time, 'sleep', lambda _: None)
    items = [{'title': ['Primeiro'], 'DOI': '10.1234/example'},
             {'title': ['Primeiro'], 'DOI': '10.1234/example'}]
    requests = []
    def transport(url, **kwargs):
        requests.append(url)
        return json.dumps({'message': {'items': items}}).encode(), {}, url
    monkeypatch.setattr(search.safe_http, 'get', transport)
    args = ['cientifico', 'pesquisa', '--projeto', str(tmp_path), '--config', 'config.toml', '--saida', 'resultado']
    assert main(args) == 0
    assert not (tmp_path / 'resultado').exists()
    assert main(args + ['--executar']) == 0
    report = json.loads((tmp_path / 'resultado/relatorio_prisma.prisma_report.json').read_text())
    assert report['contagens']['registros_identificados'] == 2
    assert report['contagens']['duplicatas_removidas'] == 1
    assert requests and 'api.crossref.org/works?' in requests[0]
    assert report['estrategia_busca']['blocos']
    assert main(args + ['--executar']) == 2
    items.clear()
    args[args.index('resultado')] = 'zero'
    assert main(args + ['--executar']) == 0
    report = json.loads((tmp_path / 'zero/relatorio_prisma.prisma_report.json').read_text())
    assert report['contagens']['registros_identificados'] == 0
    assert json.loads((tmp_path / 'zero/relatorio_prisma.candidatos_deduplicados.json').read_text()) == []


def test_pesquisa_recusa_ia_e_caminho_externo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'config.toml').write_text('[pipeline]\nexecutar_documento = false\n[busca_prisma]\npre_triagem_ia = true\n')
    args = ['cientifico', 'pesquisa', '--projeto', str(tmp_path), '--config', 'config.toml', '--saida', 'saida', '--executar']
    assert main(args) == 2
    args[args.index('saida')] = '../fora'
    assert main(args) == 2
    assert not (tmp_path / 'saida').exists()


def test_cli_fechamento_bloqueia_sem_auditoria(tmp_path, monkeypatch):
    from test_m03c1_scientific_workflow import project as project_fixture
    monkeypatch.chdir(tmp_path)
    project = project_fixture.__wrapped__(tmp_path)
    args = ['cientifico', 'fechamento', '--projeto', str(project), '--plano', 'plano.json',
            '--plano-redacao', 'redacao.json']
    assert main(args) == 2
    assert main(args + ['--executar']) == 2
    assert not (project / 'cientifico').exists()


def _synthetic_pdf(title, text):
    """PDF determinístico, sem biblioteca adicional; Poppler extrai o texto real."""
    lines = [title] + [text + ' Observacao ' + str(i) for i in range(18)]
    stream = ('BT /F1 10 Tf 40 780 Td 14 TL ' + ' T* '.join('(' + line + ') Tj' for line in lines) + ' ET').encode('ascii')
    objects = [b'<< /Type /Catalog /Pages 2 0 R >>', b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
               b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>',
               b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
               b'<< /Length %d >>\nstream\n' % len(stream) + stream + b'\nendstream']
    data = b'%PDF-1.4\n%' + b'x' * 11000 + b'\n'
    offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data += str(i).encode() + b' 0 obj\n' + obj + b'\nendobj\n'
    xref = len(data)
    data += b'xref\n0 6\n0000000000 65535 f \n' + b''.join(b'%010d 00000 n \n' % off for off in offsets[1:])
    return data + b'trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n' % xref


def _research_to_corpus(root, domain, monkeypatch):
    """Uma única cadeia de artefatos, sem semear consolidação ou aquisição."""
    import os
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import Mock, patch
    from academic_pipeline import scientific_workflow as w, scientific_budget, scientific_corpus as corpus
    from app_bundle.scripts.pipeline import (prisma_pretriagem_reuso as triage,
        prisma_consolidacao_reuso as cons, prisma_aquisicao_reuso as acq,
        prisma_avaliacao_reuso as av, prisma_sintese_reuso as sy, scientific_provenance as prov)
    from app_bundle.scripts.pipeline.document_model import DocumentMetadata
    from test_m03a22_proveniencia import synth_result

    local = root / 'fontes/local.pdf'
    local.parent.mkdir()
    local.write_bytes(_synthetic_pdf('Local ' + domain, 'Fonte local obrigatoria sobre ' + domain + ' e contexto independente.'))
    (root / 'manifesto.json').write_text(json.dumps([{'id':'local', 'titulo':'Local ' + domain,
        'autores':'Autor Local', 'ano':'2023', 'natureza':'artigo', 'sha256':w.sha(local)}]))
    (root / 'busca.toml').write_text('[pipeline]\nexecutar_documento=false\n[pesquisa]\ntema="' + domain +
        '"\nrecorte="Recorte especifico"\nobjetivo="Analisar"\npergunta_pesquisa="Como?"\n[busca_prisma]\n'
        'bases=["openalex"]\ncriterios_inclusao=["Pertinente"]\ncriterios_exclusao=["Fora do escopo"]\n'
        '[openai]\nmodel="modelo-teste"\n')
    items = [{'id':'https://openalex.org/W'+str((100 if domain == 'oceanos' else 200)+i), 'title':label + ' ' + domain, 'doi':'https://doi.org/10.1234/'+domain+str(i),
        'type':'article', 'publication_year':2024, 'authorships':[{'author':{'display_name':'Autor Teste'}}],
        'primary_location':{'pdf_url':'https://example.org/'+domain+str(i)+'.pdf'},
        'abstract_inverted_index':{'Estudo':[0], domain:[1]}} for i,label in enumerate(('Incluido','Excluido','Indisponivel'),1)]
    downloads = []
    included_pdf = _synthetic_pdf(items[0]['title'], 'Evidencia empirica sobre ' + domain + ' medida no estudo selecionado.')
    def transport(url, **kwargs):
        if url.startswith('https://api.openalex.org/works?'):
            return json.dumps({'results':items+[items[0]]}).encode(), {}, url
        if url == items[0]['primary_location']['pdf_url']:
            downloads.append(url); return included_pdf, {'Content-Type':'application/pdf'}, url
        if url == items[2]['primary_location']['pdf_url']:
            downloads.append(url); return b'not a PDF', {}, url
        raise AssertionError('HTTP inesperado: ' + url)
    monkeypatch.setattr(search, 'load_search_environment', lambda: None)
    monkeypatch.setattr(search.time, 'sleep', lambda _: None)
    monkeypatch.setattr(search.safe_http, 'get', transport)
    assert main(['cientifico','pesquisa','--projeto',str(root),'--config','busca.toml','--saida','busca','--executar']) == 0
    initial = root / 'busca/relatorio_prisma.prisma_report.json'
    candidates = root / 'busca/relatorio_prisma.candidatos_deduplicados.json'
    # A cópia vinculada ao plano não conserva o nome nem o diretório da busca.
    renamed = root / 'candidatos-renomeados.json'
    renamed.write_bytes(candidates.read_bytes())
    candidates = renamed
    rows = json.loads(candidates.read_text())
    assert len(rows) == 3
    ids = {r['titulo'].split()[0]:r['id_registro'] for r in rows}
    included_id, excluded_id, missing_id = (ids[k] for k in ('Incluido','Excluido','Indisponivel'))
    policy={'versao':1,'modelo':'modelo-teste','limite_tokens':1000000,'limite_micro_usd':1000000,
        'limite_chamadas':20,'max_completion_tokens':500,'entrada_micro_usd_por_milhao':1,'saida_micro_usd_por_milhao':1}
    (root/'orcamento.json').write_text(json.dumps(policy))
    (root/'plano.json').write_text(json.dumps({'versao':1,'execucao':'teste','config':'busca.toml',
        'candidatos':str(candidates.relative_to(root)),'manifesto':'manifesto.json','fontes':'fontes',
        'registros':len(rows),'quotas':{'consulta_unica':2},'intervalos':{},'orcamento':'orcamento.json'}))
    x=w.Workflow(root,'plano.json')
    fake=Mock(); fake.base_url='https://api.openai.com/v1'; fake.with_options.return_value=fake
    def respond(**kw):
        prompt=kw['messages'][1]['content']
        if 'Registros para pré-triagem:\n' in prompt:
            records=json.loads(prompt.split('Registros para pré-triagem:\n',1)[1])['registros']
            body={'registros':[{'id_registro':r['id_registro'],'escore_aderencia_ia':90,'confianca_ia':85,
                'recomendacao_ia':'PROVAVEL_EXCLUSAO' if r['id_registro']==excluded_id else 'PRIORIDADE_ALTA',
                'bloco_tematico_ia':'Consulta única','justificativa_ia':'Triagem simulada'} for r in records]}
        else:
            data=json.loads(prompt)
            if 'trechos' in data:
                body={'observacao':'ok','evidencias':[{'id_trecho':data['trechos'][0]['id_trecho'],
                    'categoria':'RESULTADO','interpretacao':'Relato sintetico'}]}
            else:
                body=synth_result(data['dados'])
                if data['dados']['documento']['origem']=='OBRIGATORIA_LOCAL':
                    body['recomendacao']='MANTER_OBRIGATORIA'
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(body)))],
            usage=SimpleNamespace(prompt_tokens=10,completion_tokens=10,total_tokens=20),id='ficticio')
    fake.chat.completions.create.side_effect=respond
    native_run=w.subprocess.run
    modules={m.__name__:m for m in (triage,cons,acq,av,sy)}
    def dispatch(cmd,**kw):
        if len(cmd)<3 or cmd[1]!='-m' or cmd[2] not in modules: return native_run(cmd,**kw)
        with patch.object(sys,'argv',[cmd[2],*cmd[3:]]), patch.dict(os.environ,kw.get('env',{})):
            modules[cmd[2]].main()
        return SimpleNamespace(returncode=0)
    def client(*args,**kwargs):
        return scientific_budget.wrap_from_context(fake,'modelo-teste',os.environ.get(scientific_budget.ENV)), 'modelo-teste'
    base=['cientifico','--projeto',str(root),'--plano','plano.json']
    auth=['--executar','--autorizar-orcamento-sha256',x.budget.sha]
    with patch.object(w.subprocess,'run',side_effect=dispatch), patch('academic_pipeline.default_runtime.make_client',side_effect=client):
        assert main(base+['pretriagem','--executar'])==2
        assert fake.chat.completions.create.call_count==0
        assert main(base+['pretriagem']+auth)==0
        assert main(base+['consolidar','--executar'])==0
        consolidated=json.loads(x.path('consolidacao/consolidacao.json').read_text())
        assert consolidated['auditoria']['fingerprint']['input_sha256']==w.sha(candidates)
        assert {r['id_registro'] for r in consolidated['candidatos_originais']}==set(ids.values())
        assert consolidated['fontes_locais'][0]['sha256']==w.sha(local)
        assert main(base+['propor','--executar'])==0
        proposal=json.loads(x.path('proposta/proposta.json').read_text())
        assert {r['id_registro'] for r in proposal['selecionados']}=={included_id,missing_id}
        assert main(base+['aprovar','--executar'])==2
        assert main(base+['aprovar','--executar','--responsavel','Revisor','--todos',
            '--confirmar-sha256',w.sha(x.path('proposta/proposta.json'))])==0
        assert main(base+['adquirir','--executar'])==0
        results={r['id_registro']:r for r in (json.loads(f.read_text()) for f in x.path('aquisicao').glob('[0-9][0-9][0-9][0-9].json'))}
        assert set(results)=={included_id,missing_id}
        assert results[missing_id]['status']=='NAO_RECUPERADO'
        assert results[included_id]['status']=='PDF_RECUPERADO_PARA_REVISAO'
        acquired_hash=results[included_id]['sha256']
        assert acquired_hash==w.sha(Path(results[included_id]['pdf_path']))
        assert len(downloads)==2
        assert main(base+['avaliar','--esperados','2']+auth)==0
        assert main(base+['sintetizar']+auth)==0
    assert main(base+['revisar-corpus','--executar'])==0
    proposal=json.loads(x.path('corpus/proposta.json').read_text())
    docs={d['documento']['id']:d for d in proposal['documentos']}
    assert set(docs)=={included_id,'local'}
    assert docs[included_id]['documento']['sha256']==acquired_hash
    assert docs['local']['documento']['sha256']==w.sha(local)
    decisions=corpus.template(proposal)
    for d in decisions['decisoes']:
        item=docs[d['id']]; doc=item['documento']
        d.update(decisao='INCLUIR',justificativa='Conferencia humana simulada',
            metadados={'titulo':doc['titulo'],'autores':['Autor, A.'],'ano':doc['ano'],'tipo':'article',
                'paginas_editoriais':'SEM_FOLIO','doi':doc['doi']},
            evidencias=[item['evidencias'][0]['id_evidencia']])
    decision_path=root/'decisoes-corpus.json'; decision_path.write_text(json.dumps(decisions))
    assert main(base+['aprovar-corpus','--decisoes',decision_path.name,'--executar','--responsavel','Revisor',
        '--confirmar-sha256',w.sha(x.path('corpus/proposta.json')),'--decisoes-sha256',w.sha(decision_path)])==0
    c=json.loads(x.path('corpus/corpus_aprovado.json').read_text())
    ev={item['documento']['id']:item['evidencias'][0]['id_evidencia'] for item in c['incluidos']}
    assert c['contagens']['incluidos_externos']==1 and c['contagens']['locais_obrigatorios']==1
    p={'versao':1,'corpus_digest':prov.digest(c),'metadata':DocumentMetadata(titulo='Estudo '+domain).model_dump(),
        'usar_normas':False,'secoes':[{'id':'analise','titulo':'Analise','tipo':'analise','meta_palavras':100,
        'contexto':domain,'evidencias':[ev[included_id],ev['local']]}]}
    (root/'redacao.json').write_text(json.dumps(p))
    return x,p,ev[included_id],ev['local'],included_id,excluded_id,missing_id,acquired_hash,initial,candidates


def test_cli_fluxo_cientifico_ponta_a_ponta_simulado(tmp_path, monkeypatch, capsys):
    from pathlib import Path
    from unittest.mock import patch
    from app_bundle.scripts.pipeline import scientific_provenance as prov
    from test_m03d3_redacao_integrada import api
    from test_m03d5_auditoria_integrada import audit_client
    from test_m03d6_fechamento_integrado import decisao_final
    from app_bundle.scripts.pipeline.prisma_model import PrismaReport
    from academic_pipeline.scientific_writing import bibliographic_key
    import hashlib
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('TEXMFVAR', str(tmp_path / 'tex-cache'))
    for domain in ('oceanos','astronomia'):
        root=tmp_path/domain; root.mkdir()
        x,p,key,local_key,included_id,excluded_id,missing_id,acquired_hash,initial,candidates = _research_to_corpus(root,domain,monkeypatch)
        base = ['cientifico', '--projeto', str(root), '--plano', 'plano.json']
        writing = base + ['redigir', '--plano-redacao', 'redacao.json']
        auth = ['--executar', '--responsavel', 'Pesquisador', '--confirmar-sha256',
                prov.digest(p), '--autorizar-orcamento-sha256', x.budget.sha]
        writer = api(key, 'Resultado sintético sobre ' + domain + '.')
        payload = json.loads(writer.chat.completions.create.return_value.choices[0].message.content)
        payload['paragrafos'][0]['evidencias'] = [key, local_key]
        writer.chat.completions.create.return_value.choices[0].message.content = json.dumps(payload)
        with patch('academic_pipeline.default_runtime.make_client', return_value=(writer, 'modelo-teste')):
            assert main(writing) == 0
            assert main(writing + ['--executar']) == 2
            assert writer.chat.completions.create.call_count == 0
            assert main(writing + auth) == 0
            assert main(writing + auth) == 0
            assert writer.chat.completions.create.call_count == 1
        assert domain in writer.chat.completions.create.call_args.kwargs['messages'][1]['content']
        trace = base + ['rastrear', '--plano-redacao', 'redacao.json']
        assert main(trace + ['--executar']) == 0
        matrix = json.loads(x.path('redacao/rastreabilidade.json').read_text())
        assert {e['id'] for e in matrix['paragrafos'][0]['evidencias']} == {key, local_key}
        source = next(e for e in matrix['paragrafos'][0]['evidencias'] if e['id'] == key)
        assert source['fonte_id'] == included_id
        assert source['proveniencia_documento']['sha256'] == acquired_hash
        assert source['proveniencia_evidencia']['sha256'] == acquired_hash
        audit = base + ['auditar', '--plano-redacao', 'redacao.json']
        capsys.readouterr()
        assert main(audit) == 0
        digest = json.loads(capsys.readouterr().out)['entrada_sha256']
        response = {'paragrafos': [{'paragrafo_id': 'analise:1', 'classificacao': 'SUSTENTADO',
                                    'justificativa': 'Excerto examinado.', 'achados': []}]}
        client = audit_client(response)
        audit_auth = ['--executar', '--confirmar-sha256', digest, '--responsavel', 'Pesquisador',
                      '--autorizar-orcamento-sha256', x.budget.sha]
        with patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
            assert main(audit + audit_auth) == 0
            assert main(audit + audit_auth) == 0
            assert client.chat.completions.create.call_count == 1
        close = ['cientifico', 'fechamento', '--projeto', str(root), '--plano', 'plano.json',
                 '--plano-redacao', 'redacao.json']
        capsys.readouterr()
        assert main(close) == 0
        proposal = json.loads(capsys.readouterr().out)['proposta']
        decision = decisao_final(x, proposal)
        sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        cited = proposal['documento']['bibliography']['entries_used']
        included_key=bibliographic_key(included_id)
        assert included_key != included_id and set(cited)=={included_key,'local'}
        decisions={'busca_sha256':sha(initial),'candidatos_sha256':sha(candidates),'decisoes':[
            {'id_registro':included_id,'decisao':'incluido','bib_key':included_key,'justificativa':'Corpus aprovado'},
            {'id_registro':excluded_id,'decisao':'excluido_triagem','justificativa':'Fora do escopo'},
            {'id_registro':missing_id,'decisao':'nao_recuperado','justificativa':'PDF indisponivel'}]}
        decisions_path = root / 'decisoes-prisma.json'
        decisions_path.write_text(json.dumps(decisions))
        report = x.path('prisma.json')
        assert main(['cientifico', 'reconciliar-prisma', '--projeto', str(root),
                     '--busca', str(initial.relative_to(root)), '--candidatos',
                     str(candidates.relative_to(root)), '--decisoes', decisions_path.name,
                     '--confirmar-sha256', sha(decisions_path), '--responsavel', 'Pesquisador',
                     '--saida', str(report.relative_to(root)), '--executar']) == 0
        parsed=PrismaReport.model_validate_json(report.read_bytes())
        assert parsed.flow.incluidos==1 and parsed.flow.textos_nao_recuperados==1 and parsed.flow.excluidos_titulo_resumo==1
        assert parsed.included_studies[0].bib_key==included_key
        assert parsed.included_studies[0].metadados['id_registro']==included_id
        decision['prisma'] = {'aplicavel': True, 'relatorio': report.name,
                              'sha256': sha(report), 'estudos_citados': [included_key]}
        decision_path = root / 'fechamento.json'
        decision_path.write_text(json.dumps(decision), encoding='utf-8')
        options = ['--executar', '--decisao', decision_path.name, '--confirmar-sha256',
                   prov.digest(decision), '--responsavel', 'Pesquisador', '--saida', 'entrega',
                   '--limite-paginas', '100', '--pdf-engine', 'xelatex']
        with patch('academic_pipeline.default_runtime.make_client', side_effect=AssertionError('API na renderização')):
            # Retirar os marcadores não transforma pesquisa nativa em relatório legado.
            stripped = json.loads(report.read_text())
            stripped['diagnostics']['parametros'] = {}
            stripped_path = x.path('prisma-sem-origem.json')
            stripped_path.write_text(json.dumps(stripped))
            forged = json.loads(json.dumps(decision))
            forged['prisma'].update(relatorio=stripped_path.name, sha256=sha(stripped_path))
            decision_path.write_text(json.dumps(forged))
            forged_options = options.copy()
            forged_options[forged_options.index('--confirmar-sha256') + 1] = prov.digest(forged)
            assert main(close + forged_options) == 2
            assert not (root / 'entrega').exists()
            invalid = json.loads(json.dumps(decision))
            invalid['prisma']['sha256'] = '0' * 64
            decision_path.write_text(json.dumps(invalid), encoding='utf-8')
            invalid_options = options.copy()
            invalid_options[invalid_options.index('--confirmar-sha256') + 1] = prov.digest(invalid)
            assert main(close + invalid_options) == 2
            invalid['prisma']['sha256'] = sha(report)
            invalid['prisma']['estudos_citados'] = ['fonte-alheia']
            decision_path.write_text(json.dumps(invalid), encoding='utf-8')
            invalid_options[invalid_options.index('--confirmar-sha256') + 1] = prov.digest(invalid)
            assert main(close + invalid_options) == 2
            # Recompute the decision and report hashes: a locally cited source
            # is still not the acquired external study, even if hashes agree.
            wrong=json.loads(json.dumps(decisions))
            wrong['decisoes'][0]['bib_key']='local'
            wrong_path=root/'decisoes-prisma-erradas.json'
            wrong_path.write_text(json.dumps(wrong))
            wrong_report=x.path('prisma-errado.json')
            assert main(['cientifico','reconciliar-prisma','--projeto',str(root),
                '--busca',str(initial.relative_to(root)),'--candidatos',str(candidates.relative_to(root)),
                '--decisoes',wrong_path.name,'--confirmar-sha256',sha(wrong_path),'--responsavel','Pesquisador',
                '--saida',str(wrong_report.relative_to(root)),'--executar'])==0
            invalid=json.loads(json.dumps(decision))
            invalid['prisma'].update(relatorio=wrong_report.name,sha256=sha(wrong_report),estudos_citados=['local'])
            decision_path.write_text(json.dumps(invalid))
            invalid_options[invalid_options.index('--confirmar-sha256')+1]=prov.digest(invalid)
            assert main(close+invalid_options)==2
            assert not (root/'entrega').exists()
            # The original search bytes must still be available and unchanged.
            raw=initial.read_bytes()
            initial.write_bytes(raw+b' ')
            decision_path.write_text(json.dumps(decision), encoding='utf-8')
            assert main(close+options)==2
            assert not (root/'entrega').exists()
            initial.write_bytes(raw)
            # Deliberately corrupt the actual downloaded PDF, not merely a hash field.
            actual_pdf=Path(source['proveniencia_documento']['arquivo'])
            raw_pdf=actual_pdf.read_bytes(); actual_pdf.write_bytes(raw_pdf+b' ')
            assert main(close+options)==2
            assert not (root/'entrega').exists()
            actual_pdf.write_bytes(raw_pdf)
            assert main(close + options) == 0
        assert (root / 'entrega/documento.pdf').is_file()
        assert (root / 'entrega/manifesto.json').is_file()
        document = json.loads((root / 'entrega/documento.json').read_text())
        assert domain in document['sections'][0]['blocks'][0]['content'][0]['text']


def test_cli_aprovacao_e_orcamento_bloqueiam(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import patch
    from academic_pipeline import scientific_budget
    from app_bundle.scripts.pipeline import scientific_provenance as prov
    from test_m03c1_scientific_workflow import project as project_fixture
    from test_m03d3_redacao_integrada import prepared as prepared_fixture, plan, api

    monkeypatch.chdir(tmp_path)
    project = project_fixture.__wrapped__(tmp_path)
    setup = prepared_fixture.__wrapped__(project, SimpleNamespace(param='oceanos'))
    x = next(setup)
    try:
        p, key = plan(x)
        args = ['cientifico', '--projeto', str(project), '--plano', 'plano.json',
                'redigir', '--plano-redacao', 'redacao.json']
        approval = ['--responsavel', 'Pesquisador', '--confirmar-sha256', prov.digest(p)]
        budget = ['--autorizar-orcamento-sha256', x.budget.sha]
        client = api(key)
        before = x.budget.status()['chamadas']
        with patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
            assert main(args) == 0
            assert main(args + ['--executar'] + budget) == 2
            assert main(args + ['--executar'] + approval) == 2
            assert main(args + ['--executar'] + approval + ['--autorizar-orcamento-sha256', '0' * 64]) == 2
            assert main(args + ['--executar', '--responsavel', 'Pesquisador', '--confirmar-sha256', '0' * 64] + budget) == 2
            assert client.chat.completions.create.call_count == 0
            assert x.budget.status()['chamadas'] == before
            assert not x.path('redacao/documento.json').exists()
            # Consumir o limite por chamadas sintéticas efetivamente contabilizadas.
            wrapped = scientific_budget.BudgetClient(client, x.budget, 'redigir')
            for _ in range(x.budget.policy['limite_chamadas'] - before):
                wrapped.chat.completions.create(model='modelo-teste', messages=[{'role': 'user', 'content': 'ensaio'}])
            calls = client.chat.completions.create.call_count
            assert main(args + ['--executar'] + approval + budget) == 2
            assert client.chat.completions.create.call_count == calls
            assert x.budget.status()['chamadas'] == x.budget.policy['limite_chamadas']
            assert not x.path('redacao/documento.json').exists()
    finally:
        setup.close()


def test_cli_retomada_sem_chamadas_repetidas(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import patch
    from app_bundle.scripts.pipeline import scientific_provenance as prov
    from test_m03c1_scientific_workflow import project as project_fixture
    from test_m03d3_redacao_integrada import prepared as prepared_fixture, plan, api

    monkeypatch.chdir(tmp_path)
    project = project_fixture.__wrapped__(tmp_path)
    setup = prepared_fixture.__wrapped__(project, SimpleNamespace(param='astronomia'))
    x = next(setup)
    try:
        p, key = plan(x, 'astronomia')
        args = ['cientifico', '--projeto', str(project), '--plano', 'plano.json', 'redigir',
                '--plano-redacao', 'redacao.json', '--executar', '--responsavel', 'Pesquisador',
                '--confirmar-sha256', prov.digest(p), '--autorizar-orcamento-sha256', x.budget.sha]
        client = api(key)
        with patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
            assert main(args) == 0
            count = x.budget.status()['chamadas']
            assert main(args) == 0
            assert client.chat.completions.create.call_count == 1
            assert x.budget.status()['chamadas'] == count
            (project / 'redacao.json').write_text(json.dumps(p | {'versao': 2}))
            assert main(args) == 2
            assert client.chat.completions.create.call_count == 1
    finally:
        setup.close()


def test_cli_preserva_comandos_legados(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    import pytest
    from app_bundle.scripts.pipeline.institution_layouts import resolve_layout_spec
    from app_bundle.scripts.pipeline.document_model import AcademicDocument
    from academic_pipeline.document_orchestration import load_existing_document_json_impl
    with pytest.raises(SystemExit) as exc:
        main(['--help'])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert '--check-config' in help_text
    assert '--config' in help_text
    with pytest.raises(SystemExit) as exc:
        main(['cientifico', '--help'])
    assert exc.value.code == 0
    help_text = ' '.join(capsys.readouterr().out.split())
    assert 'cientifico pesquisa --help' in help_text
    assert 'cientifico fechamento --help' in help_text
    # Exercita a rota oficial existente, sem rede nem geração de arquivos.
    (tmp_path / 'legado.toml').write_text('[instituicao]\nperfil = "fgv"\n', encoding='utf-8')
    assert main(['--config', 'legado.toml', '--list-layouts']) == 0
    assert capsys.readouterr().out.strip()
    document = AcademicDocument(metadata={'titulo': 'Dissertação sintética'}, sections=[
        {'id': 'capitulo', 'title': 'Capítulo', 'blocks': [
            {'type': 'paragraph', 'content': [{'type': 'text', 'text': 'Texto local.'}]}]}])
    path = tmp_path / 'documento.json'
    path.write_text(document.model_dump_json(), encoding='utf-8')
    loaded = load_existing_document_json_impl({'AcademicDocument': AcademicDocument}, path)
    assert loaded.sections[0].blocks[0].content[0].text == 'Texto local.'
    spec = resolve_layout_spec({'instituicao': {'perfil': 'fgv'}, 'documento': {
        'tipo_documento': 'dissertação', 'layout': 'custom', 'template_org': 'modelo.org'}})
    assert (spec.genero_academico, spec.classe_latex, spec.template) == (
        'dissertacao', 'fgv-dissertacao', 'modelo.org')


def test_pesquisa_distingue_falha_de_provedor_e_resultado_zero(tmp_path, monkeypatch, capsys):
    """Uma fonte indisponível não transforma a resposta vazia de outra em falha total."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(search, 'load_search_environment', lambda: None)
    monkeypatch.setattr(search.time, 'sleep', lambda _: None)
    (tmp_path / 'config.toml').write_text(
        '[pipeline]\nexecutar_documento=false\n[pesquisa]\ntema="tema"\n'
        '[busca_prisma]\nbases=["crossref", "openalex"]\n', encoding='utf-8')
    def transport(url, **kwargs):
        if 'crossref.org' in url:
            raise TimeoutError('indisponibilidade simulada')
        assert 'openalex.org' in url
        return b'{"results": []}', {}, url
    monkeypatch.setattr(search.safe_http, 'get', transport)
    args = ['cientifico', 'pesquisa', '--projeto', str(tmp_path), '--config', 'config.toml',
            '--saida', 'busca', '--executar']
    assert main(args) == 0
    report = json.loads((tmp_path / 'busca/relatorio_prisma.prisma_report.json').read_text())
    assert report['contagens']['registros_identificados'] == 0
    sources = {entry['provider']: entry for entry in report['fontes']}
    assert sources['crossref']['error']
    assert not sources['openalex']['error']
    assert json.loads((tmp_path / 'busca/relatorio_prisma.candidatos_deduplicados.json').read_text()) == []


def test_busca_alimenta_diagnostico_pretriagem_por_cli(tmp_path, monkeypatch, capsys):
    """A saída real da busca é a entrada imutável do plano científico."""
    import hashlib
    import os
    from pathlib import Path
    monkeypatch.setenv('PYTHONPATH', str(Path(__file__).resolve().parents[2]) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(search, 'load_search_environment', lambda: None)
    monkeypatch.setattr(search.time, 'sleep', lambda _: None)
    (tmp_path / 'fontes').mkdir()
    (tmp_path / 'manifesto.json').write_text('[]', encoding='utf-8')
    (tmp_path / 'busca.toml').write_text(
        '[pipeline]\nexecutar_documento=false\n'
        '[pesquisa]\ntema="Oceanos"\nrecorte="Costas"\nobjetivo="Analisar"\npergunta_pesquisa="Como?"\n'
        '[busca_prisma]\nbases=["crossref"]\ncriterios_inclusao=["Oceanos"]\ncriterios_exclusao=["Outros"]\n'
        '[openai]\nmodel="modelo-teste"\n', encoding='utf-8')
    def transport(url, **kwargs):
        return json.dumps({'message': {'items': [{'title': ['Estudo dos oceanos'],
            'DOI': '10.1234/oceanos', 'abstract': 'Observação sintética.'}]}}).encode(), {}, url
    monkeypatch.setattr(search.safe_http, 'get', transport)
    assert main(['cientifico', 'pesquisa', '--projeto', str(tmp_path), '--config', 'busca.toml',
                 '--saida', 'busca', '--executar']) == 0
    candidates = tmp_path / 'busca/relatorio_prisma.candidatos_deduplicados.json'
    rows = json.loads(candidates.read_text())
    assert len(rows) == 1 and rows[0]['id_registro']
    digest = hashlib.sha256(candidates.read_bytes()).hexdigest()
    plan = {'versao': 1, 'execucao': 'ensaio', 'config': 'busca.toml',
            'candidatos': str(candidates.relative_to(tmp_path)), 'manifesto': 'manifesto.json',
            'fontes': 'fontes', 'registros': 1, 'quotas': {'b1': 1}, 'intervalos': {}}
    (tmp_path / 'plano.json').write_text(json.dumps(plan), encoding='utf-8')
    assert main(['cientifico', '--projeto', str(tmp_path), '--plano', 'plano.json', 'pretriagem']) == 0
    assert hashlib.sha256(candidates.read_bytes()).hexdigest() == digest
    assert not (tmp_path / 'cientifico').exists()


def test_relatorio_inicial_nao_e_decisao_prisma_final(tmp_path, monkeypatch):
    """A busca ainda não representa triagem humana nem pode ser promovida ao fechamento."""
    import pytest
    from pydantic import ValidationError
    from app_bundle.scripts.pipeline.prisma_model import PrismaReport

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(search, 'load_search_environment', lambda: None)
    monkeypatch.setattr(search.time, 'sleep', lambda _: None)
    (tmp_path / 'busca.toml').write_text(
        '[pipeline]\nexecutar_documento=false\n[pesquisa]\ntema="Oceanos"\n'
        '[busca_prisma]\nbases=["crossref"]\n', encoding='utf-8')
    def transport(url, **kwargs):
        return json.dumps({'message': {'items': [
            {'title': ['Estudo sintético'], 'DOI': '10.1234/sintetico'}]}}).encode(), {}, url
    monkeypatch.setattr(search.safe_http, 'get', transport)
    assert main(['cientifico', 'pesquisa', '--projeto', str(tmp_path), '--config',
                 'busca.toml', '--saida', 'busca', '--executar']) == 0
    report = tmp_path / 'busca/relatorio_prisma.prisma_report.json'
    candidates = tmp_path / 'busca/relatorio_prisma.candidatos_deduplicados.json'
    assert len(json.loads(candidates.read_text(encoding='utf-8'))) == 1
    assert json.loads(report.read_text(encoding='utf-8'))['contagens']['estudos_incluidos'] == 0
    with pytest.raises(ValidationError):
        PrismaReport.model_validate_json(report.read_bytes())


def test_reconciliacao_prisma_decisoes_vinculadas(tmp_path, monkeypatch):
    import hashlib
    from app_bundle.scripts.pipeline.prisma_model import PrismaReport
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(search, 'load_search_environment', lambda: None)
    monkeypatch.setattr(search.time, 'sleep', lambda _: None)
    (tmp_path / 'busca.toml').write_text('[pipeline]\nexecutar_documento=false\n[pesquisa]\ntema="Oceanos"\n[busca_prisma]\nbases=["crossref"]\n')
    def transport(url, **kwargs):
        items = [{'title': [title], 'DOI': '10.1234/' + str(i)} for i, title in enumerate(('Incluído', 'Excluído', 'Não recuperado'))]
        return json.dumps({'message': {'items': items}}).encode(), {}, url
    monkeypatch.setattr(search.safe_http, 'get', transport)
    assert main(['cientifico', 'pesquisa', '--projeto', str(tmp_path), '--config', 'busca.toml', '--saida', 'busca', '--executar']) == 0
    initial = tmp_path / 'busca/relatorio_prisma.prisma_report.json'
    candidates = tmp_path / 'busca/relatorio_prisma.candidatos_deduplicados.json'
    rows = json.loads(candidates.read_text())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    decisions = {'busca_sha256': sha(initial), 'candidatos_sha256': sha(candidates), 'decisoes': [
        {'id_registro': rows[0]['id_registro'], 'decisao': 'incluido', 'bib_key': 'fonte', 'justificativa': 'Examinado'},
        {'id_registro': rows[1]['id_registro'], 'decisao': 'excluido_triagem', 'justificativa': 'Fora do escopo'},
        {'id_registro': rows[2]['id_registro'], 'decisao': 'nao_recuperado', 'justificativa': 'PDF indisponível'}]}
    path = tmp_path / 'decisoes.json'
    path.write_text(json.dumps(decisions))
    args = ['cientifico', 'reconciliar-prisma', '--projeto', str(tmp_path), '--busca', str(initial.relative_to(tmp_path)), '--candidatos', str(candidates.relative_to(tmp_path)), '--decisoes', 'decisoes.json', '--confirmar-sha256', sha(path), '--responsavel', 'Pesquisador', '--saida', 'prisma.json']
    assert main(args) == 0
    assert not (tmp_path / 'prisma.json').exists()
    assert main(args + ['--executar']) == 0
    report = PrismaReport.model_validate_json((tmp_path / 'prisma.json').read_bytes())
    assert report.flow.incluidos == 1 and report.flow.textos_nao_recuperados == 1
    assert report.flow.excluidos_titulo_resumo == 1
    assert report.included_studies[0].bib_key == 'fonte'
    assert report.diagnostics.parametros['busca_sha256'] == sha(initial)
    decisions['candidatos_sha256'] = '0' * 64
    path.write_text(json.dumps(decisions))
    args[args.index('prisma.json')] = 'invalido.json'
    args[args.index('--confirmar-sha256') + 1] = sha(path)
    assert main(args + ['--executar']) == 2
    assert not (tmp_path / 'invalido.json').exists()


def test_busca_pretriagem_consolidacao_fontes_obrigatorias(tmp_path, monkeypatch):
    """Os candidatos buscados atravessam a pré-triagem e a consolidação nativas."""
    import hashlib
    import os
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock, patch
    from academic_pipeline import scientific_workflow as w, scientific_budget
    from app_bundle.scripts.pipeline import prisma_pretriagem_reuso as triage
    from app_bundle.scripts.pipeline import prisma_consolidacao_reuso as consolidation

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(search, 'load_search_environment', lambda: None)
    monkeypatch.setattr(search.time, 'sleep', lambda _: None)
    monkeypatch.setattr(search.safe_http, 'get', lambda url, **kw: (
        json.dumps({'message': {'items': [
            {'title': ['Estudo marítimo'], 'DOI': '10.1234/mar', 'abstract': 'Estudo sintético'},
            {'title': ['Outro estudo'], 'DOI': '10.1234/outro', 'abstract': 'Outro estudo sintético'}]}}).encode(), {}, url))
    (tmp_path / 'fontes').mkdir()
    pdf = tmp_path / 'fontes/local.pdf'
    pdf.write_bytes(b'PDF sintetico local')
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    (tmp_path / 'manifesto.json').write_text(json.dumps([
        {'id': 'local', 'titulo': 'Fonte obrigatória', 'autores': 'Autor', 'sha256': sha(pdf)}]))
    (tmp_path / 'busca.toml').write_text(
        '[pipeline]\nexecutar_documento=false\n[pesquisa]\ntema="Oceanos"\nrecorte="Costas"\n'
        'objetivo="Analisar"\npergunta_pesquisa="Como?"\n[busca_prisma]\n'
        'bases=["crossref"]\ncriterios_inclusao=["Oceanos"]\ncriterios_exclusao=["Outros"]\n'
        '[openai]\nmodel="modelo-teste"\n')
    assert main(['cientifico', 'pesquisa', '--projeto', str(tmp_path), '--config', 'busca.toml',
                 '--saida', 'busca', '--executar']) == 0
    candidates = tmp_path / 'busca/relatorio_prisma.candidatos_deduplicados.json'
    rows = json.loads(candidates.read_text())
    policy = {'versao': 1, 'modelo': 'modelo-teste', 'limite_tokens': 1000000,
              'limite_micro_usd': 1000000, 'limite_chamadas': 5, 'max_completion_tokens': 500,
              'entrada_micro_usd_por_milhao': 1, 'saida_micro_usd_por_milhao': 1}
    (tmp_path / 'orcamento.json').write_text(json.dumps(policy))
    plan = {'versao': 1, 'execucao': 'teste', 'config': 'busca.toml',
            'candidatos': str(candidates.relative_to(tmp_path)), 'manifesto': 'manifesto.json',
            'fontes': 'fontes', 'registros': len(rows), 'quotas': {'b1': 1},
            'intervalos': {}, 'orcamento': 'orcamento.json'}
    (tmp_path / 'plano.json').write_text(json.dumps(plan))
    x = w.Workflow(tmp_path, 'plano.json')
    fake = Mock(); fake.with_options.return_value = fake
    def respond(**kw):
        prompt = kw['messages'][1]['content']
        records = json.loads(prompt.split('Registros para pré-triagem:\n', 1)[1])['registros']
        body = {'registros': [{'id_registro': r['id_registro'], 'escore_aderencia_ia': 90,
                'confianca_ia': 85, 'recomendacao_ia': 'PRIORIDADE_ALTA',
                'bloco_tematico_ia': 'Oceanos', 'justificativa_ia': 'Pertinente'} for r in records]}
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(body)))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10, total_tokens=20), id='ficticio')
    fake.chat.completions.create.side_effect = respond
    def dispatch(cmd, **kw):
        module = triage if cmd[2].endswith('pretriagem_reuso') else consolidation
        with patch.object(sys, 'argv', [cmd[2], *cmd[3:]]), patch.dict(os.environ, kw.get('env', {})):
            module.main()
        return SimpleNamespace(returncode=0)
    base = ['cientifico', '--projeto', str(tmp_path), '--plano', 'plano.json']
    with patch.object(w.subprocess, 'run', side_effect=dispatch), patch(
            'academic_pipeline.default_runtime.make_client',
            return_value=(scientific_budget.BudgetClient(fake, x.budget, 'pretriagem'), 'modelo-teste')):
        assert main(base + ['pretriagem', '--executar']) == 2
        assert fake.chat.completions.create.call_count == 0
        assert main(base + ['pretriagem', '--executar', '--autorizar-orcamento-sha256', x.budget.sha]) == 0
        assert main(base + ['consolidar', '--executar']) == 0
    result = json.loads(x.path('consolidacao/consolidacao.json').read_text())
    assert {r['id_registro'] for r in result['candidatos_originais']} == {r['id_registro'] for r in rows}
    assert result['auditoria']['fingerprint']['input_sha256'] == sha(candidates)
    assert result['fontes_locais'][0]['sha256'] == sha(pdf)


def test_origem_pesquisa_anterior_por_hash_e_relatorio_manual(tmp_path):
    """Busca anterior ao marcador é reconhecida pelo conteúdo, não pelo nome."""
    from types import SimpleNamespace
    import hashlib
    import pytest
    from academic_pipeline.scientific_closure import verificar_proveniencia_prisma

    candidates = tmp_path / 'copia.json'
    candidates.write_text(json.dumps([{'id_registro': 'sintetico'}]))
    digest = hashlib.sha256(candidates.read_bytes()).hexdigest()
    workflow = SimpleNamespace(root=tmp_path, paths={'candidatos': candidates},
                               identity={'candidatos_sha256': digest})
    report = SimpleNamespace(diagnostics=SimpleNamespace(parametros={}))
    # Relatório manual anterior, sem qualquer origem de busca, permanece aceito.
    verificar_proveniencia_prisma(workflow, report, {})
    search_dir = tmp_path / 'pesquisa'
    search_dir.mkdir()
    (search_dir / 'nome-arbitrario.json').write_text(json.dumps({
        'tipo': 'prisma_busca_externa', 'candidatos_sha256': digest}))
    with pytest.raises(ValueError, match='reconciliação'):
        verificar_proveniencia_prisma(workflow, report, {})
