"""Regressão integrada offline da redação científica."""
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch
import pytest
from academic_pipeline import scientific_workflow as w, scientific_corpus as corpus
from app_bundle.scripts.pipeline import prisma_avaliacao_reuso as av, prisma_sintese_reuso as sy
from app_bundle.scripts.pipeline import scientific_provenance as prov
from app_bundle.scripts.pipeline.document_model import AcademicDocument, DocumentMetadata
from test_m03c1_scientific_workflow import project
from test_m03c4_incremental_workflow import seed, acquire, dispatch, argv
from test_m03a22_proveniencia import PAGE, EVIDENCE, synth_result
from test_m03d1_scientific_corpus import decisions

@pytest.fixture
def prepared(project, request):
    domain = getattr(request, "param", "oceanos")
    page = {"pagina_pdf": 1, "texto": "Observação sintética sobre " + domain + " para análise científica."}
    policy={'versao':1,'modelo':'modelo-teste','limite_tokens':1000000,'limite_micro_usd':1000000,'limite_chamadas':5,'max_completion_tokens':500,'entrada_micro_usd_por_milhao':1,'saida_micro_usd_por_milhao':1}
    (project/'orcamento.json').write_text(json.dumps(policy))
    d=json.loads((project/'plano.json').read_text()); d['orcamento']='orcamento.json'; (project/'plano.json').write_text(json.dumps(d))
    from test_prisma_aquisicao_reuso import row
    seed(project, [row("mar" if domain == "oceanos" else "ceu", 99)]); x=acquire(project)
    # Avaliação e síntese anteriores são executadas pelos adaptadores locais;
    # apenas as fronteiras de extração e de API são simuladas.
    fake=Mock(); fake.with_options.return_value=fake
    def respond(**kwargs):
        data = json.loads(kwargs['messages'][1]['content'])
        if 'trechos' in data:
            body = {'observacao': 'ok', 'evidencias': [{'id_trecho': data['trechos'][0]['id_trecho'], 'categoria': 'RESULTADO', 'interpretacao': 'Relato sintético'}]}
        else:
            body = synth_result(data['dados'])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(body)))], usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10, total_tokens=20), id='ficticio')
    fake.base_url = 'https://api.openai.com/v1'
    fake.chat.completions.create.side_effect = respond
    with patch.object(w.subprocess,'run',side_effect=dispatch), patch.object(av,'extract',return_value=[page]), patch('academic_pipeline.default_runtime.make_client',return_value=(fake,'modelo-teste')):
        assert w.main(argv(project,'plano.json','avaliar','--esperados','1','--executar','--autorizar-orcamento-sha256',x.budget.sha))==0
        assert w.main(argv(project,'plano.json','sintetizar','--executar','--autorizar-orcamento-sha256',x.budget.sha))==0
    with patch.object(av,'extract',return_value=[page]):
        yield x


def approve(x):
    assert w.main(argv(x.root,'plano.json','revisar-corpus','--executar'))==0
    proposal=av.read(x.path('corpus/proposta.json'))
    d=corpus.template(proposal)
    d['decisoes'][0].update(decisao='INCLUIR',justificativa='Conferido',metadados={'titulo':'Título sintético','autores':['Autor, A.'],'ano':'2024','tipo':'article','paginas_editoriais':'SEM_FOLIO'},evidencias=[proposal['documentos'][0]['evidencias'][0]['id_evidencia']])
    f=x.root/'decisoes.json'; f.write_text(json.dumps(d))
    assert w.main(argv(x.root,'plano.json','aprovar-corpus','--decisoes',f.name,'--executar','--responsavel','Revisor','--confirmar-sha256',w.sha(x.path('corpus/proposta.json')),'--decisoes-sha256',w.sha(f)))==0
    return json.loads(x.path('corpus/corpus_aprovado.json').read_text())


def plan(x, domain='oceanos'):
    c=approve(x); item=c['incluidos'][0]
    metadata=DocumentMetadata(titulo='Estudo sintético').model_dump()
    p={'versao':1,'corpus_digest':prov.digest(c),'metadata':metadata,'usar_normas':False,'secoes':[{'id':'analise','titulo':'Análise','tipo':'analise','meta_palavras':100,'contexto':domain,'evidencias':[item['evidencias'][0]['id_evidencia']]}]}
    (x.root/'redacao.json').write_text(json.dumps(p)); return p,item['evidencias'][0]['id_evidencia']


def execute(x,p,*extra):
    return w.main(argv(x.root,'plano.json','redigir','--plano-redacao','redacao.json',*extra))


def authorized(x,p):
    return ('--executar','--responsavel','Revisor','--confirmar-sha256',prov.digest(p),'--autorizar-orcamento-sha256',x.budget.sha)


def api(key, text='Resultado sintético.'):
    fake=Mock(); fake.base_url='https://api.openai.com/v1'; fake.with_options.return_value=fake
    body={'paragrafos':[{'texto':text,'evidencias':[key]}]}
    fake.chat.completions.create.return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(body)))],usage=SimpleNamespace(prompt_tokens=10,completion_tokens=10,total_tokens=20),id='ficticio')
    return fake


@pytest.mark.parametrize('prepared,domain', [('oceanos','oceanos'), ('astronomia','astronomia')], indirect=['prepared'])
def test_redacao_generica_dois_dominios(prepared,domain):
    x=prepared; p,key=plan(x,domain); fake=api(key)
    with patch('academic_pipeline.default_runtime.make_client',return_value=(fake,'modelo-teste')):
        assert execute(x,p,*authorized(x,p))==0
    request=fake.chat.completions.create.call_args.kwargs
    assert domain in request['messages'][1]['content']
    assert key in p['secoes'][0]['evidencias']
    assert 'Observação sintética sobre ' + domain in request['messages'][1]['content']
    assert not x.path('normativo').exists()
    assert AcademicDocument.model_validate_json(x.path('redacao/documento.json').read_text()).sections[0].id=='analise'


def test_redacao_corpus_nao_aprovado_bloqueado(prepared):
    x=prepared; (x.root/'redacao.json').write_text('{}')
    with patch('academic_pipeline.default_runtime.make_client',side_effect=AssertionError('API')):
        assert execute(x,{})==2
    assert not x.path('redacao/documento.json').exists()


def test_redacao_retomada_sem_nova_chamada(prepared):
    x=prepared; p,key=plan(x); fake=api(key)
    with patch('academic_pipeline.default_runtime.make_client',return_value=(fake,'modelo-teste')):
        assert execute(x,p,*authorized(x,p))==0
        assert execute(x,p,*authorized(x,p))==0
    assert fake.chat.completions.create.call_count==1


def test_redacao_orcamento_e_autorizacao(prepared):
    x=prepared; p,key=plan(x); fake=api(key)
    with patch('academic_pipeline.default_runtime.make_client',return_value=(fake,'modelo-teste')):
        assert execute(x,p)==0
        assert execute(x,p,'--executar','--autorizar-orcamento-sha256',x.budget.sha)==2
        assert execute(x,p,'--executar','--responsavel','Revisor','--confirmar-sha256',prov.digest(p),'--autorizar-orcamento-sha256','0'*64)==2
        assert fake.chat.completions.create.call_count==0
        assert execute(x,p,*authorized(x,p))==0
    assert x.budget.status()['por_etapa']['redigir']['chamadas']==1


def test_redacao_documento_canonico(prepared):
    x=prepared; p,key=plan(x); fake=api(key)
    with patch('academic_pipeline.default_runtime.make_client',return_value=(fake,'modelo-teste')):
        assert execute(x,p,*authorized(x,p))==0
    doc=AcademicDocument.model_validate_json(x.path('redacao/documento.json').read_text())
    assert doc.bibliography.entries_used == ['mar']
    assert doc.sections[0].blocks[0].content[1].keys == doc.bibliography.entries_used
    from app_bundle.scripts.pipeline.render_docx_canonico import parse_bib_entries, cite_keys
    entries = parse_bib_entries(x.path('redacao') / doc.bibliography.bib_path)
    assert cite_keys('mar', entries) == '(Autor, 2024)'
    assert entries['mar']['title'] == 'Título sintético'
    manifest = json.loads(x.path('redacao/manifesto_minuta.json').read_text())
    assert manifest['auditoria_semantica'] == 'PENDENTE_D5'
    assert manifest['fechamento_editorial'] == 'BLOQUEADO_D6'
    assert manifest['documento_sha256'] == prov.digest(doc.model_dump(mode='json'))
    assert manifest['politica_prosa'] == 'PROSA_LITERAL_D3_V1'
    assert manifest['paragrafos'] == [{'secao_id':'analise','ordem':1,'texto_sha256':prov.digest('Resultado sintético.'),'evidencias':[key]}]
    assert set(manifest['referencias']) == {key}


@pytest.mark.parametrize('text',['Conforme Silva (2020).','Conforme [Silva, 2020].','Afirmação (Silva, s.d.).','Silva (s.d.) afirma.','Afirmação [Silva, S.D.].','Ver [12].','Conforme @fonte_externa.','doi:10.1234/exemplo', '{{fonte_desconhecida}}', r'\cite{fonte_externa}', r'\citep{fonte_externa}', r'\citet{fonte_externa}', r'\citep*[p. 12]{fonte_externa}', r'\parencite[12]{externa}', r'\textcite*{externa}', r'\citeauthor{externa}', r'\citeyear{externa}', r'\autocite{externa}', r'\footcite{externa}', r'\smartcite{externa}'])
def test_referencia_formal_nao_publicada(prepared,text):
    x=prepared; p,key=plan(x); fake=api(key,text)
    with patch('academic_pipeline.default_runtime.make_client',return_value=(fake,'modelo-teste')):
        assert execute(x,p,*authorized(x,p))==2
    assert not x.path('redacao/documento.json').exists()
    assert not x.path('redacao/manifesto_minuta.json').exists()
    assert not x.path('redacao/referencias_aprovadas.bib').exists()

@pytest.mark.parametrize('ids', [['fonte_externa'], [], ['inexistente:001']])
def test_redacao_referencia_estruturada_nao_autorizada(prepared, ids):
    x=prepared; p,key=plan(x); fake=api(key)
    fake.chat.completions.create.return_value.choices[0].message.content=json.dumps({'paragrafos':[{'texto':'Resultado.','evidencias':ids}]})
    with patch('academic_pipeline.default_runtime.make_client',return_value=(fake,'modelo-teste')):
        assert execute(x,p,*authorized(x,p))==2
    assert not x.path('redacao/documento.json').exists()

def test_redacao_recusa_localizador_fornecido_pela_ia(prepared):
    x = prepared; p, key = plan(x); fake = api(key)
    body = {'paragrafos': [{'texto': 'Resultado.', 'evidencias': [key], 'localizador': 'art. 99'}]}
    fake.chat.completions.create.return_value.choices[0].message.content = json.dumps(body)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(fake, 'modelo-teste')):
        assert execute(x, p, *authorized(x, p)) == 2
    for name in ('documento.json', 'manifesto_minuta.json', 'referencias_aprovadas.bib'):
        assert not x.path('redacao/' + name).exists()


def test_redacao_minuta_atribuicao_livre_pendente(prepared):
    x=prepared; p,key=plan(x); fake=api(key, 'A teoria de Silva explica o fenômeno.')
    with patch('academic_pipeline.default_runtime.make_client',return_value=(fake,'modelo-teste')):
        assert execute(x,p,*authorized(x,p))==0
    doc=AcademicDocument.model_validate_json(x.path('redacao/documento.json').read_text())
    assert 'Silva' not in doc.bibliography.entries_used
    assert 'Silva' in doc.sections[0].blocks[0].content[0].text
    from academic_pipeline.document_orchestration import load_existing_document_json_impl
    loaded = load_existing_document_json_impl({'AcademicDocument': AcademicDocument}, x.path('redacao/documento.json'))
    assert any('MINUTA_NAO_AUDITADA' in warning for warning in loaded.diagnostics.warnings)
    assert 'promover' not in w.STAGES and 'publicar' not in w.STAGES
    assert json.loads(x.path('redacao/manifesto_minuta.json').read_text())['fechamento_editorial']=='BLOQUEADO_D6'


def test_falha_ambigua_bloqueia_repeticao(prepared):
    x=prepared; p,key=plan(x); fake=api(key)
    fake.chat.completions.create.side_effect=RuntimeError('falha simulada de transporte')
    with patch('academic_pipeline.default_runtime.make_client',return_value=(fake,'modelo-teste')):
        with pytest.raises(RuntimeError): execute(x,p,*authorized(x,p))
        assert execute(x,p,*authorized(x,p))==2
    assert fake.chat.completions.create.call_count==1
    assert not x.path('redacao/documento.json').exists()


def test_redacao_com_norma_autorizada(prepared):
    from test_m03d2_normative import inputs, decisions, dump
    from academic_pipeline import scientific_normative as normative
    x = prepared
    manifest = inputs(x.root)
    assert w.main(argv(x.root, 'plano.json', 'adquirir-normas', '--manifesto-normativo', manifest.name, '--executar', '--confirmar-sha256', w.sha(manifest), '--responsavel', 'Revisor')) == 0
    _, digest, _, choices = decisions(x)
    decision_file = dump(x.root / 'decisoes_normas.json', choices)
    assert w.main(argv(x.root, 'plano.json', 'aprovar-normas', '--decisoes', decision_file.name, '--executar', '--confirmar-sha256', digest, '--decisoes-sha256', w.sha(decision_file), '--responsavel', 'Revisor')) == 0
    p, key = plan(x)
    p['usar_normas'] = True
    p['secoes'][0]['evidencias'].append('lei1:001')
    (x.root / 'redacao.json').write_text(json.dumps(p))
    client = api(key)
    body = json.loads(client.chat.completions.create.return_value.choices[0].message.content)
    body['paragrafos'][0]['evidencias'].append('lei1:001')
    client.chat.completions.create.return_value.choices[0].message.content = json.dumps(body)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(client, 'modelo-teste')):
        assert execute(x, p, *authorized(x, p)) == 0
    doc = AcademicDocument.model_validate_json(x.path('redacao/documento.json').read_text())
    assert set(doc.bibliography.entries_used) == {'mar', 'lei1'}
    from app_bundle.scripts.pipeline.render_docx_canonico import parse_bib_entries, cite_keys
    entries = parse_bib_entries(x.path('redacao') / doc.bibliography.bib_path)
    assert entries['lei1']['title'] == 'Lei exemplo'
    assert entries['lei1']['author'] == 'Autoridade de exemplo'
    # Tanto o BibTeX quanto os renderizadores devem preservar a identidade institucional.
    assert 'author = {{Autoridade de exemplo}}' in (x.path('redacao') / doc.bibliography.bib_path).read_text()
    assert cite_keys('lei1', entries) == '(Autoridade de exemplo, s.d.)'
    from app_bundle.scripts.pipeline.citation_renderer import render_latex_inlines
    assert r'\parencite{lei1}' in render_latex_inlines(doc.sections[0].blocks[0].content)
    citation = next(i for i in doc.sections[0].blocks[0].content if i.type == 'citation' and i.keys == ['lei1'])
    assert citation.suffix == ' — art. 1º'
    approved = json.loads(x.path('normativo/corpus_normativo_aprovado.json').read_text())
    assert citation.suffix.endswith(approved['incluidos'][0]['recortes'][0]['dispositivo'])
    from app_bundle.scripts.pipeline.render_docx_fgv_paper import _parts
    parts = _parts(doc.sections[0].blocks[0])
    assert any(part[0] == ' — art. 1º' for part in parts)
    assert any(part[3] and 'lei1' in part[3] for part in parts)
    # Renderização real do modelo produzido pelo fluxo, sem simular renderizadores.
    from app_bundle.scripts.pipeline.render_docx import render_docx
    from docx import Document
    bib = x.path('redacao') / doc.bibliography.bib_path
    output = x.root / 'norma_generico.docx'
    render_docx(doc, output, bib, cfg={})
    paragraphs = [p.text for p in Document(output).paragraphs]
    assert any('(Autoridade de exemplo, s.d.) — art. 1º' in p for p in paragraphs), paragraphs
    assert not any('(de exemplo, s.d.)' in p for p in paragraphs)
    assert any('Autoridade de exemplo.' in p and 'Lei exemplo' in p for p in paragraphs), paragraphs
    # FGV ABNT uses the actual local Biber/LaTeX backend, not the approximation.
    from app_bundle.scripts.pipeline.render_docx_fgv_paper import render_fgv_abnt_docx
    from app_bundle.scripts.pipeline.render_docx import bib_to_reference_map
    cfg = {'instituicao': {'perfil': 'fgv'}, 'documento': {'layout':'paper_fgv','classe_latex':'fgv-paper','tipo_documento':'paper'}, 'bibliografia': {'latex_style':'abnt','latex_options':'backend=biber,style=abnt,sorting=nty,giveninits=true'}}
    output = x.root / 'norma_fgv.docx'
    render_fgv_abnt_docx(doc, output, bib, None, cfg, skip_abstract=True, metadata=bib_to_reference_map(bib))
    paragraphs = [p.text for p in Document(output).paragraphs]
    assert any('autoridade de exemplo' in p.casefold() and '— art. 1º' in p for p in paragraphs), paragraphs
    assert not any('(de exemplo,' in p.casefold() for p in paragraphs)
    assert any('autoridade de exemplo' in p.casefold() and 'lei exemplo' in p.casefold() for p in paragraphs), paragraphs
    assert cite_keys('mar', entries) == '(Autor, 2024)'
    packet = json.loads(client.chat.completions.create.call_args.kwargs['messages'][1]['content'])
    assert any('evidencia_normativa' in item for item in packet['evidencias'])


def test_redacao_secao_vazia(prepared):
    x = prepared; p, key = plan(x); fake = api(key)
    body = json.loads(fake.chat.completions.create.return_value.choices[0].message.content)
    body['paragrafos'] = []
    fake.chat.completions.create.return_value.choices[0].message.content = json.dumps(body)
    with patch('academic_pipeline.default_runtime.make_client', return_value=(fake, 'modelo-teste')):
        assert execute(x, p, *authorized(x, p)) == 2
    assert not x.path('redacao/documento.json').exists()


def test_redacao_retomada_parcial_multissecao(prepared):
    x = prepared; p, key = plan(x)
    second = dict(p['secoes'][0], id='sintese', titulo='Síntese')
    p['secoes'].append(second)
    (x.root / 'redacao.json').write_text(json.dumps(p))
    fake = api(key)
    response = fake.chat.completions.create.return_value
    first_body = json.loads(response.choices[0].message.content)
    second_body = {'paragrafos': []}
    def reply(body):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(body)))], usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10, total_tokens=20), id='ficticio')
    fake.chat.completions.create.side_effect = [reply(first_body), reply(second_body)]
    with patch('academic_pipeline.default_runtime.make_client', return_value=(fake, 'modelo-teste')):
        assert execute(x, p, *authorized(x, p)) == 2
        assert not x.path('redacao/documento.json').exists()
        assert execute(x, p, *authorized(x, p)) == 2
        assert fake.chat.completions.create.call_count == 2
        store = prov.CheckpointStore(x.checkpoint_for('redigir'))
        pending = [f for f in store.root.glob('*.json') if json.loads(f.read_text()).get('body', {}).get('status') == 'pending']
        assert len(pending) == 1
        store.abandon_pending(pending[0].stem, 'Resposta vazia conferida pelo responsável')
        second_body['paragrafos'] = first_body['paragrafos']
        fake.chat.completions.create.side_effect = [reply(second_body)]
        assert execute(x, p, *authorized(x, p)) == 0
    assert fake.chat.completions.create.call_count == 3
    doc = AcademicDocument.model_validate_json(x.path('redacao/documento.json').read_text())
    assert [section.id for section in doc.sections] == ['analise', 'sintese']


def test_redacao_compatibilidade_snapshot(tmp_path):
    """As interfaces comuns existentes continuam aceitando documentos locais."""
    from academic_pipeline.document_orchestration import load_existing_document_json_impl
    from app_bundle.scripts.pipeline.institution_layouts import resolve_layout_spec
    document = AcademicDocument(metadata={'titulo': 'Dissertação sintética'}, sections=[
        {'id': 'capitulo', 'title': 'Capítulo', 'blocks': [
            {'type': 'paragraph', 'content': [{'type': 'text', 'text': 'Texto local.'}]}]}])
    path = tmp_path / 'document.json'
    path.write_text(document.model_dump_json(), encoding='utf-8')
    loaded = load_existing_document_json_impl({'AcademicDocument': AcademicDocument}, path)
    assert loaded.sections[0].blocks[0].content[0].text == 'Texto local.'
    spec = resolve_layout_spec({'instituicao': {'perfil': 'fgv'}, 'documento': {
        'tipo_documento': 'dissertação', 'layout': 'custom', 'template_org': 'modelo.org'}})
    assert (spec.genero_academico, spec.classe_latex, spec.template) == ('dissertacao', 'fgv-dissertacao', 'modelo.org')


@pytest.mark.parametrize('text', [
    r'\input{externo}', r'\csname citep\endcsname{externa}',
    r'\nocite{*}', r'\bibliography{externa}', r'\write18{teste}',
    'Texto % comentário', 'Texto # comando', 'Texto $ matemática',
    'Texto & alinhamento', 'Texto ^ expansão', 'Texto ~ espaço', 'Texto _ marcação',
    'Texto *ênfase*', 'Texto /itálico/', 'Texto <tag>', 'Texto {fonte}',
    'Autor ［Silva, n.d.］', 'Autor （Silva, 1870）', 'Autor 〔Silva, no date〕',
    'Autor [Silva, forthcoming]', 'Autor (Silva, n.d.)', 'Autor (Silva, 1500)',
    'Texto\n#+include: segredo', 'Texto\u202e invertido', 'Texto\u200b oculto',
    'Texto www.exemplo.org', 'Texto DOI: 10.1234', '- lista', '1. lista', ':PROPERTIES:', 'Texto²', 'Texto①',
])
def test_redacao_gramatica_literal_bloqueia_sintaxe(prepared, text):
    x=prepared; p,key=plan(x); fake=api(key,text)
    with patch('academic_pipeline.default_runtime.make_client',return_value=(fake,'modelo-teste')):
        assert execute(x,p,*authorized(x,p))==2
    for artifact in ('documento.json','manifesto_minuta.json','referencias_aprovadas.bib'):
        assert not x.path('redacao/'+artifact).exists()


@pytest.mark.parametrize('text', [
    'Em 1870, a taxa foi de 12,5 por cento — resultado preliminar.',
    'A análise de saúde pública descreve desigualdades socioeconômicas.',
    '“Observação” em português, español e français.',
])
def test_redacao_gramatica_literal_preserva_prosa(prepared, text):
    x=prepared; p,key=plan(x); fake=api(key,text)
    with patch('academic_pipeline.default_runtime.make_client',return_value=(fake,'modelo-teste')):
        assert execute(x,p,*authorized(x,p))==0
    doc=AcademicDocument.model_validate_json(x.path('redacao/documento.json').read_text())
    from app_bundle.scripts.pipeline.citation_renderer import render_latex_inlines
    inline=doc.sections[0].blocks[0].content
    assert inline[0].text==text
    assert render_latex_inlines(inline)==text+r' \parencite{mar}'


@pytest.mark.parametrize('name,label', [
    ('{Organização Mundial da Saúde}', 'Organização Mundial da Saúde'),
    ('{Research and Development Council}', 'Research and Development Council'),
    ('{Conselho, Câmara Técnica}', 'Conselho, Câmara Técnica'),
    ('Maria de Souza', 'de Souza'),
    ('Silva, João', 'Silva'),
])
def test_redacao_autoria_bibliografica_generica(tmp_path, name, label):
    from app_bundle.scripts.pipeline.render_docx_canonico import parse_bib_entries, cite_keys
    from app_bundle.scripts.pipeline.render_docx import bib_to_reference_map, citation_text
    from app_bundle.scripts.pipeline.document_model import Citation
    bib = tmp_path / 'names.bib'
    bib.write_text('@misc{ref, author={' + name + '}, title={Documento}, year={2024}}', encoding='utf-8')
    assert cite_keys('ref', parse_bib_entries(bib)) == f'({label}, 2024)'
    assert citation_text(Citation(keys=['ref']), bib_to_reference_map(bib)) == f'({label}, 2024)'


def test_redacao_autoria_mista_sem_dividir_instituicao(tmp_path):
    from app_bundle.scripts.pipeline.render_docx_canonico import parse_bib_entries, cite_keys, authors_abnt
    bib = tmp_path / 'mixed.bib'
    bib.write_text('@misc{mixed, author={{Research and Development Council} and Silva, João}, title={Documento}, year={2024}}', encoding='utf-8')
    entry = parse_bib_entries(bib)['mixed']
    assert cite_keys('mixed', {'mixed': entry}) == '(Research and Development Council; Silva, 2024)'
    assert authors_abnt(entry) == 'RESEARCH AND DEVELOPMENT COUNCIL; SILVA, João'
