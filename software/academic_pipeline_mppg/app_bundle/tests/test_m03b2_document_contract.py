"""M03-B2: canonical document and quality, offline."""
import pytest
from app_bundle.scripts.pipeline.document_model import AcademicDocument, DocumentMetadata, Section, Block, Citation, TextSpan
from app_bundle.scripts.pipeline.document_contract import normalize_parenthetical_citations, paper_fgv_contract_errors, enforce_existing_paper_unchanged
from app_bundle.scripts.pipeline.document_validator import validate_org_text, sanitize_document_model_technical_leaks
from app_bundle.scripts.pipeline.citation_renderer import extract_latex_cited_keys, render_latex_inlines
from app_bundle.scripts.pipeline.quality_report import build_quality_report


def doc_for(text='O efeito depende de condições institucionais.', *, mode='parenthetical', suffix='', prefix='', keys=None, title='Considerações finais', bold=False, block_text=''):
    return AcademicDocument(metadata=DocumentMetadata(titulo='Estudo'), sections=[Section(title=title, blocks=[Block(type='paragraph', text=block_text, content=[TextSpan(text=text,bold=bold), Citation(mode=mode, keys=['fonte2020'] if keys is None else keys, suffix=suffix, prefix=prefix)])])])


def test_move_period_idempotence():
    d=doc_for(); assert len(normalize_parenthetical_citations(d))==1
    spans=d.sections[0].blocks[0].content
    assert render_latex_inlines(spans).endswith(r'institucionais \parencite{fonte2020}.')
    assert normalize_parenthetical_citations(d)==[]

@pytest.mark.parametrize('text',['Efeito dependente','Segundo et al.','O estudo indica etc.','A referência é Prof.','Ver art.','O recurso é https://example.org.','O nome é J.','A sigla é INSS.','Resultado...','Lei de 2020.'])
def test_spacing(text):
    d=doc_for(text); normalize_parenthetical_citations(d); spans=d.sections[0].blocks[0].content
    assert spans[0].text==text+' ' and spans[1].suffix==''

@pytest.mark.parametrize('kw',[{'mode':'narrative'},{'mode':'author'},{'mode':'year'},{'prefix':' cf. '},{'keys':[]},{'bold':True},{'block_text':'Texto paralelo'},{'text':r'Texto com \emph{marcação}.'},{'text':'Antes @@latex:algo@@.'},{'text':'Texto correto ','suffix':'.'}])
def test_preserve(kw):
    d=doc_for(**kw);before=d.model_dump_json();assert normalize_parenthetical_citations(d)==[];assert d.model_dump_json()==before


def test_existing_fail_closed(tmp_path):
    d=doc_for();p=tmp_path/'document.json';p.write_text(d.model_dump_json());before=p.read_bytes();normalize_parenthetical_citations(d)
    with pytest.raises(RuntimeError,match='JSON original preservado'):enforce_existing_paper_unchanged(before.decode(),d)
    assert p.read_bytes()==before
    enforce_existing_paper_unchanged(d.model_dump_json(),d)

@pytest.mark.parametrize('bib,expected',[('@article{fonte2020, title={Teste}}',False),('@article{outro, title={Teste}}',True),('',True),('@article(fonte2020, title={Teste})',False),('@comment{fonte2020, title={Teste}}',True)])
def test_actual_bib(bib,expected,tmp_path):
    d=doc_for();d.bibliography.entries_used=['fonte2020'];p=tmp_path/'doc.bib';p.write_text(bib);assert bool(paper_fgv_contract_errors(d,p))==expected


def test_empty_raw_duplicates(tmp_path):
    d=doc_for(text=r'Análise \citeauthor{ausente}.',keys=[]);p=tmp_path/'doc.bib';p.write_text('@article{a, title={A}}\n@article{a, title={B}}')
    errors=paper_fgv_contract_errors(d,p);assert all(any(x in e for e in errors) for x in ['duplicadas','ausente','vazia'])

@pytest.mark.parametrize('cmd',['cite','citeauthor','citeyear','parencite','textcite','autocite','footcite','smartcite'])
def test_extract(cmd):
    text='Texto '+ '\\'+cmd+'*[p. 10]{fonte2020}'
    assert extract_latex_cited_keys(text)==['fonte2020'];assert validate_org_text(text,['fonte2020'])==[];assert any('ausentes' in e for e in validate_org_text(text,[]))

@pytest.mark.parametrize('title',['Declaração de IA','Declaração de utilização de inteligência artificial','9. Declaração de uso de IA'])
def test_exemption(title,tmp_path):
    d=doc_for(title=title,text='O Academic Pipeline MPPG auxiliou a redação.',keys=[]);d.sections[0].blocks[0].content.pop();p=tmp_path/'doc.org';p.write_text('* '+title+'\nO Academic Pipeline MPPG auxiliou a redação.\n');assert sanitize_document_model_technical_leaks(d)[1]==[]
    r=build_quality_report(d,org_path=p,bib_keys=[]);assert not any('Seção possivelmente curta' in w or 'termos técnicos proibidos' in w for w in r['warnings'])


def test_short_and_empty():
    d=doc_for(title='Discussão sobre declaração de IA');d.sections.append(Section(title='Declaração de IA'));r=build_quality_report(d,bib_keys=[])
    assert any('Seção possivelmente curta' in w for w in r['warnings']);assert any('Declaração de IA sem conteúdo' in w for w in r['warnings']);assert r['missing_in_bib']==['fonte2020']


def test_operational_markers():
    d=doc_for(text='[INSERIR DADOS] O estudo tem limitações.');before=d.model_dump_json();assert build_quality_report(d)['operational_locations']==['Considerações finais'];assert d.model_dump_json()==before
    d.sections[0].blocks[0].content[0].text='A validade externa é limitada. O corpus não é exaustivo.';assert build_quality_report(d)['operational_locations']==[]


@pytest.mark.parametrize('text,expected', [('O Academic Pipeline MPPG auxiliou a redação.', []), ('O pipeline processou os dados.', ['pipeline']), ('A democracia é importante.', []), ('A referência é <empty citation>.', ['<empty citation>'])])
def test_institution_same_detection(text, expected):
    from app_bundle.scripts.pipeline.institution_compliance import _find_technical_terms_visible
    assert _find_technical_terms_visible('* Texto\n'+text)==expected
