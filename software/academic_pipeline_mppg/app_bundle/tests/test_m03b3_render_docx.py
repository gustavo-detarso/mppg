"""M03-B3 — native FGV ABNT paper DOCX, offline and real BibLaTeX."""
from pathlib import Path
import shutil
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import pytest
from docx import Document
from docx.shared import Cm, Pt

from document_model import AcademicDocument, DocumentMetadata, AbstractBlock, Section, Block, TextSpan, Citation, BibliographyInfo
from render_docx import render_docx, bib_to_reference_map
from docx_abnt_backend import citation_command, validate_command, materialize_abnt
from render_docx_fgv_paper import _parts, _text_parts
from paper_abstracts import inject_paper_abstracts_into_docx

CFG = {'instituicao': {'perfil': 'fgv'}, 'documento': {'layout':'paper_fgv','classe_latex':'fgv-paper','tipo_documento':'paper'}, 'bibliografia': {'latex_style':'abnt','latex_options':'backend=biber,style=abnt,sorting=nty,giveninits=true'}, 'docx': {'usar_pandoc':False}}
NS = {'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
BIB = r'''@misc{lei,
 author={{Brasil}}, title={Lei de exemplo}, year={1966},
 url={https://example.org/ccivil_03/lei?x=1&y=2#art1}, urldate={2026-12-05}
}
@misc{decreto,
 author={{Brasil}}, title={Decreto de exemplo}, year={1966}
}
@incollection{capitulo,
 author={Autor, Ana}, title={Capítulo de teste}, editor={Editor, Elisa}, booktitle={Obra coletiva},
 location={Brasília}, publisher={Editora Exemplo}, year={2022}, pages={12--20}, edition={2}, isbn={978-65-86289-24-4}
}
@article{naocitado,
 author={Teste, Pedro}, title={Não citado}, year={2024}, journaltitle={Revista Teste}
}
'''


def model():
    return AcademicDocument(metadata=DocumentMetadata(tipo_documento='paper', titulo='Título científico de teste', autor='Autora Teste', tipo_trabalho='Artigo científico', nota_capa='', ano='2026', professor='Professora Teste'), abstract=AbstractBlock(texto='Resumo nativo de teste.', palavras_chave=['um','dois']), sections=[Section(title='Introdução',blocks=[Block(type='paragraph',content=[TextSpan(text='Texto em negrito ',bold=True),Citation(keys=['decreto','lei'],suffix='.' )]),Block(type='paragraph',text='Conteúdo textual sem omissão.',content=[Citation(keys=['capitulo'],suffix='.')]),Block(type='paragraph',content=[TextSpan(text=r'Referência localizada \parencite[p. 12]{capitulo}.')])])],bibliography=BibliographyInfo(style='abnt',entries_used=['decreto','lei','capitulo']))


def body_text(docx):
    with ZipFile(docx) as z:
        root=ET.fromstring(z.read('word/document.xml'))
    return [''.join(t.text or '' for t in p.findall('.//w:t',NS)) for p in root.findall('.//w:body/w:p',NS)]


@pytest.mark.parametrize('mode,expected',[('parenthetical',r'\parencite{lei,decreto}'),('narrative',r'\textcite{lei} e \textcite{decreto}'),('author',r'\citeauthor{lei,decreto}'),('year',r'\citeyear{lei,decreto}')])
def test_commands(mode, expected):
    command=citation_command(Citation(mode=mode,keys=['lei','decreto'],suffix='.'))
    assert command==expected
    assert validate_command(command)==['lei','decreto']


@pytest.mark.parametrize('command',[r'\input{secret}',r'\parencite{x}\input{secret}',r'\parencite{x,,y}',r'\parencite[\input{secret}]{x}',r'\parencite[x%]{x}',r'\footcite{x}',r'\parencite{x} texto'])
def test_invalid_commands(command):
    with pytest.raises(ValueError): validate_command(command)


def test_raw_safe_locator_and_prefix_suffix():
    assert validate_command(r'\parencite[cf.][p. 12]{capitulo}')==['capitulo']
    assert _text_parts(r'Antes \parencite[p. 12]{capitulo}.')==[('Antes ',False,False,None),('',False,False,r'\parencite[p. 12]{capitulo}'),('.',False,False,None)]
    parts=_parts(Block(type='paragraph',content=[TextSpan(text='Texto '),Citation(keys=['lei'],prefix='cf. ',suffix='.')]))
    assert parts[-3:]==[('cf. ',False,False,None),('',False,False,r'\parencite{lei}'),('.',False,False,None)]


def test_legacy_text_not_lost():
    parts=_parts(Block(type='paragraph',text='Conteúdo textual legado.',content=[Citation(keys=['lei'])]))
    assert parts[0][0]=='Conteúdo textual legado. '


def test_empty_work_without_tex():
    assert materialize_abnt([],None,CFG)==({}, {})


def test_missing_bib_is_not_ignored(tmp_path):
    with pytest.raises(ValueError,match='BibTeX efetivo'):
        materialize_abnt([r'\parencite{x}'],tmp_path/'absent.bib',CFG)


def test_fields_preserved(tmp_path):
    path=tmp_path/'refs.bib';path.write_text(BIB)
    m=bib_to_reference_map(path)
    assert m['lei']['url']=='https://example.org/ccivil_03/lei?x=1&y=2#art1'
    assert m['lei']['urldate']=='2026-12-05'
    assert m['capitulo']['editor']=='Editor, Elisa'
    assert m['capitulo']['location']=='Brasília'
    assert m['capitulo']['edition']=='2'
    assert m['capitulo']['isbn']=='978-65-86289-24-4'


@pytest.fixture(scope='module')
def rendered(tmp_path_factory):
    root=tmp_path_factory.mktemp('b3_abnt');bib=root/'refs.bib';bib.write_text(BIB,encoding='utf-8'); reference=root/'reference.docx';d=Document();d.add_paragraph('MARCADOR CORPO DEMONSTRATIVO');d.add_table(rows=1,cols=1).cell(0,0).text='MARCADOR TABELA DEMONSTRATIVA';d.sections[0].header.paragraphs[0].text='MARCADOR HEADER DEMONSTRATIVO';d.sections[0].footer.paragraphs[0].text='MARCADOR FOOTER DEMONSTRATIVO';d.save(reference)
    # Real backend; on installation missing TeX is a failure, not a skip.
    m=model();before=m.model_dump_json();old=bib.read_bytes();old_template=reference.read_bytes()
    result=render_docx(m,root/'article.docx',bib,reference,CFG)
    assert m.model_dump_json()==before and bib.read_bytes()==old and reference.read_bytes()==old_template
    return result


def test_template_body_header_footer_discarded(rendered):
    d=Document(rendered);text='\n'.join(body_text(rendered))
    assert 'MARCADOR' not in text and not d.tables
    for section in d.sections:
        assert 'MARCADOR' not in '\n'.join(p.text for p in section.header.paragraphs+section.footer.paragraphs)
    assert text.count('Título científico de teste')==1
    assert '1 INTRODUÇÃO' in text


def test_abnt_real_backend_references_and_suffixes(rendered):
    text='\n'.join(body_text(rendered));fold=text.casefold()
    assert '1966a,b' in fold or ('1966a' in fold and '1966b' in fold) or '1966a, b' in fold
    assert 'conteúdo textual sem omissão.' in fold
    assert 'p. 12' in fold
    assert 'não citado' not in fold
    assert text.count('REFERÊNCIAS')==1
    for value in ('Obra coletiva','Editora Exemplo','Brasília','12–20','978-65-86289-24-4','https://example.org/ccivil_03/lei?x=1&y=2#art1','Acesso em:'):
        assert value in text,value
    with ZipFile(rendered) as z:
        rel=z.read('word/_rels/document.xml.rels').decode()
        assert 'https://example.org/ccivil_03/lei?x=1&amp;y=2#art1' in rel


def test_a4_and_no_indent_summary(rendered):
    d=Document(rendered)
    for sec in d.sections:
        assert round(sec.page_width.cm,2)==21 and round(sec.page_height.cm,2)==29.7
        assert [round(getattr(sec,k).cm,2) for k in ('top_margin','left_margin','right_margin','bottom_margin')]==[3,3,2,2]
    assert d.styles['Normal'].font.size.pt==12 and d.styles['Normal'].paragraph_format.line_spacing==1.5
    st=d.styles['MPPG Paper Abstract Body'];assert st.paragraph_format.first_line_indent==Cm(0) and st.paragraph_format.line_spacing==1
    assert d.styles['MPPG Paper Abstract Keywords'].paragraph_format.first_line_indent==Cm(0)
    assert len(d.sections)==2


def test_inline_bold_and_punctuation(rendered):
    d=Document(rendered);p=next(p for p in d.paragraphs if p.text.startswith('Texto em negrito'))
    assert p.runs[0].bold and p.text.endswith(').') and 'Texto em negrito (' in p.text


def test_sidecar_is_idempotent_with_same_styles(rendered,tmp_path):
    p=tmp_path/'sidecar.docx';shutil.copyfile(rendered,p)
    bundle={'items':{'pt-br':{'heading':'Resumo','abstract':'Resumo auditável.','keywords':['alfa'],'include_keywords':True}}}
    inject_paper_abstracts_into_docx(p,bundle,['pt-BR']);inject_paper_abstracts_into_docx(p,bundle,['pt-BR'])
    d=Document(p);text='\n'.join(body_text(p));assert text.count('Resumo auditável.')==1 and 'Resumo nativo de teste.' not in text
    assert text.index('Resumo auditável.')<text.index('1 INTRODUÇÃO')
    assert next(p for p in d.paragraphs if p.text=='Resumo auditável.').style.name=='MPPG Paper Abstract Body'


def test_missing_key_fails_before_overwriting(tmp_path):
    p=tmp_path/'old.docx';p.write_bytes(b'preservar');bib=tmp_path/'refs.bib';bib.write_text(BIB)
    m=model();m.sections[0].blocks[0].content[1].keys=['inexistente']
    with pytest.raises(ValueError,match='chaves citadas'):
        render_docx(m,p,bib,None,CFG)
    assert p.read_bytes()==b'preservar'


def test_no_scope_change_in_legacy_layout(tmp_path):
    # Generic/default layout does not require TeX and preserves its legacy route.
    m=model();p=tmp_path/'legacy.docx';render_docx(m,p,cfg={})
    assert p.is_file()
