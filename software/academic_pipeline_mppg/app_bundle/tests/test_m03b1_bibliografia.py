"""Regressões do motor bibliográfico M03-B1; sem rede e sem IA real."""
from pathlib import Path
import csv
import shutil
import subprocess

import pytest

from app_bundle.scripts.pipeline import bibliography_manager as bm
from app_bundle.scripts.pipeline import prisma_exportar_bib as pe
from app_bundle.scripts.pipeline.bibtex_fields import field_value, text_value

URL = 'https://www.planalto.gov.br/ccivil_03/leis/l5172compilado.htm?a=1&b=dois%20#sec_1'
DOI = '10.1000/a_b'


@pytest.mark.parametrize('field,value', [('url',URL),('doi',DOI),('isbn','978-65-86289-24-4'),('issn','2595-6280')])
def test_campos_literais(field,value):
    assert field_value(field,value)==value


@pytest.mark.parametrize('url',['file:///etc/passwd','javascript:alert(1)','https://user:secret@example.org/a','https:///a',r'https://example.org/a\_b','https://example.org/a b','https://example.org/{a}','https://example.org:99999/a','https://example.org/a\nB'])
def test_url_invalida(url):
    with pytest.raises(ValueError): field_value('url',url)


@pytest.mark.parametrize('value',['2026-02-30','2026-1-01','hoje','2026-12','2026-13-01'])
def test_data_acesso_invalida(value):
    with pytest.raises(ValueError): field_value('urldate',value)


def test_data_acesso_explicita():
    assert field_value('urldate','2024-02-29')=='2024-02-29'


def test_texto_e_chaves_corporativas():
    assert text_value('{Brasil} & 50%')==r'{Brasil} \& 50\%'
    assert text_value(r'A\&B')==r'A\&B'
    assert text_value(r'\input{arquivo}').startswith(r'\textbackslash{}input')


@pytest.mark.parametrize('value',['a} b','a{ b'])
def test_texto_desbalanceado(value):
    with pytest.raises(ValueError): text_value(value)


def test_manager_campos_literais_e_capitulo():
    meta=bm.BibMetadata(entry_type='incollection',title='Tributos & economia',authors=['{Brasil}'],editors=['Maria Silva'],year='1966',booktitle='Livro',pages='181--198',isbn='978-65-86289-24-4',url=URL,doi=DOI,urldate='2026-12-05',edition='2')
    e=bm.render_bib_entry('brasil1966',meta)
    for field,value in [('url',URL),('doi',DOI),('author','{Brasil}'),('editor','Maria Silva'),('pages','181--198'),('urldate','2026-12-05'),('edition','2')]:
        assert bm.extract_field(e,field)==value
    assert r'title = {Tributos \& economia}' in e
    assert 'year = {1966}' in e


def test_data_acesso_ausente_nao_inventada():
    assert 'urldate' not in bm.render_bib_entry('a',bm.BibMetadata(title='A',url=URL))
    assert 'urldate' not in pe.row_entry({'title':'A','url':URL},set())


def test_crossref_sem_ano_e_autor_institucional():
    meta=bm.crossref_item_to_meta({'title':['Documento'],'author':[{'name':'Brasil'}]})
    assert meta.year is None
    assert meta.authors==['{Brasil}']


@pytest.mark.parametrize('row,expected',[({'title':'Reforma de 2023','doi':'10.1000/2024'},''),({'year':'2024'},'2024'),({'published':'2024-03-12'},'2024'),({'year':'s.d.'},''),({'year':'2024a'},'')])
def test_ano_apenas_do_campo(row,expected):
    assert pe.year_from(row)==expected


@pytest.mark.parametrize('final,expected',[('PENDENTE',False),('EXCLUIR',False),('NAO',False),('INCLUIR',True),('SIM',True),('',False)])
def test_decisao_final_prevalece(final,expected):
    assert pe.included({'incluir_final':final,'decisao_titulo_resumo':'INCLUIR','decisao_texto_completo':'INCLUIR'}) is expected


def test_decisao_legada_sem_coluna_final():
    assert pe.included({'decisao_titulo_resumo':'INCLUIR','decisao_texto_completo':'INCLUIR'})


def test_csv_autores_protegidos():
    assert pe.split_authors('{Instituto de Pesquisa e Estatística}; Maria Silva')=='{Instituto de Pesquisa e Estatística} and Maria Silva'
    assert pe.split_authors('["Silva, Maria", "{Brasil}"]')=='Silva, Maria and {Brasil}'


def test_exportador_metadados_capitulo():
    e=pe.row_entry({'title':'Capítulo','entry_type':'incollection','authors':'Maria Silva','editores':'João Silva','booktitle':'Livro','editora':'Editora','local_publicacao':'Rio de Janeiro','pages':'181--198','year':'2022','url':URL,'doi':DOI,'data_acesso':'2026-12-05','isbn':'978-65-86289-24-4'},set())
    assert e.startswith('@incollection{')
    for field,value in [('url',URL),('doi',DOI),('booktitle','Livro'),('editor','João Silva'),('publisher','Editora'),('location','Rio de Janeiro'),('pages','181--198'),('isbn','978-65-86289-24-4'),('urldate','2026-12-05')]:
        assert bm.extract_field(e,field)==value


def test_exportacao_csv_filtrada(tmp_path):
    p=tmp_path/'dados.csv'
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['title','url','incluir_final','decisao_titulo_resumo','decisao_texto_completo']);w.writeheader()
        for title,decision in [('Aceito','INCLUIR'),('Pendente','PENDENTE')]:
            w.writerow(dict(title=title,url=URL,incluir_final=decision,decisao_titulo_resumo='INCLUIR',decisao_texto_completo='INCLUIR'))
    bib=pe.export_bib(tmp_path,'teste',input_csv=p,filter_included=True)
    assert 'Aceito' in bib.read_text() and 'Pendente' not in bib.read_text()
    assert URL in bib.read_text()


def test_desambiguacao_abnt_biber(tmp_path):
    # Biber decides the suffix from the bibliography, not from fabricated years.
    # Required in the Debian installation (the M01 already used these tools).
    for cmd in ('pdflatex','biber','pdftotext','kpsewhich'):
        assert shutil.which(cmd), f'Recurso de regressão ausente: {cmd}'
    assert subprocess.run(['kpsewhich','abnt.bbx'],capture_output=True).returncode==0
    entries=[bm.render_bib_entry('brasil_ctn',bm.BibMetadata(entry_type='misc',title='Lei tributária',authors=['{Brasil}'],year='1966',url=URL)),pe.row_entry({'entry_type':'misc','title':'Decreto tributário','authors':'{Brasil}','year':'1966','url':URL},set())]
    key=bm.bib_entry_key(entries[1]); assert key
    (tmp_path/'refs.bib').write_text('\n\n'.join(entries),encoding='utf-8')
    (tmp_path/'main.tex').write_text(r'''\documentclass{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[brazil]{babel}
\usepackage[backend=biber,style=abnt,sorting=nty,giveninits=true]{biblatex}
\usepackage{hyperref}
\addbibresource{refs.bib}
\begin{document}
\parencite{brasil_ctn}; \parencite{'''+key+r'''}.
\printbibliography
\end{document}
''',encoding='utf-8')
    for args in (['pdflatex','-interaction=nonstopmode','-halt-on-error','main.tex'],['biber','main'],['pdflatex','-interaction=nonstopmode','-halt-on-error','main.tex'],['pdflatex','-interaction=nonstopmode','-halt-on-error','main.tex']):
        result=subprocess.run(args,cwd=tmp_path,capture_output=True,text=True,timeout=90)
        assert result.returncode==0,result.stdout[-4000:]+result.stderr[-2000:]
    bbl=(tmp_path/'main.bbl').read_text()
    assert r'\field{extradate}{1}' in bbl and r'\field{extradate}{2}' in bbl
    pdftext=subprocess.check_output(['pdftotext',str(tmp_path/'main.pdf'),'-'],text=True)
    assert '1966a' in pdftext and '1966b' in pdftext
    assert entries[0].count('year = {1966}')==1 and entries[1].count('year = {1966}')==1
    # Inspect actual PDF link annotation, not merely the .bib.
    from pypdf import PdfReader
    uris=[]
    for page in PdfReader(tmp_path/'main.pdf').pages:
        for ref in page.get('/Annots', []):
            action=ref.get_object().get('/A', {})
            if action.get('/URI'):
                uris.append(str(action['/URI']))
    assert URL in uris,uris
