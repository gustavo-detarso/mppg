"""Opt-in strict preservation of a pipeline-controlled BibLaTeX header (AC-RSL-118)."""
from pathlib import Path
import re
import hashlib

PACKAGE = re.compile(r'^\s*\\usepackage\[([^\]\n]*)\]\{biblatex\}\s*$',re.M)
ANY_PACKAGE = re.compile(r'\\(?:usepackage|RequirePackage)\s*(?:\[[^\]]*\])?\s*\{[^}]*\bbiblatex\b[^}]*\}')

def need(ok, message):
    if not ok: raise ValueError(message)

def options(text):
    pairs=[x.strip().split('=',1) for x in text.split(',')]
    need(all(len(x)==2 and all(x) for x in pairs),'Opções BibLaTeX inválidas')
    result=dict(pairs);need(len(result)==len(pairs),'Opções BibLaTeX duplicadas');return result

def header(org_text,style):
    need(style=='abnt','Estilo estrito não suportado')
    pre=org_text.split('\n* ',1)[0]
    lines='\n'.join(re.sub(r'^#\+LATEX_HEADER:\s*','',x,flags=re.I) for x in pre.splitlines() if re.match(r'^#\+LATEX_HEADER:',x,re.I))
    matches=list(PACKAGE.finditer(lines));need(len(matches)==len(ANY_PACKAGE.findall(lines))==1,'ORG: cabeçalho BibLaTeX ausente ou duplicado')
    declared=options(matches[0].group(1));need(declared.get('style')==style and declared.get('backend')=='biber' and not ({'citestyle','bibstyle'} & declared.keys()),'ORG: estilo bibliográfico divergente')
    return declared

def reconcile(org_text,tex_text,style,*,restore=False):
    declared=header(org_text,style)
    pre,sep,body=tex_text.partition(r'\begin{document}');need(bool(sep),'TEX: documento incompleto')
    matches=list(PACKAGE.finditer(pre));need(len(matches)==len(ANY_PACKAGE.findall(pre))==1,'TEX: cabeçalho BibLaTeX ausente ou duplicado')
    m=matches[0];actual=options(m.group(1));missing=actual=={k:v for k,v in declared.items() if k!='style'}
    if restore and missing:
        pre=pre[:m.start()]+r'\usepackage['+','.join(k+'='+v for k,v in declared.items())+']{biblatex}\n'+pre[m.end():]
        actual=declared.copy()
    need(actual==declared,'TEX: opções BibLaTeX divergentes; correção automática recusada')
    need(not re.search(r'\\(?:ExecuteBibliographyOptions|PassOptionsToPackage)\s*\{[^}]*\b(?:style|citestyle|bibstyle)\s*=',pre+body),'Sobrescrita bibliográfica não autorizada')
    return pre+sep+body,{'estilo':style,'org':declared,'tex':actual,'restaurado':bool(restore and missing)}

def audit_final(org,tex,pdf,expected_citations):
    """Verify the rendered synthetic acceptance fixture; not general ABNT certification."""
    from pypdf import PdfReader
    _,proof=reconcile(Path(org).read_text(),Path(tex).read_text(),'abnt')
    pages=PdfReader(pdf,strict=True).pages
    text=' '.join(' '.join(p.extract_text() or '' for p in pages).split())
    body=re.split(r'\bRefer[êe]ncias\b',text,flags=re.I)[0]
    need(len(body)<len(text),'PDF: seção de referências não localizada')
    need(bool(expected_citations) and all(re.search(p,body,re.I) for p in expected_citations),'PDF: citações autor-data esperadas não encontradas no corpo')
    need(not re.search(r'\[\s*\d+(?:\s*[,;–-]\s*\d+)*\s*\]',body),'PDF: citação numérica encontrada')
    return {**proof,'estado':'PASS_AUTOR_DATA_FIXTURE','paginas':len(pages),'pdf_sha256':hashlib.sha256(Path(pdf).read_bytes()).hexdigest(),'padroes_conferidos':len(expected_citations),'escopo':'Fixture sintética; não certifica todas as normas ABNT ou DOCX'}
