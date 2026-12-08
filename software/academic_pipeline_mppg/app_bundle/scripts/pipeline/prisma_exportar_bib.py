#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json, re, unicodedata
from pathlib import Path

if __package__:
    from .bibtex_fields import format_field, text_value
else:
    from bibtex_fields import format_field, text_value

TRUTHY = {"sim","s","yes","y","true","1","incluir","incluido","incluído"}

def norm(v):
    s=str(v or "").strip().lower()
    s=unicodedata.normalize("NFKD",s)
    return re.sub(r"[^a-z0-9]+","_","".join(ch for ch in s if not unicodedata.combining(ch))).strip("_")

def get(row,*names):
    d={norm(k):v for k,v in row.items()}
    for n in names:
        v=d.get(norm(n))
        if v not in (None,""): return str(v).strip()
    return ""

def dialect(path):
    sample=path.read_text(encoding="utf-8-sig",errors="ignore")[:8192]
    try: return csv.Sniffer().sniff(sample,delimiters=",;\t")
    except Exception: return csv.excel

def read_rows(path):
    with path.open("r",encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f,dialect=dialect(path)))

def included(row):
    final_columns={norm(n) for n in ("incluir_final","incluido","incluído","incluir","include_final")}
    if final_columns & {norm(k) for k in row}:
        return norm(get(row,"incluir_final","incluido","incluído","incluir","include_final")) in TRUTHY
    return norm(get(row,"decisao_titulo_resumo","decisão_título_resumo"))=="incluir" and norm(get(row,"decisao_texto_completo","decisão_texto_completo")) in {"incluir","incluido","sim"}

def year_from(row):
    y=get(row,"ano","year","publication_year","published_year","published")
    m=re.fullmatch(r"((?:1[0-9]|20)\d{2})(?:-\d{2}(?:-\d{2})?)?", y)
    return m.group(1) if m else ""

def bib_escape(s):
    return text_value(s)

def split_authors(s):
    s=str(s or "").strip()
    if not s: return ""
    if s.startswith("["):
        try:
            items=json.loads(s)
        except json.JSONDecodeError:
            items=None
        if isinstance(items,list) and all(isinstance(v,str) for v in items):
            return " and ".join(v.strip() for v in items if v.strip())
        s=s.strip("[]")
    # Preserve explicit BibLaTeX corporate-name braces. Keep the legacy
    # separator contract outside protected groups (including Portuguese "e").
    tokens=re.split(r"(\s*;\s*|\s+\band\b\s+|\s+\be\s+|\s*\|\s*)",s,flags=re.I)
    parts=[]; buf=""; depth=0
    for i, token in enumerate(tokens):
        if i%2 and depth==0:
            if buf.strip(): parts.append(buf.strip(" '\"\t\r\n"))
            buf=""
        else:
            buf+=token
            depth+=token.count("{")-token.count("}")
    if buf.strip(): parts.append(buf.strip(" '\"\t\r\n"))
    return " and ".join(parts)

def make_key(authors,year,title,used):
    base="autor"
    if authors:
        toks=re.findall(r"[A-Za-zÀ-ÿ0-9]+",re.split(r"\s+and\s+|;",authors)[0])
        if toks: base=toks[-1]
    word=""
    for tok in re.findall(r"[A-Za-zÀ-ÿ0-9]+",title):
        if len(tok)>3 and tok.lower() not in {"the","and","for","with","from","uma","para","com","dos","das","medical","study"}:
            word=tok; break
    key=norm(f"{base}{year}{word}").replace("_","") or "ref"
    original,i=key,2
    while key in used:
        key=f"{original}{i}"; i+=1
    used.add(key); return key

def choose_input(out_dir,prefix):
    a=out_dir/f"{prefix}.referencias_incluidas_seminario.csv"
    b=out_dir/f"{prefix}.triagem_humana.csv"
    if a.exists(): return a,False
    if b.exists(): return b,True
    raise FileNotFoundError(f"não encontrei {a} nem {b}")

def row_entry(row,used):
    title=get(row,"titulo","título","title","article_title","nome")
    if not title: return None
    authors=split_authors(get(row,"autores","authors","author","criadores","creators"))
    year=year_from(row)
    journal=get(row,"periodico","periódico","journal","journaltitle","venue","source","container_title","publication")
    doi=get(row,"doi"); url=get(row,"url","link","source_url","landing_page")
    abstract=get(row,"resumo","abstract","summary")
    explicit=get(row,"entry_type","entrytype","tipo_bibtex").lower()
    allowed={"article","book","incollection","inbook","report","thesis","misc","online"}
    if explicit and explicit not in allowed:
        raise ValueError("Tipo BibLaTeX explícito não reconhecido.")
    entry_type=explicit or ("article" if journal else "misc")
    fields=[("title",title)]
    if authors: fields.append(("author",authors))
    if year: fields.append(("year",year))
    if journal and entry_type=="article": fields.append(("journaltitle",journal))
    if journal and entry_type in {"incollection","inbook"} and not get(row,"booktitle","titulo_livro"):
        fields.append(("booktitle",journal))
    for field, aliases in {
        "editor":("editores","editors","editor","organizadores"),
        "booktitle":("booktitle","titulo_livro"),
        "publisher":("publisher","editora"), "location":("location","local_publicacao"),
        "edition":("edition","edicao","edição"), "volume":("volume",),
        "number":("number","numero","número","issue"),
        "pages":("pages","paginas","páginas","page"), "isbn":("isbn",),
        "issn":("issn",), "urldate":("urldate","data_acesso"),
    }.items():
        value=get(row,*aliases)
        if value:
            fields.append((field,split_authors(value) if field=="editor" else value))
    if doi: fields.append(("doi",doi))
    if url: fields.append(("url",url))
    if abstract: fields.append(("abstract",abstract))
    key=make_key(authors,year,title,used)
    body=",\n".join("  "+format_field(k,v) for k,v in fields)
    return f"@{entry_type}{{{key},\n{body}\n}}"

def export_bib(out_dir,prefix,input_csv=None,output_bib=None,filter_included=None):
    out_dir=Path(out_dir).resolve()
    if input_csv:
        input_csv=Path(input_csv).resolve()
        filter_included=False if filter_included is None else filter_included
    else:
        input_csv,inferred=choose_input(out_dir,prefix)
        filter_included=inferred if filter_included is None else filter_included
    output_bib=Path(output_bib).resolve() if output_bib else out_dir/f"{prefix}.referencias_incluidas.bib"
    rows=read_rows(input_csv)
    if filter_included: rows=[r for r in rows if included(r)]
    used=set(); entries=[]
    for r in rows:
        e=row_entry(r,used)
        if e: entries.append(e)
    if not entries: raise RuntimeError(f"nenhuma referência incluída encontrada em {input_csv}")
    output_bib.parent.mkdir(parents=True,exist_ok=True)
    output_bib.write_text("\n\n".join(entries)+"\n",encoding="utf-8")
    print(f"[OK] Entrada CSV: {input_csv}")
    print(f"[OK] Referências exportadas: {len(entries)}")
    print(f"[OK] BibLaTeX gerado: {output_bib}")
    return output_bib

def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("--out-dir",required=True); p.add_argument("--prefix",default=None)
    p.add_argument("--input",default=None); p.add_argument("--output",default=None)
    p.add_argument("--filtrar-incluidas",action="store_true")
    a=p.parse_args(argv)
    out=Path(a.out_dir)
    export_bib(out,a.prefix or out.name,a.input,a.output,True if a.filtrar_incluidas else None)
    return 0
if __name__=="__main__": raise SystemExit(main())
