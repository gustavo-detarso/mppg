"""Contratos determinísticos para paper_fgv, sem chamadas de IA.

Normalização conservadora antes da persistência do documento canônico.
A renderização de documentos existentes não autoriza alteração textual.
"""
from __future__ import annotations

import re
from pathlib import Path

if __package__:
    from .document_model import AcademicDocument, Citation, TextSpan
    from .document_validator import validate_document_model, visible_text_from_document_model
    from .citation_renderer import extract_latex_cited_keys
else:
    from document_model import AcademicDocument, Citation, TextSpan
    from document_validator import validate_document_model, visible_text_from_document_model
    from citation_renderer import extract_latex_cited_keys

# Somente ponto final precedido por palavra longa, sem abreviatura conhecida.
# Não tentar decidir abreviaturas, iniciais, números, reticências ou pontuação composta.
_ABBREVIATIONS = {"etc", "ibid", "idem", "apud", "conf", "aprox", "coord", "org", "ed", "vol", "trad", "fig", "cap", "art", "inc", "par", "prof", "profa", "dr", "dra", "depto", "exmo", "exma", "pág", "págs", "resp", "ref", "obs", "proc", "jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"}


def normalize_parenthetical_citations(doc: AcademicDocument) -> list[str]:
    """Altera somente fronteiras inequívocas em parágrafos estruturados.

    Ponto final imediatamente antes de uma citação terminal sem prefixo/sufixo
    passa para o sufixo. Não tocar texto paralelo (block.text), citações
    narrativas, citações vazias, marcação literal LaTeX ou abreviaturas.
    Idempotente; caminhos das mudanças retornados para diagnóstico.
    """
    changed = []
    for si, section in enumerate(doc.sections):
        for bi, block in enumerate(section.blocks):
            if block.type != "paragraph" or block.text.strip():
                continue
            spans = block.content
            for i in range(1, len(spans)):
                prev, cite = spans[i-1], spans[i]
                if not isinstance(prev, TextSpan) or not isinstance(cite, Citation):
                    continue
                if cite.mode != "parenthetical" or not cite.keys or cite.prefix:
                    continue
                old = prev.text
                if not old or not old.strip() or prev.bold or prev.italic or "\\" in old or "@@" in old:
                    continue
                if i == len(spans)-1 and not cite.suffix:
                    match = re.search(r"([^\W\d_]{4,})\.$", old.rstrip(), re.UNICODE)
                    if match and match[1].lower() not in _ABBREVIATIONS and not match[1].isupper():
                        # Evitar domínio/URL, ponto de abreviatura composta ou código.
                        token = old.rstrip().split()[-1]
                        if "." not in token[:-1] and "/" not in token and ":" not in token:
                            prev.text = old.rstrip()[:-1] + " "
                            cite.suffix = "."
                if prev.text == old and not old[-1].isspace() and (old[-1].isalnum() or old[-1] in ".,;:!?)]”»"):
                    prev.text += " "
                if prev.text != old:
                    changed.append(f"sections[{si}].blocks[{bi}].content[{i}]")
    return changed


def paper_fgv_contract_errors(doc: AcademicDocument, bib_path: Path) -> list[str]:
    """Conferir chaves contra o arquivo efetivo, não apenas entries_used.

    O leitor reconhece cabeçalhos de entradas BibTeX usuais delimitadas por
    chaves ou parênteses. Não certifica metadados nem suporte semântico.
    """
    keys = []
    if bib_path.is_file():
        # Chaves no início de entradas; ignorar comentário/string/preamble.
        text = bib_path.read_text(encoding="utf-8-sig")
        keys = [m[2] for m in re.finditer(r"(?im)^\s*@([a-z]+)\s*[({]\s*([^\s,={}()]+)\s*,", text)
                if m[1].lower() not in {"comment", "string", "preamble"}]
    errors = validate_document_model(doc, keys)
    if len(keys) != len(set(keys)):
        errors.append("Bibliografia contém chaves duplicadas.")
    missing = sorted(set(extract_latex_cited_keys(visible_text_from_document_model(doc))) - set(keys))
    if missing:
        errors.append("Citações LaTeX ausentes no .bib: " + ", ".join(missing))
    for si, section in enumerate(doc.sections):
        for bi, block in enumerate(section.blocks):
            for ii, span in enumerate(block.content):
                if isinstance(span, Citation) and not span.keys:
                    errors.append(f"Citação estruturada vazia: sections[{si}].blocks[{bi}].content[{ii}]")
    return errors


def enforce_existing_paper_unchanged(before: str, doc: AcademicDocument) -> None:
    """Recusar saneamento silencioso no paper existente, sem tocar seu JSON."""
    if before != doc.model_dump_json():
        raise RuntimeError("paper_fgv existente exige revisão do documento canônico antes da renderização; JSON original preservado. Não aplicar saneamento silencioso.")
