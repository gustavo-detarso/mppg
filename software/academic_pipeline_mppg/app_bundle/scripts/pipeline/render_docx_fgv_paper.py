"""DOCX do paper FGV derivado do mesmo modelo canônico (sem corpo de exemplo)."""
from __future__ import annotations

import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
import os

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Pt, RGBColor

if __package__:
    from .docx_abnt_backend import citation_command, materialize_abnt, validate_command
    from .render_org_latex import (clean_heading_title, is_ai_generated_reference_section_title,
                                   _strip_numeric_citation_markers,
                                   _is_citation_only_latex, render_latex_inlines)
else:
    from docx_abnt_backend import citation_command, materialize_abnt, validate_command
    from render_org_latex import (clean_heading_title, is_ai_generated_reference_section_title,
                                   _strip_numeric_citation_markers,
                                   _is_citation_only_latex, render_latex_inlines)

RAW_CITE = re.compile(r'\\(?:parencite|textcite|autocite|footcite|smartcite|citeauthor|citeyear|cite)\*?(?:\[[^\]]*\])*\{[^}]*\}')


def _text_parts(text, bold=False, italic=False):
    result = []
    end = 0
    for match in RAW_CITE.finditer(text):
        if match.start() > end:
            result.append((text[end:match.start()], bold, italic, None))
        command = match.group()
        validate_command(command)
        result.append(('', bold, italic, command))
        end = match.end()
    if end < len(text):
        result.append((text[end:], bold, italic, None))
    return result


def _parts(block):
    """Follow the ORG fallback contract; do not discard legacy block.text."""
    if block.type == 'quote' and block.text:
        return _text_parts(block.text)
    raw = _strip_numeric_citation_markers(block.text or '')
    rendered = render_latex_inlines(block.content).strip() if block.content else ''
    result = []
    if block.type == 'paragraph' and raw and (not rendered or _is_citation_only_latex(rendered) or len(rendered) < max(30, len(raw)//5)):
        result.extend(_text_parts(raw + (' ' if rendered else '')))
    for span in block.content:
        if span.type == 'citation':
            result.append((span.prefix, False, False, None))
            result.append(('', False, False, citation_command(span)))
            result.append((span.suffix, False, False, None))
        else:
            result.extend(_text_parts(span.text, span.bold, span.italic))
    return result


def _clear_reference(doc):
    # Reference file is a style source, not content. Reject multi-section
    # templates rather than copying section-specific body layouts accidentally.
    if len(doc.sections) != 1:
        raise ValueError('DOCX paper FGV exige referência de estilos com uma seção.')
    doc._element.body.clear_content()
    section = doc.sections[0]
    for part in (section.header, section.footer, section.first_page_header,
                 section.first_page_footer, section.even_page_header, section.even_page_footer):
        part.is_linked_to_previous = False
        element = part._element
        for child in list(element):
            element.remove(child)
        element.append(OxmlElement('w:p'))
    section.different_first_page_header_footer = False


def _styles(doc):
    for name in ('Normal', 'Title', 'Heading 1', 'Heading 2', 'Heading 3', 'Heading 4', 'Heading 5', 'Heading 6', 'List Bullet', 'List Number', 'Caption'):
        st = doc.styles[name]
        st.font.name = 'Times New Roman'
        st.font.size = Pt(12)
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.font.bold = name.startswith('Heading') or name == 'Title'
        st.font.italic = False
        pf = st.paragraph_format
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.line_spacing = 1.5
        if name.startswith('Heading'):
            pf.space_before = Pt(18)
            pf.space_after = Pt(9)
            pf.keep_with_next = True
            pf.first_line_indent = Cm(0)
    normal = doc.styles['Normal'].paragraph_format
    normal.first_line_indent = Cm(1.25)
    normal.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.keep_together = False
    normal.keep_with_next = False
    normal.widow_control = True
    for name in ('MPPG Paper Abstract Heading', 'MPPG Paper Abstract Body', 'MPPG Paper Abstract Keywords'):
        st = doc.styles[name] if name in doc.styles else doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        st.base_style = doc.styles['Normal']
        st.font.name = 'Times New Roman'
        st.font.size = Pt(12)
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.font.bold = name.endswith('Heading')
        pf = st.paragraph_format
        pf.first_line_indent = Cm(0)
        pf.left_indent = Cm(0)
        pf.right_indent = Cm(0)
        pf.line_spacing = 1
        pf.space_before = Pt(8 if name.endswith('Keywords') else 0)
        pf.space_after = Pt(6 if name.endswith('Heading') else 0)
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER if name.endswith('Heading') else WD_ALIGN_PARAGRAPH.JUSTIFY
        pf.keep_with_next = name.endswith('Heading')


def _layout(section):
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(3)
    section.left_margin = Cm(3)
    section.right_margin = Cm(2)
    section.bottom_margin = Cm(2)
    section.header_distance = Cm(1.5)
    section.footer_distance = Cm(1.5)


def _para(doc, text='', *, indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, spacing=1.5, before=0, after=0):
    p = doc.add_paragraph(text)
    f = p.paragraph_format
    f.first_line_indent = Cm(1.25 if indent else 0)
    f.left_indent = Cm(0)
    f.right_indent = Cm(0)
    f.line_spacing = spacing
    f.space_before = Pt(before)
    f.space_after = Pt(after)
    p.alignment = align
    return p


def _cover(doc, model, cfg):
    meta = model.metadata
    dc = cfg.get('documento', {})
    center = WD_ALIGN_PARAGRAPH.CENTER
    for text in (meta.instituicao, dc.get('program_name', meta.programa), dc.get('course_name') or meta.curso, meta.disciplina):
        if text:
            _para(doc, str(text), indent=False, align=center, spacing=1.15, after=6)
    p = _para(doc, meta.titulo, indent=False, align=center, before=125, after=24)
    p.runs[0].bold = True
    _para(doc, meta.autor, indent=False, align=center, after=30)
    p = _para(doc, (meta.tipo_trabalho or 'Paper acadêmico').rstrip('.') + '.' + (' ' + meta.nota_capa if meta.nota_capa else ''), indent=False, spacing=1.1, before=50, after=12)
    p.paragraph_format.left_indent = Cm(7.7)
    if meta.professor:
        p = _para(doc, 'Professor: ' + meta.professor, indent=False, spacing=1.1, after=70)
        p.paragraph_format.left_indent = Cm(7.7)
    for text in (meta.cidade, meta.ano or meta.data):
        if text:
            _para(doc, str(text), indent=False, align=center, spacing=1.15)
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    _layout(sec)
    sec.header.is_linked_to_previous = False
    h = sec.header.paragraphs[0]
    h.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    h.paragraph_format.first_line_indent = Cm(0)
    h.paragraph_format.line_spacing = 1
    fld = OxmlElement('w:fldSimple')
    fld.set(qn('w:instr'), 'PAGE')
    h._p.append(fld)
    pg = sec._sectPr.find(qn('w:pgNumType'))
    if pg is None:
        pg = OxmlElement('w:pgNumType')
        sec._sectPr.append(pg)
    pg.set(qn('w:start'), '1')


def _append_parts(p, parts, labels):
    for text, bold, italic, command in parts:
        r = p.add_run(labels[command] if command else text)
        r.bold = bold
        r.italic = italic


def _hyperlink(p, text):
    target = text
    u = urlsplit(target)
    if u.scheme not in {'http', 'https'} or not u.hostname or u.username or u.password:
        p.add_run(text)
        return
    h = OxmlElement('w:hyperlink')
    h.set(qn('r:id'), p.part.relate_to(target, RT.HYPERLINK, is_external=True))
    r = OxmlElement('w:r'); pr = OxmlElement('w:rPr'); color = OxmlElement('w:color'); color.set(qn('w:val'), '000000'); pr.append(color); r.append(pr)
    t = OxmlElement('w:t'); t.text = text; r.append(t); h.append(r); p._p.append(h)


def _reference(p, text, metadata):
    # Keep exact backend text; mark the title/container typography and make
    # verified URLs clickable, without changing the source or inventing fields.
    venue = metadata.get('journaltitle') or metadata.get('journal') or metadata.get('booktitle') or metadata.get('title') or ''
    url = metadata.get('url', '')
    if url and url not in text:
        raise ValueError('DOCX ABNT: URL da referência não foi materializada integralmente.')
    spans = []
    if venue and venue in text:
        start = text.index(venue); spans.append((start, start+len(venue), 'bold'))
    if url:
        start = text.index(url); spans.append((start, start+len(url), 'url'))
    end = 0
    for start, stop, kind in sorted(spans):
        if start < end:
            continue
        p.add_run(text[end:start])
        if kind == 'url':
            _hyperlink(p, text[start:stop])
        else:
            p.add_run(text[start:stop]).bold = True
        end = stop
    p.add_run(text[end:])


def render_fgv_abnt_docx(model, output_path, bib_path, reference_docx, cfg, *, skip_abstract, metadata):
    """FGV/ABNT paper native path. No silent fallback on unsupported content."""
    sections = [s for s in model.sections if not is_ai_generated_reference_section_title(s.title)]
    prepared = {}
    commands = []
    for s in sections:
        for b in s.blocks:
            if b.type in {'paragraph', 'quote'}:
                parts = _parts(b)
                prepared[id(b)] = parts
                commands.extend(command for _, _, _, command in parts if command)
            elif b.type in {'heading', 'numbered_list', 'bullet_list', 'table', 'figure'}:
                values = [b.title, b.text, *b.items]
                if b.table:
                    values.extend([b.table.caption, *b.table.headers, *(v for row in b.table.rows for v in row)])
                if any(RAW_CITE.search(v) for v in values):
                    raise ValueError('DOCX ABNT: citações LaTeX em blocos não estruturados.')
    labels, refs = materialize_abnt(commands, bib_path, cfg)
    if any(key not in metadata for key in refs):
        raise ValueError('DOCX ABNT: metadado bibliográfico não encontrado.')
    doc = Document(str(reference_docx)) if reference_docx and Path(reference_docx).is_file() else Document()
    _clear_reference(doc)
    _styles(doc); _layout(doc.sections[0])
    _cover(doc, model, cfg)
    if not skip_abstract and model.abstract and model.abstract.texto:
        doc.add_paragraph(model.abstract.titulo.upper(), style='MPPG Paper Abstract Heading')
        doc.add_paragraph(model.abstract.texto, style='MPPG Paper Abstract Body')
        if model.abstract.palavras_chave:
            p = doc.add_paragraph(style='MPPG Paper Abstract Keywords')
            p.add_run('Palavras-chave: ').bold = True
            p.add_run('; '.join(model.abstract.palavras_chave) + '.')
    counts = [0]*6
    def heading(title, level=1):
        level = max(1, min(int(level), 6)); counts[level-1] += 1
        for i in range(level, 6): counts[i] = 0
        title = clean_heading_title(title)
        if level == 1: title = title.upper()
        p = doc.add_heading('.'.join(str(i) for i in counts[:level]) + ' ' + title, level=level)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    def figure(path, title, before=False, after=False):
        if before: doc.add_page_break()
        pth = Path(path)
        if not pth.is_absolute(): pth = output_path.parent / pth
        if not pth.is_file(): raise ValueError(f'Figura DOCX ausente: {path}')
        p = _para(doc, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER); p.add_run().add_picture(str(pth), width=Cm(15))
        if title: _para(doc, title, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, spacing=1)
        if after: doc.add_page_break()
    for s in sections:
        heading(s.title, s.level)
        for b in s.blocks:
            if b.type in {'paragraph', 'quote'}:
                p = _para(doc, indent=b.type != 'quote', spacing=1 if b.type == 'quote' else 1.5)
                if b.type == 'quote': p.paragraph_format.left_indent = Cm(4)
                _append_parts(p, prepared[id(b)], labels)
            elif b.type == 'heading': heading(b.text or b.title, b.level)
            elif b.type in {'numbered_list','bullet_list'}:
                for item in b.items: doc.add_paragraph(item, style='List Number' if b.type == 'numbered_list' else 'List Bullet')
            elif b.type == 'table' and b.table:
                if b.table.caption: _para(doc, b.table.caption, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, spacing=1)
                rows = ([b.table.headers] if b.table.headers else []) + list(b.table.rows)
                n = max((len(row) for row in rows), default=0)
                if n:
                    table = doc.add_table(rows=len(rows), cols=n); table.style='Table Grid'
                    for i, row in enumerate(rows):
                        for j, value in enumerate(row): table.cell(i,j).text = value
            elif b.type == 'figure': figure(b.path,b.title,b.page_break_before,b.page_break_after)
            elif b.type == 'page_break': doc.add_page_break()
    if refs:
        p = doc.add_heading('REFERÊNCIAS', level=1); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        for key, text in refs.items():
            p = _para(doc, indent=False, align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1, after=6)
            p.paragraph_format.keep_together = True
            _reference(p, text, metadata[key])
    for f in model.figures:
        if f.placement == 'after_references':
            doc.add_page_break()
            heading(f.title)
            figure(f.path, '', False, False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Don't leave partial output on failure; preserve an existing output on error.
    with NamedTemporaryFile(dir=output_path.parent, suffix='.docx', delete=False) as temp:
        target = Path(temp.name)
    try:
        doc.save(str(target))
        os.replace(target, output_path)
    finally:
        target.unlink(missing_ok=True)
    return output_path
