"""Field-aware BibLaTeX serialization for newly generated bibliography entries.

Imported, already approved .bib files are not rewritten by this module.
"""
from __future__ import annotations

from datetime import date
import re
from urllib.parse import urlsplit


def text_value(value: str) -> str:
    """Preserve explicit balanced protection braces and escape plain metadata."""
    text = str(value or '').replace('\r', ' ').replace('\n', ' ').strip()
    depth = 0
    for ch in text:
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth < 0:
                raise ValueError('Chaves desbalanceadas em metadado bibliográfico.')
    if depth:
        raise ValueError('Chaves desbalanceadas em metadado bibliográfico.')
    # A metadata source is not trusted LaTeX. Preserve existing escaped special
    # characters, but do not interpret arbitrary backslash commands as code.
    escaped = {'&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_',
               '^': r'\textasciicircum{}', '~': r'\textasciitilde{}'}
    return re.sub(r'\\[&%$#_]|[\\&%$#_^~]',
                  lambda m: m.group() if len(m.group()) == 2 else
                  (r'\textbackslash{}' if m.group() == '\\' else escaped[m.group()]), text)


def field_value(name: str, value: str) -> str:
    """URL/DOI/ISBN are literal fields, not TeX prose. Do not double encode."""
    field = name.lower()
    raw = str(value or '').strip()
    if field in {'url', 'doi', 'isbn', 'issn'}:
        if re.search(r'[\\{}\x00-\x1f\x7f]', raw):
            raise ValueError(f'Campo literal inválido: {field}.')
        if field in {'url', 'doi'} and any(ch.isspace() for ch in raw):
            raise ValueError(f'Espaço em campo literal: {field}.')
        if field == 'url':
            try:
                parts = urlsplit(raw)
                valid = (parts.scheme.lower() in {'http', 'https'} and bool(parts.hostname)
                         and parts.username is None and parts.password is None)
                _ = parts.port
            except ValueError:
                valid = False
            if not valid:
                raise ValueError('URL bibliográfica inválida (esperado HTTP(S) sem credenciais).')
        return raw
    if field == 'urldate':
        if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', raw):
            raise ValueError('urldate exige data comprovada YYYY-MM-DD.')
        date.fromisoformat(raw)
        return raw
    return text_value(raw)


def format_field(name: str, value: str) -> str:
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', name):
        raise ValueError('Nome de campo bibliográfico inválido.')
    return f'{name} = {{{field_value(name, value)}}}'
