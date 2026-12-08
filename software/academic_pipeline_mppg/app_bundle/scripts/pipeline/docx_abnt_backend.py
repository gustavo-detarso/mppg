"""Materialização offline de citações/referências ABNT pelo BibLaTeX/Biber.

Usa um documento auxiliar de texto, não o PDF acadêmico como fonte. As chaves
são verificadas e o .bib permanece intacto. A tipografia do DOCX é independente.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

if __package__:
    from .render_org_latex import biblatex_options_for_style
else:
    from render_org_latex import biblatex_options_for_style

KEY = re.compile(r'[A-Za-z0-9_.:-]+\Z')
COMMAND = re.compile(r'\\(?:parencite|textcite|citeauthor|citeyear|cite)\*?(?:\[[^\[\]\\{}%#$&~^\r\n]*\]){0,2}\{([A-Za-z0-9_.:,-]+)\}')


def citation_command(item):
    keys = list(item.keys)
    if not keys or any(not KEY.fullmatch(key) for key in keys):
        raise ValueError('Chave bibliográfica inválida no DOCX ABNT.')
    joined = ','.join(keys)
    if item.mode == 'narrative':
        commands = [r'\textcite{' + key + '}' for key in keys]
        return ', '.join(commands[:-1]) + ' e ' + commands[-1] if len(commands) > 1 else commands[0]
    return '\\' + {'parenthetical': 'parencite', 'author': 'citeauthor', 'year': 'citeyear'}[item.mode] + '{' + joined + '}'


def validate_command(command):
    rest = COMMAND.sub('', command)
    if not COMMAND.search(command) or not re.fullmatch(r'(?:, )*(?: e )?', rest):
        raise ValueError('Comando de citação não suportado pelo DOCX ABNT.')
    keys = [key for match in COMMAND.finditer(command) for key in match.group(1).split(',')]
    if not keys or any(not KEY.fullmatch(key) for key in keys):
        raise ValueError('Chave bibliográfica inválida no DOCX ABNT.')
    return keys


def _norm(text):
    return ' '.join(text.replace('\u00ad', '').split())


def materialize_abnt(commands, bib_path, cfg):
    """Return (command -> label, ordered key -> reference). Fail closed.

    Uses the effective ABNT options and the same local TeX implementation as
    the paper. No network, no API. Requires local lualatex, biber, pdftotext.
    """
    commands = list(dict.fromkeys(commands))
    keys = set(key for command in commands for key in validate_command(command))
    if not keys:
        return {}, {}
    if not bib_path or not Path(bib_path).is_file():
        raise ValueError('DOCX ABNT requer o BibTeX efetivo.')
    options = biblatex_options_for_style('abnt', cfg)
    opts = dict(part.strip().split('=', 1) for part in options.split(',') if '=' in part)
    if (not re.fullmatch(r'[A-Za-z0-9=,_\- .]+', options)
            or opts.get('style', 'abnt') != 'abnt' or opts.get('backend', 'biber') != 'biber'):
        raise ValueError('Opções BibLaTeX incompatíveis com DOCX ABNT.')
    if 'style' not in opts:
        options += ',style=abnt'
    if 'backend' not in opts:
        options += ',backend=biber'
    tools = {name: shutil.which(name) for name in ('lualatex', 'biber', 'pdftotext')}
    if not all(tools.values()):
        raise RuntimeError('DOCX ABNT exige lualatex, biber e pdftotext instalados.')
    marker = 'MPPG' + uuid4().hex.upper()
    with TemporaryDirectory(prefix='mppg-abnt-docx-') as folder:
        root = Path(folder)
        shutil.copyfile(bib_path, root / 'references.bib')
        lines = [r'\documentclass[12pt]{article}',
                 r'\usepackage[paperwidth=150cm,paperheight=60cm,margin=2cm]{geometry}',
                 r'\usepackage{newtxtext}', r'\usepackage[brazil]{babel}',
                 r'\usepackage{csquotes}', r'\usepackage[hidelinks]{hyperref}',
                 r'\usepackage[' + options + r']{biblatex}',
                 r'\addbibresource{references.bib}', r'\pagestyle{empty}',
                 r'\hyphenpenalty=10000\exhyphenpenalty=10000',
                 r'\AtEveryBibitem{\printtext{' + marker + r'REFBEGIN\thefield{entrykey}' + marker + r'REFEND\space}}',
                 r'\begin{document}']
        for i, command in enumerate(commands):
            lines.append(r'\noindent ' + marker + f'CIT{i}BEGIN ' + command + ' ' + marker + f'CIT{i}END' + r'\par')
        lines.extend([r'\printbibliography[heading=none]', r'\end{document}'])
        (root / 'labels.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        def run(name, *args):
            p = subprocess.run([tools[name], *args], cwd=root, capture_output=True, text=True, timeout=150)
            if p.returncode:
                raise RuntimeError(f'DOCX ABNT: {name} falhou (código {p.returncode}).\n' + (p.stdout + p.stderr)[-4000:])
            return p.stdout
        latex = ('-no-shell-escape', '-interaction=nonstopmode', '-halt-on-error', 'labels.tex')
        run('lualatex', *latex)
        run('biber', 'labels')
        run('lualatex', *latex)
        # Resolve cross-reference/extra-label changes after the first pass.
        run('lualatex', *latex)
        text = run('pdftotext', '-raw', 'labels.pdf', '-')
        labels = {}
        for i, command in enumerate(commands):
            matches = re.findall(re.escape(marker + f'CIT{i}BEGIN') + r'(.*?)' + re.escape(marker + f'CIT{i}END'), text, flags=re.S)
            if len(matches) != 1 or not _norm(matches[0]):
                raise ValueError(f'Falha na materialização da citação {i}.')
            labels[command] = _norm(matches[0])
        ref_pattern = re.compile(re.escape(marker + 'REFBEGIN') + r'([A-Za-z0-9_.:-]+)' + re.escape(marker + 'REFEND'))
        matches = list(ref_pattern.finditer(text))
        refs = {}
        for i, match in enumerate(matches):
            key = match.group(1)
            value = _norm(text[match.end():matches[i+1].start() if i+1 < len(matches) else len(text)])
            if key in refs or not value or marker in value:
                raise ValueError('Referência ABNT ausente, duplicada ou inválida.')
            refs[key] = value
        if set(refs) != keys:
            raise ValueError('Referências ABNT materializadas não correspondem às chaves citadas: ' + str(sorted(keys.symmetric_difference(refs))))
        return labels, refs
