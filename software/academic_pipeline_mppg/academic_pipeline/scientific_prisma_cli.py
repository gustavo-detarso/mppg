"""Reconciliação explícita da busca com o relatório PRISMA canônico."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from academic_pipeline.scientific_workflow import safe, separate_inputs_from_output
from app_bundle.scripts.pipeline.prisma_model import PrismaReport
from app_bundle.scripts.pipeline.prisma_validator import validate_prisma_report, raise_if_prisma_errors


def build_report(root, paths, responsible, decision_hash):
    """Reconstruct from the exact source bytes; no human decision is inferred."""
    raw = [p.read_bytes() for p in paths]
    hashes = [hashlib.sha256(b).hexdigest() for b in raw]
    initial, candidates, decision = [json.loads(b) for b in raw]
    if not responsible.strip() or hashes[2] != decision_hash:
        raise ValueError('Responsável ou hash de decisão inválido')
    if (initial.get('tipo') != 'prisma_busca_externa' or initial.get('candidatos_sha256') != hashes[1]
            or decision.get('busca_sha256') != hashes[0] or decision.get('candidatos_sha256') != hashes[1]):
        raise ValueError('Decisões não vinculadas à busca e candidatos')
    counts = initial['contagens']
    if counts['registros_apos_deduplicacao'] != len(candidates) or counts['registros_identificados'] - counts['duplicatas_removidas'] != len(candidates):
        raise ValueError('Contagens da busca divergentes')
    by_id = {c['id_registro']: c for c in candidates}
    decisions = decision['decisoes']
    ids = [d['id_registro'] for d in decisions]
    if len(by_id) != len(candidates) or len(ids) != len(set(ids)) or set(ids) != set(by_id):
        raise ValueError('Cada candidato deve ter uma única decisão')
    included, excluded, all_records = [], [], []
    allowed = {'incluido', 'excluido_triagem', 'nao_recuperado', 'excluido_texto_completo'}
    for d in decisions:
        status = d['decisao']
        if status not in allowed or not isinstance(d.get('justificativa'), str) or not d['justificativa'].strip():
            raise ValueError('Decisão e justificativa obrigatórias')
        c = by_id[d['id_registro']]
        if status == 'incluido' and (not isinstance(d.get('bib_key'), str) or not d['bib_key'].strip()):
            raise ValueError('Incluído exige chave bibliográfica')
        item = {'bib_key': d.get('bib_key', ''), 'titulo': c.get('titulo', ''),
                'doi': c.get('doi', ''), 'decisao': status, 'motivo': d['justificativa'],
                'justificativa': d['justificativa'], 'metadados': {'id_registro': d['id_registro']}}
        all_records.append(item)
        (included if status == 'incluido' else excluded).append(item)
    keys = [i['bib_key'] for i in included]
    if len(keys) != len(set(keys)):
        raise ValueError('Chaves bibliográficas repetidas')
    n = lambda status: sum(d['decisao'] == status for d in decisions)
    report = PrismaReport.model_validate({'metadata': {'titulo': 'Relatório PRISMA', 'responsavel': responsible, 'instituicao': '', 'curso': '', 'cidade': ''},
        'search_strategy': {'bases': initial.get('bases', [])},
        'criteria': {'inclusao': initial.get('criterios_inclusao', []), 'exclusao': initial.get('criterios_exclusao', [])},
        'flow': {'identificados': counts['registros_identificados'], 'duplicados_removidos': counts['duplicatas_removidas'],
                 'apos_deduplicacao': len(candidates), 'triados_titulo_resumo': len(candidates),
                 'excluidos_titulo_resumo': n('excluido_triagem'), 'textos_procurados': len(candidates)-n('excluido_triagem'),
                 'textos_nao_recuperados': n('nao_recuperado'), 'avaliados_texto_completo': n('incluido')+n('excluido_texto_completo'),
                 'excluidos_texto_completo': n('excluido_texto_completo'), 'incluidos': len(included)},
        'included_studies': included, 'excluded_studies': excluded, 'all_records': all_records,
        'diagnostics': {'parametros': {'busca_sha256': hashes[0], 'candidatos_sha256': hashes[1],
                                      'decisoes_sha256': hashes[2], 'responsavel': responsible,
                                              'entradas_reconciliacao': dict(zip(('busca','candidatos','decisoes'), (p.relative_to(root).as_posix() for p in paths)))}}})
    raise_if_prisma_errors(validate_prisma_report(report, strict=True))
    return report, hashes[2]


def main(argv=None):
    parser = argparse.ArgumentParser(prog='academic_pipeline cientifico reconciliar-prisma',
        description='Converte decisões humanas por candidato em relatório PRISMA canônico.')
    parser.add_argument('--projeto', required=True, type=Path)
    parser.add_argument('--busca', required=True)
    parser.add_argument('--candidatos', required=True)
    parser.add_argument('--decisoes', required=True)
    parser.add_argument('--confirmar-sha256', required=True, help='Hash SHA-256 do arquivo de decisões')
    parser.add_argument('--responsavel', required=True)
    parser.add_argument('--saida', required=True)
    parser.add_argument('--executar', action='store_true')
    a = parser.parse_args(argv)
    try:
        root = a.projeto.resolve(strict=True)
        paths = [safe(root, p) for p in (a.busca, a.candidatos, a.decisoes)]
        output = safe(root, a.saida)
        separate_inputs_from_output(output, *paths)
        if output.exists():
            raise ValueError('Saída já existe')
        report, decision_hash = build_report(root, paths, a.responsavel, a.confirmar_sha256)
        if a.executar:
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open('x', encoding='utf-8') as f:
                f.write(report.model_dump_json(indent=2))
        print(json.dumps({'estado': 'GERADO' if a.executar else 'PLANEJADO', 'decisoes_sha256': decision_hash}, ensure_ascii=False))
        return 0
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        print('Reconciliação recusada: ' + str(exc), file=sys.stderr)
        return 2
