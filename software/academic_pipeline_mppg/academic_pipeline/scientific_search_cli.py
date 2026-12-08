"""Entrada explícita para a pesquisa bibliográfica nativa."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import tomllib

from academic_pipeline.scientific_workflow import safe, separate_inputs_from_output, sha


def main(argv=None):
    parser = argparse.ArgumentParser(prog='academic_pipeline cientifico pesquisa',
        description='Planeja ou executa busca bibliográfica; não aprova candidatos.')
    parser.add_argument('--projeto', required=True, type=Path)
    parser.add_argument('--config', required=True)
    parser.add_argument('--saida', required=True, help='Diretório novo, relativo ao projeto')
    parser.add_argument('--executar', action='store_true')
    args = parser.parse_args(argv)
    try:
        root = args.projeto.resolve(strict=True)
        if not root.is_dir():
            raise ValueError('Projeto não é diretório')
        config = safe(root, args.config)
        output = safe(root, args.saida)
        separate_inputs_from_output(output, config)
        cfg = tomllib.loads(config.read_text(encoding='utf-8'))
        if cfg.get('pipeline', {}).get('executar_documento') is not False:
            raise ValueError('Exigido TOML de pesquisa sem geração de documento')
        search = cfg.get('busca_prisma', {})
        if search.get('pre_triagem_ia', False):
            raise ValueError('Pré-triagem IA deve ser executada pela etapa científica com orçamento')
        if output.exists():
            raise ValueError('Diretório de saída já existe; use outro destino')
        prefix = cfg.get('paths', {}).get('research_prefix') or 'relatorio_prisma'
        if not isinstance(prefix, str) or Path(prefix).name != prefix or prefix in ('', '.', '..'):
            raise ValueError('Prefixo inválido')
        if not args.executar:
            print(json.dumps({'estado': 'NAO_EXECUTADA', 'config_sha256': sha(config),
                              'saida': args.saida, 'aprovacao': 'PENDENTE'}, ensure_ascii=False))
            return 0
        from app_bundle.scripts.pipeline.prisma_busca_externa import run_external_prisma_search
        result = run_external_prisma_search(cfg, output, prefix)
        report_path = output / f"{prefix}.prisma_report.json"
        candidates_path = output / f"{prefix}.candidatos_deduplicados.json"
        # A origem acompanha os registros mesmo quando o arquivo é copiado ou
        # renomeado antes de ser associado ao plano científico.
        candidates = json.loads(candidates_path.read_text(encoding="utf-8"))
        for candidate in candidates:
            candidate["origem_pesquisa_cientifica"] = "prisma_busca_externa_v1"
        candidates_path.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["candidatos_sha256"] = sha(candidates_path)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError, TypeError) as exc:
        print('Pesquisa recusada: ' + str(exc), file=sys.stderr)
        return 2
