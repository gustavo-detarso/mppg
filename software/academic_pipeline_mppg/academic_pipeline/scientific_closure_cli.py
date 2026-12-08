"""Consulta e fechamento editorial explícitos pelo serviço científico nativo."""
import argparse
import json
import sys
from pathlib import Path

from academic_pipeline.scientific_workflow import Workflow, safe, separate_inputs_from_output
from academic_pipeline import scientific_closure as closure
from app_bundle.scripts.pipeline import scientific_provenance as prov


def main(argv=None):
    parser = argparse.ArgumentParser(prog='academic_pipeline cientifico fechamento',
        description='Consulta a proposta ou renderiza uma entrega mediante decisão humana vinculada.')
    parser.add_argument('--projeto', type=Path, required=True)
    parser.add_argument('--plano', required=True)
    parser.add_argument('--plano-redacao', required=True)
    parser.add_argument('--revisao-sha256')
    parser.add_argument('--decisao')
    parser.add_argument('--confirmar-sha256')
    parser.add_argument('--responsavel')
    parser.add_argument('--saida')
    parser.add_argument('--limite-paginas', type=int)
    parser.add_argument('--pdf-engine', default='lualatex')
    parser.add_argument('--executar', action='store_true')
    a = parser.parse_args(argv)
    try:
        w = Workflow(a.projeto, a.plano)
        if not a.executar:
            if any((a.decisao, a.confirmar_sha256, a.responsavel, a.saida, a.limite_paginas)):
                raise ValueError('Opções de decisão e saída exigem --executar')
            proposal = closure.prepare(w, a.plano_redacao, revisao_sha256=a.revisao_sha256)
            print(json.dumps({'proposta': proposal, 'proposta_sha256': prov.digest(proposal)}, ensure_ascii=False, indent=2))
            return 0
        if not all((a.decisao, a.confirmar_sha256, a.responsavel, a.saida, a.limite_paginas)):
            raise ValueError('Decisão, hash, responsável, saída e limite são obrigatórios')
        decision_path = safe(w.root, a.decisao)
        output = safe(w.root, a.saida)
        writing_plan = safe(w.root, a.plano_redacao)
        separate_inputs_from_output(output, w.root / "cientifico", w.plan, *w.paths.values(), decision_path, writing_plan,
                                    *([w.budget_path] if w.budget_path else []))
        decision = json.loads(decision_path.read_text(encoding='utf-8'))
        with w.lock():
            result = closure.fechar(w, a.plano_redacao, decision, approval_sha256=a.confirmar_sha256,
                responsible=a.responsavel, output_dir=output, limite_paginas=a.limite_paginas,
                pdf_engine=a.pdf_engine, revisao_sha256=a.revisao_sha256)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print('Fechamento recusado: ' + str(exc), file=sys.stderr)
        return 2
