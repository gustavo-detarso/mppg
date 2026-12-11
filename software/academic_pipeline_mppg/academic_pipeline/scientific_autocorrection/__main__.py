"""Diagnóstico nativo explícito, sem rede ou persistência."""
import argparse,json
from .adapter import prepare_workflow,summary

def main():
    p=argparse.ArgumentParser(); p.add_argument('--projeto',required=True); p.add_argument('--plano',required=True); a=p.parse_args()
    from academic_pipeline.scientific_workflow import Workflow
    bundles, report=prepare_workflow(Workflow(a.projeto,a.plano))
    report['documentos']=[summary(b) for b in bundles]; report['chamadas_api']=0
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
