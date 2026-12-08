"""Rodadas complementares de uma mesma base consolidada, sem decisão de inclusão."""
from __future__ import annotations
from collections import Counter
import hashlib
import json
from pathlib import Path

from app_bundle.scripts.pipeline import prisma_aquisicao_reuso as acq
from app_bundle.scripts.pipeline import prisma_consolidacao_reuso as cons

STATUS = ('PDF_RECUPERADO_PARA_REVISAO','PDF_PENDENTE_REVISAO_MANUAL','NAO_RECUPERADO')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def snapshot(workflow):
    """Confere a rodada completa, incluindo decisões e PDF efetivamente recuperado."""
    plan,review=workflow.base_files()
    auth=workflow.require('autorizacao/revisao_autorizada.csv')
    queue_file=workflow.require('autorizacao/fila_aquisicao.json')
    ex_file=workflow.require('aquisicao/execucao.json')
    _,base,_=acq.load_plan(plan)
    acq.validate_review(review,base)
    queue=acq.validate_queue(plan,auth,queue_file)
    decisions=cons.read(queue_file)['decisoes']
    ex=cons.read(ex_file)
    expected={'fila_sha256':sha(queue_file),'offset':0,'limit':len(queue),'politica_documental':acq.POLICY,'incluir_final':'PENDENTE'}
    if ex!=expected: raise ValueError('Rodada anterior incompleta ou execução divergente')
    out=workflow.path('aquisicao')
    names={p.name for p in out.glob('[0-9][0-9][0-9][0-9].json')}
    if names!={f'{i:04d}.json' for i in range(1,len(queue)+1)}: raise ValueError('Rodada anterior incompleta: resultados divergentes')
    records=[]
    for i,item in enumerate(queue,1):
        p=workflow.require(f'aquisicao/{i:04d}.json'); r=cons.read(p)
        raw=item['candidato']; status=r.get('status')
        if (r.get('id_registro')!=item['id_registro'] or r.get('responsavel')!=item['responsavel']
            or r.get('incluir_final')!='PENDENTE' or r.get('decisao_texto_completo')!='PENDENTE'
            or r.get('link_pdf_autorizado')!=str(raw['url_pdf_aberto']).strip() or status not in STATUS):
            raise ValueError('Resultado de aquisição divergente')
        row={'id':item['id_registro'],'status':status,'resultado_sha256':sha(p)}
        if status==STATUS[0]:
            pdf=Path(r['pdf_path'])
            if not pdf.is_absolute() or not pdf.is_relative_to(out): raise ValueError('PDF fora da rodada')
            verified=workflow.require(pdf.relative_to(workflow.out).as_posix())
            if verified!=pdf or sha(pdf)!=r.get('sha256') or r.get('link_pdf_utilizado')!=r.get('link_pdf_autorizado') or type(r.get('paginas')) is not int or r['paginas']<1:
                raise ValueError('PDF recuperado divergente')
            row['pdf_sha256']=r['sha256']
        records.append(row)
    return {'execucao':workflow.data['execucao'],'plano_sha256':sha(workflow.plan),
            'selo_sha256':sha(workflow.require('plano_vinculado.json')),
            'base_sha256':sha(plan),'revisao_base_sha256':sha(review),
            'fila_sha256':sha(queue_file),'revisao_autorizada_sha256':sha(auth),
            'execucao_sha256':sha(ex_file),'registros':records,
            'decisoes_preservadas':[d for d in decisions if d['decisao_aquisicao'] not in ('ADQUIRIR','PENDENTE')]}


def exclude_ids(history):
    ids=[r['id'] for h in history for r in h['registros']]
    if len(ids)!=len(set(ids)): raise ValueError('Registros repetidos entre rodadas')
    hashes=[r['pdf_sha256'] for h in history for r in h['registros'] if 'pdf_sha256' in r]
    if len(hashes)!=len(set(hashes)): raise ValueError('PDF duplicado entre rodadas')
    return sorted(ids)


def blocked_ids(history):
    return sorted(set(exclude_ids(history)) | {d['id_registro'] for h in history for d in h.get('decisoes_preservadas',[])})


def validate_queue(plan, queue, history):
    excluded=blocked_ids(history)
    # Usar o mesmo filtro por identidade/DOI/possível duplicata da proposta.
    base=cons.unique(plan['registros'])
    ids=[r['id_registro'] for r in queue]
    prior=set(excluded)
    dois={cons.doi(base[i]['doi']) for i in prior if cons.doi(base[i]['doi'])}
    duplicates={j for i in prior for j in base[i]['possiveis_duplicatas'].split('; ') if j}
    for i in ids:
        r=base[i]; d=cons.doi(r['doi'])
        if i in prior or i in duplicates or d and d in dois or set(r['possiveis_duplicatas'].split('; ')) & prior:
            raise ValueError('Registro/DOI/duplicata de rodada anterior: '+i)


def balance(history, plan):
    ids=exclude_ids(history)
    base=cons.unique(plan['registros'])
    if not set(ids)<=set(base): raise ValueError('Rodada fora da base consolidada')
    count=Counter(r['status'] for h in history for r in h['registros'])
    return {'natureza':'BALANCO_DOCUMENTAL_NAO_FLUXO_PRISMA_FINAL',
            'rodadas':[h['execucao'] for h in history],
            'registros_base_unicos':len(base),'nao_autorizados_nestas_rodadas':len(base)-len(ids),
            'textos_procurados':len(ids),'pdf_recuperado_para_revisao':count[STATUS[0]],
            'pdf_pendente_revisao_manual':count[STATUS[1]],'nao_recuperado':count[STATUS[2]],
            'fontes_locais_separadas':len(plan['fontes_locais']),
            'textos_completos_avaliados':None,'incluidos_final':None,
            'decisao_final':'PENDENTE; não inferida pela aquisição'}
