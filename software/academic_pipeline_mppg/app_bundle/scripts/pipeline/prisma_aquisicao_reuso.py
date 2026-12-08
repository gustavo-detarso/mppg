"""Aquisição autorizada v1.1: somente artigos com link direto candidato a PDF. Sem API de IA."""
from __future__ import annotations
import argparse
import csv
import json
import re
import subprocess
import unicodedata
import urllib.parse
from pathlib import Path
from collections import Counter
from types import SimpleNamespace

from . import prisma_consolidacao_reuso as cons
from . import prisma_fulltext_garantido as motor

def load_plan(path):
    plan=cons.read(path)
    base=cons.unique(plan['registros'])
    raw=cons.unique(plan['candidatos_originais'])
    if not base or set(base)!=set(raw) or plan['auditoria']['registros']!=len(base):
        raise ValueError('Plano incompatível.')
    if any(any(r[k]!=v for k,v in cons.HUMAN.items()) for r in base.values()):
        raise ValueError('Decisão científica antecipada.')
    return plan,base,raw

def validate_review(path,base):
    reviewed=cons.unique(cons.csv_read(path))
    if set(reviewed)!=set(base): raise ValueError('Revisão incompatível.')
    for id,r in reviewed.items():
        if any(r[k]!=cons.safe_cell(base[id].get(k,'')) for k in cons.REVIEW_FIELDS):
            raise ValueError('Matriz de origem modificada: '+id)
    return reviewed

POLICY = 'ARTIGO_LINK_PDF_OBRIGATORIO_V1_1'
ARTICLE_TYPES = frozenset({'article','journal-article'})

def pdf_link(value):
    """Filtro conservador offline. Um URL candidato não prova que a resposta seja PDF."""
    url = str(value or '').strip()
    if not url or any(ch.isspace() or ord(ch)<32 for ch in url) or not http(url):
        return False
    u = urllib.parse.urlsplit(url)
    if u.hostname.lower().rstrip('.') in {'doi.org','dx.doi.org','hdl.handle.net','handle.net'}:
        return False
    path = urllib.parse.unquote(u.path).lower()
    return bool(re.search(r'\.pdf(?:$|/)|/(?:pdf|download|document)(?:/|$)',path))

def documentary_reasons(raw):
    reasons=[]
    if str(raw.get('tipo_publicacao') or '').strip().lower() not in ARTICLE_TYPES:
        reasons.append('TIPO_NAO_ARTIGO_OU_NAO_CONFIRMADO')
    url=str(raw.get('url_pdf_aberto') or '').strip()
    if not url: reasons.append('SEM_LINK_PDF')
    elif not pdf_link(url): reasons.append('LINK_PDF_DIRETO_NAO_IDENTIFICADO')
    return reasons

def eligible_link(row, raw):
    if str(row.get('url_pdf_aberto') or '').strip()!=str(raw.get('url_pdf_aberto') or '').strip():
        raise ValueError('Link divergente entre metadados consolidados e originais.')
    return not documentary_reasons(raw)

def documentary_audit(plan):
    raw=cons.unique(plan['candidatos_originais'])
    result=[]
    for r in plan['registros']:
        id=r['id_registro']; orig=raw[id]
        eligible_link(r,orig)
        reasons=documentary_reasons(orig)
        result.append({'id_registro':id,'titulo':r['titulo'],'bloco_id':r['bloco_id'],
            'tipo_publicacao':orig.get('tipo_publicacao',''),'link_pdf':orig.get('url_pdf_aberto',''),
            'recomendacao_ia':r['recomendacao_ia'],'motivos_impedimento_documental':reasons,
            'estado_documental':'CANDIDATO_LINK_PDF' if not reasons else 'NAO_PROPOR_NESTA_RODADA',
            'incluir_final':'PENDENTE'})
    return result

def propose(plan, quotas, exclude=()):
    base=cons.unique(plan['registros'])
    raw=cons.unique(plan['candidatos_originais'])
    selected=[]; chosen=set(); dois=set()
    excluded=set(exclude)
    if not excluded<=set(base): raise ValueError('Exclusão fora da base consolidada.')
    prior_dois={cons.doi(base[i]['doi']) for i in excluded if cons.doi(base[i]['doi'])}
    prior_duplicates={j for i in excluded for j in base[i]['possiveis_duplicatas'].split('; ') if j}
    for block,n in quotas.items():
        if n<1: raise ValueError('Quota deve ser positiva.')
        pool=[r for r in base.values() if r['bloco_id']==block and r['recomendacao_ia']=='PRIORIDADE_ALTA' and eligible_link(r,raw[r['id_registro']])]
        # Preferência operacional por resumo disponível, não prova de qualidade.
        pool.sort(key=lambda r:(not bool(r['resumo'].strip()),-float(r['escore_aderencia_ia'] or 0),r['id_registro']))
        count=0
        for r in pool:
            id=r['id_registro']; d=cons.doi(r['doi'])
            if id in excluded or id in prior_duplicates or (d and d in prior_dois) or set(r['possiveis_duplicatas'].split('; ')) & excluded: continue
            if r['possiveis_fontes_locais'] or (d and d in dois): continue
            if set(r['possiveis_duplicatas'].split('; ')) & chosen: continue
            selected.append({'id_registro':id,'bloco_id':block,'titulo':r['titulo'],'autores':r['autores'],
                'ano':r['ano'],'doi':r['doi'],'tipo_publicacao':raw[id].get('tipo_publicacao',''),
                'escore_aderencia_ia':r['escore_aderencia_ia'],'tem_resumo':bool(r['resumo'].strip()),
                'link_pdf':str(r['url_pdf_aberto']).strip(),'justificativa_ia':r['justificativa_ia'],
                'alerta_duplicidade':r['possiveis_duplicatas'],'proposta':'ADQUIRIR_PARA_AVALIAR'})
            chosen.add(id)
            if d: dois.add(d)
            count+=1
            if count>=n: break
    return selected

def prepare(a):
    plan,base,_=load_plan(a.plano)
    validate_review(a.revisao,base)
    quotas={}
    for item in a.quota:
        b,n=item.rsplit('=',1)
        if b in quotas or b=='NAO_MAPEADO' or b not in {r['bloco_id'] for r in base.values()}:
            raise ValueError('Bloco inválido ou repetido: '+b)
        quotas[b]=int(n)
    exclude=sorted(set(getattr(a,'excluir_id',None) or []))
    selected=propose(plan,quotas,exclude)
    if not selected: raise ValueError('Proposta vazia.')
    audit=documentary_audit(plan)
    counts=Counter(r['bloco_id'] for r in selected)
    deficits={b:max(0,n-counts[b]) for b,n in quotas.items()}
    result={'politica_documental':POLICY,'plano_sha256':cons.sha(a.plano),'revisao_sha256':cons.sha(a.revisao),
            'quotas':quotas,'deficits':deficits,'selecionados':selected,'natureza':'PROPOSTA_NAO_AUTORIZADA'}
    if exclude: result['excluir_ids_anteriores']=exclude
    print(json.dumps({'propostos':len(selected),'blocos':dict(Counter(r['bloco_id'] for r in selected)),
         'com_resumo':sum(r['tem_resumo'] for r in selected),'com_link_pdf_candidato':sum(pdf_link(r['link_pdf']) for r in selected),'deficits':deficits,'registros_auditados':len(audit),'aptos_documentalmente_offline':sum(not r['motivos_impedimento_documental'] for r in audit),'impedimentos_nao_exclusivos':dict(Counter(m for r in audit for m in r['motivos_impedimento_documental']))},ensure_ascii=False,indent=2))
    if a.execute:
        a.out.mkdir(parents=True,exist_ok=False)
        cons.write(a.out/'proposta.json',result)
        cons.write(a.out/'auditoria_documental.json',{'politica_documental':POLICY,'registros':audit,'decisao_final':'PENDENTE_PARA_TODOS'})
        cons.csv_write(a.out/'proposta.csv',[{k:cons.safe_cell(v) for k,v in r.items()} for r in selected],list(selected[0]))
        print('SHA256 proposta:',cons.sha(a.out/'proposta.json'))
    else: print('[OK] Diagnóstico sem escrita/rede.')

def approve(a):
    plan,base,_=load_plan(a.plano)
    reviewed=validate_review(a.revisao,base)
    prop=cons.read(a.proposta)
    if (cons.sha(a.proposta)!=a.confirmar_sha256 or prop['plano_sha256']!=cons.sha(a.plano)
        or prop['revisao_sha256']!=cons.sha(a.revisao) or prop['natureza']!='PROPOSTA_NAO_AUTORIZADA' or prop.get('politica_documental')!=POLICY):
        raise ValueError('Proposta ou fingerprint incompatível.')
    exclude=sorted(set(getattr(a,'excluir_id',None) or []))
    if prop.get('excluir_ids_anteriores',[])!=exclude: raise ValueError('Exclusões da proposta divergentes.')
    expected=propose(plan,prop['quotas'],exclude)
    if expected!=prop['selecionados']: raise ValueError('Proposta alterada.')
    if not a.responsavel.strip(): raise ValueError('Responsável obrigatório.')
    ids=[r['id_registro'] for r in expected]
    if a.id:
        if len(set(a.id))!=len(a.id) or not set(a.id)<=set(ids): raise ValueError('ID não proposto.')
        ids=a.id
    for id in ids:
        reviewed[id].update(autorizar_aquisicao='ADQUIRIR',motivo_decisao_aquisicao='Autorização humana para recuperar texto completo; elegibilidade pendente.',responsavel_decisao=a.responsavel)
    a.out.mkdir(parents=True,exist_ok=False)
    review=a.out/'revisao_autorizada.csv'
    cons.csv_write(review,list(reviewed.values()),cons.REVIEW_FIELDS)
    cons.authorize(SimpleNamespace(plano=a.plano,revisao=review,out=a.out/'fila_aquisicao.json'))

def validate_queue(plan_path,review_path,queue_path):
    plan,base,raw=load_plan(plan_path)
    q=cons.read(queue_path); reviewed=cons.unique(cons.csv_read(review_path))
    if q['plano_sha256']!=cons.sha(plan_path) or q['revisao_sha256']!=cons.sha(review_path) or q['incluir_final']!='PENDENTE' or q['download_executado'] is not False:
        raise ValueError('Fila incompatível.')
    if set(reviewed)!=set(base): raise ValueError('Revisão incompleta.')
    decisions=cons.unique(q['decisoes'])
    if set(decisions)!=set(base): raise ValueError('Decisões incompletas.')
    for id,r in reviewed.items():
        if any(r.get(k)!=cons.safe_cell(base[id].get(k,'')) for k in cons.REVIEW_FIELDS if k not in cons.EDIT):
            raise ValueError('Metadados alterados.')
        d=decisions[id]
        if (r['autorizar_aquisicao'].strip().upper(),r['motivo_decisao_aquisicao'].strip(),r['responsavel_decisao'].strip())!=(d['decisao_aquisicao'],d['motivo'],d['responsavel']):
            raise ValueError('Decisão divergente.')
        if d['decisao_aquisicao'] not in ('PENDENTE','ADQUIRIR','NAO_ADQUIRIR','ADIAR','USAR_LOCAL') or (d['decisao_aquisicao']!='PENDENTE' and not(d['motivo'] and d['responsavel'])):
            raise ValueError('Decisão inválida.')
    queue=cons.unique(q['fila_aquisicao'])
    if not queue or set(queue)!={id for id,d in decisions.items() if d['decisao_aquisicao']=='ADQUIRIR'}: raise ValueError('Fila divergente.')
    dois=set()
    for id,r in queue.items():
        b=base[id]; d=cons.doi(b['doi'])
        if r['candidato']!=raw[id] or r['motivo']!=decisions[id]['motivo'] or r['responsavel']!=decisions[id]['responsavel'] or r['incluir_final']!='PENDENTE':
            raise ValueError('Candidato alterado.')
        if not eligible_link(b,raw[id]): raise ValueError('Artigo sem link PDF direto candidato ou tipo não elegível: '+id)
        if b['possiveis_fontes_locais'] or (d and d in dois) or set(b['possiveis_duplicatas'].split('; '))&set(queue): raise ValueError('Possível duplicidade/local na fila.')
        if d: dois.add(d)
    for l in plan['fontes_locais']:
        if not any(Path(p).is_file() and cons.sha(Path(p))==l['sha256'] for p in l['arquivos_verificados']):
            raise ValueError('Fonte local alterada/ausente.')
    return list(queue.values())

def http(url):
    try:
        u=urllib.parse.urlsplit(url)
        return u.scheme in ('http','https') and bool(u.hostname) and not u.username and not u.password
    except ValueError: return False

def candidate(item, index):
    r=item['candidato']
    return motor.Candidate(index,'fila_aquisicao',index,str(r['titulo']),str(r.get('autores') or ''),str(r.get('ano') or ''),str(r.get('periodico') or ''),cons.doi(r.get('doi')),str(r.get('url') or ''),str(r.get('resumo') or ''),0.0,False,json.dumps(r,ensure_ascii=False))

def inspect_pdf(path,c):
    # Ferramentas Poppler verificam a estrutura e o texto; não substituem leitura.
    info=subprocess.run(['pdfinfo',str(path)],capture_output=True,text=True,timeout=45,check=True).stdout
    pages=re.search(r'^Pages:\s+(\d+)',info,re.M)
    if not pages or int(pages.group(1))<1: raise ValueError('Número de páginas não confirmado.')
    n=int(pages.group(1))
    text=subprocess.run(['pdftotext','-enc','UTF-8',str(path),'-'],capture_output=True,timeout=60,check=True).stdout.decode('utf-8',errors='replace')
    first=cons.norm(' '.join(text.split('\f')[:3]))[:40000]
    title=cons.norm(c.title)
    words=set(title.split())
    ratio=len(words & set(first.split()))/max(1,len(words))
    return {'paginas':n,'caracteres_texto':len(text.strip()),'sha256':cons.sha(path),
            'titulo_literal_primeiras_paginas':bool(title and title in first),
            'cobertura_termos_titulo':round(ratio,3),
            'doi_mencionado_primeiras_paginas':bool(c.doi and c.doi.lower() in ' '.join(text.split('\f')[:3]).lower()),
            'ocr_possivelmente_necessario':len(text.strip())<800}

def acquire_one(item,index,out,email=''):
    if documentary_reasons(item['candidato']):
        raise ValueError('Aquisição recusada: '+', '.join(documentary_reasons(item['candidato'])))
    c=candidate(item,index)
    record={'id_registro':item['id_registro'],'titulo':c.title,'doi':c.doi,'responsavel':item['responsavel'],
            'incluir_final':'PENDENTE','decisao_texto_completo':'PENDENTE','tentativas':[]}
    out.mkdir(exist_ok=False)
    seen=set()
    def attempt(h):
        url=h.get('pdf_url') or ''
        if not pdf_link(url) or url in seen: return False
        seen.add(url)
        found=cons.doi(h.get('doi_found'))
        if c.doi and found and found!=c.doi:
            record['tentativas'].append({'fonte':h.get('source'),'url':url,'estado':'DOI_DIVERGENTE'}); return False
        # Sem credenciais em URLs de terceiros. Reaproveita download nativo.
        dest=out/f'{len(seen):03d}.pdf'
        ok,msg=motor.download_pdf(url,dest)
        attempt={'fonte':h.get('source'),'url':url,'estado':'FALHA_DOWNLOAD' if not ok else 'PDF_RECEBIDO','nota':msg}
        record['tentativas'].append(attempt)
        if not ok: return False
        try:
            audit=inspect_pdf(dest,c)
            attempt.update(audit,pdf_path=str(dest.resolve()))
        except (ValueError,subprocess.SubprocessError,OSError) as e:
            attempt.update(estado='PDF_NAO_VALIDADO',nota=str(e),pdf_path=str(dest.resolve()))
            return False
        if audit['ocr_possivelmente_necessario'] or not (audit['titulo_literal_primeiras_paginas'] or audit['cobertura_termos_titulo']>=0.75):
            attempt['estado']='PDF_IDENTIDADE_OU_TEXTO_PENDENTE'
            return False
        record.update(status='PDF_RECUPERADO_PARA_REVISAO',link_pdf_utilizado=url,pdf_path=str(dest.resolve()),**audit)
        return True
    direct=str(item['candidato']['url_pdf_aberto']).strip()
    record['link_pdf_autorizado']=direct
    if attempt({'pdf_url':direct,'source':'link_pdf_corpus'}): return record
    # Sem fallback para páginas de DOI, coletores ou links ainda não autorizados.
    # Falha permanece rastreável; novo link requer nova revisão documental.
    record['status']='PDF_PENDENTE_REVISAO_MANUAL' if any('pdf_path' in t for t in record['tentativas']) else 'NAO_RECUPERADO'
    return record

def download(a):
    queue=validate_queue(a.plano,a.revisao,a.fila)
    if a.offset<0 or a.limit<1 or a.offset>=len(queue): raise ValueError('Faixa inválida.')
    selected=queue[a.offset:a.offset+a.limit]
    print(json.dumps({'autorizados':len(queue),'offset':a.offset,'selecionados':len(selected),'titulos':[x['candidato']['titulo'] for x in selected]},ensure_ascii=False,indent=2))
    if not a.execute: print('[OK] Diagnóstico sem rede/escrita.'); return
    import shutil, os
    if not all(shutil.which(x) for x in ('pdfinfo','pdftotext')): raise ValueError('Poppler não encontrado.')
    a.out.mkdir(parents=True,exist_ok=False)
    cons.write(a.out/'execucao.json',{'fila_sha256':cons.sha(a.fila),'offset':a.offset,'limit':a.limit,'politica_documental':POLICY,'incluir_final':'PENDENTE'})
    for i,item in enumerate(selected,start=a.offset+1):
        print(f'[MPPG] Aquisição {i}/{len(queue)}: {item["candidato"]["titulo"]}',flush=True)
        result=acquire_one(item,i,a.out/f'{i:04d}',os.environ.get('UNPAYWALL_EMAIL',''))
        cons.write(a.out/f'{i:04d}.json',result)
        print(result['status'],flush=True)
    print('[OK] Faixa concluída; nenhuma inclusão final.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    for name,func,paths in [('propor',prepare,['plano','revisao','out']),('aprovar',approve,['plano','revisao','proposta','out']),('adquirir',download,['plano','revisao','fila','out'])]:
        q=sub.add_parser(name)
        for key in paths: q.add_argument('--'+key,type=Path,required=True)
        q.set_defaults(func=func)
        if name=='propor': q.add_argument('--quota',action='append',required=True)
        if name in ('propor','aprovar'): q.add_argument('--excluir-id',action='append')
        if name in ('propor','adquirir'): q.add_argument('--execute',action='store_true')
        if name=='aprovar':
            q.add_argument('--confirmar-sha256',required=True); q.add_argument('--responsavel',required=True); q.add_argument('--id',action='append')
        if name=='adquirir':
            q.add_argument('--offset',type=int,default=0); q.add_argument('--limit',type=int,default=3)
    a=p.parse_args(); a.func(a)
if __name__=='__main__': main()
