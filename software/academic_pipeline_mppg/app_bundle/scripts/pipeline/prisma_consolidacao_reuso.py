"""Consolidação pós-pré-triagem: sem rede, sem IA e sem inclusão final."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
import tomllib
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RECS = {'PRIORIDADE_ALTA':0,'REVISAR_HUMANO':1,'INCERTO_METADADOS':2,'PROVAVEL_EXCLUSAO':3}
META = ['id_registro','titulo','autores','ano','periodico','doi','url','url_pdf_aberto','resumo','fontes','consultas_busca']
AI = ['status_pre_triagem_ia','escore_aderencia_ia','recomendacao_ia','confianca_ia','bloco_tematico_ia','criterio_inclusao_ia','criterio_exclusao_ia','justificativa_ia']
HUMAN = {'decisao_titulo_resumo':'PENDENTE','decisao_texto_completo':'NAO_INICIADO','incluir_final':'PENDENTE'}
EDIT = ['autorizar_aquisicao','motivo_decisao_aquisicao','responsavel_decisao']
REVIEW_FIELDS=['id_registro',*EDIT,'recomendacao_ia','bloco_id','titulo','autores','ano','doi','lacunas_metadados','possiveis_duplicatas','possiveis_fontes_locais','doi_local_confirmado','escore_aderencia_ia','confianca_ia','justificativa_ia','resumo','url','url_pdf_aberto']

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def write(p, value):
    with p.open('x', encoding='utf-8') as f: json.dump(value, f, ensure_ascii=False, indent=2); f.write('\n')
def norm(x):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKD',str(x or '').casefold()).encode('ascii','ignore').decode()))
def doi(x):
    s=str(x or '').strip().lower()
    s=re.sub(r'^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)','',s)
    return s if re.fullmatch(r'10\.\d{4,9}/\S+',s) else ''
def text(x): return '' if x is None else str(x)
def csv_read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not reader.fieldnames or len(set(reader.fieldnames))!=len(reader.fieldnames): raise ValueError('Cabeçalho CSV inválido.')
        rows=list(reader)
        if any(None in r or None in r.values() for r in rows): raise ValueError('Linhas CSV irregulares.')
        return rows

def csv_write(p, rows, fields):
    with p.open('x', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
def unique(rows):
    ids=[r['id_registro'] for r in rows]
    if not all(str(i).strip() for i in ids) or len(ids)!=len(set(ids)): raise ValueError('IDs inválidos/duplicados.')
    return {r['id_registro']:r for r in rows}

def validate(config, source, triage, audit, checkpoint, engine, adapter):
    cfg=tomllib.loads(config.read_text(encoding='utf-8')); a=read(audit); c=read(checkpoint); raw=read(source); rows=csv_read(triage)
    fp=a['fingerprint']; required={'config_sha256':sha(config),'input_sha256':sha(source),'engine_sha256':sha(engine),'adapter_sha256':sha(adapter),'model':cfg['openai']['model']}
    if any(fp.get(k)!=v for k,v in required.items()) or c['fingerprint']!=fp: raise ValueError('Fingerprint incompatível.')
    n=len(raw); orig=unique(raw); table=unique(rows); done=c['avaliacoes']
    if not n or set(orig)!=set(table) or set(orig)!=set(done) or a['registros']!=n or a['avaliados']!=n or a['pendentes_avaliacao_ia']!=0 or a['decisao_final']!='humana_obrigatoria': raise ValueError('Corpus ou checkpoint incompleto.')
    if c['lotes']!=a['lotes'] or sum(x['records_evaluated'] for x in a['lotes'])!=n or any(x['batches_failed'] or x['model']!=fp['model'] for x in a['lotes']): raise ValueError('Auditoria de lotes divergente.')
    for id,r in table.items():
        for k in META:
            val=orig[id].get(k,'')
            if k in ('fontes','consultas_busca'):
                val='; '.join(str(x).strip() for x in (val if isinstance(val,list) else re.split(r'[;,\n]+',str(val or ''))) if str(x).strip())
            if text(val)!=r[k]: raise ValueError(f'Metadado divergente: {id} / {k}')
        if any(text(done[id].get(k,''))!=r[k] for k in AI): raise ValueError(f'Recomendação divergente: {id}')
        if any(r[k]!=v for k,v in HUMAN.items()) or r['status_pre_triagem_ia']!='CONCLUIDA' or r['recomendacao_ia'] not in RECS: raise ValueError(f'Estado incompatível: {id}')
    return cfg, rows, raw, fp

def local_sources(manifest, local_dir):
    items=read(manifest); found=defaultdict(list)
    for p in local_dir.rglob('*.pdf'):
        if p.is_file(): found[sha(p)].append(str(p.resolve()))
    if not items or len({x['id'] for x in items})!=len(items): raise ValueError('Manifesto local inválido.')
    for x in items:
        if not x.get('titulo') or not re.fullmatch('[a-f0-9]{64}',x.get('sha256','')): raise ValueError('Manifesto local incompleto.')
        x['arquivos_verificados']=found.get(x['sha256'],[])
        if not x['arquivos_verificados']: raise ValueError('Fonte obrigatória não encontrada por SHA-256: '+x['id'])
    return items

def title_key(x): return re.sub(r'^o |^a |^the ', '',norm(str(x or '').split(' = ')[0]))
def candidates(rows, local, cfg):
    # A igualdade de DOI é evidência forte; títulos semelhantes são apenas alertas.
    from app_bundle.scripts.pipeline.prisma_busca_externa import _strategy_rows
    search = cfg['busca_prisma']
    configured = search.get('estrategias')
    if configured:
        blocks = {norm(b['rotulo']): b['id'] for b in configured}
        ids = {b['id'] for b in configured}
    else:
        strategies = _strategy_rows(search, fallback_query='')
        blocks = {norm(b['bloco_rotulo']): b['bloco_id'] for b in strategies}
        ids = {b['bloco_id'] for b in strategies}
    exact=defaultdict(list); titles=defaultdict(list)
    for r in rows:
        d=doi(r['doi']); t=title_key(r['titulo'])
        if d: exact[d].append(r['id_registro'])
        if t: titles[t].append(r['id_registro'])
    pairs=[]; flags=defaultdict(set)
    def flag(a,b,reason):
        a,b=sorted((a,b)); pairs.append({'id_a':a,'id_b':b,'evidencia':reason}); flags[a].add(b); flags[b].add(a)
    from itertools import combinations
    for group in exact.values():
        for a,b in combinations(group,2): flag(a,b,'DOI_IGUAL')
    for group in titles.values():
        for a,b in combinations(group,2): flag(a,b,'TITULO_NORMALIZADO_IGUAL')
    tokens=[set(title_key(r['titulo']).split()) for r in rows]
    for i,a in enumerate(rows):
        for j in range(i+1,len(rows)):
            b=rows[j]; x,y=tokens[i],tokens[j]
            if b['id_registro'] in flags[a['id_registro']] or min(len(x),len(y))<6: continue
            if len(x&y)/len(x|y)>=.86 and (not a['ano'] or not b['ano'] or a['ano']==b['ano']): flag(a['id_registro'],b['id_registro'],'TITULO_SEMELHANTE_REVISAR')
    out=[]
    for r in rows:
        matches=[]; strong=[]
        for l in local:
            if doi(r['doi']) and doi(r['doi'])==doi(l.get('doi')): matches.append(l['id']); strong.append(l['id']); continue
            if title_key(r['titulo']) in {title_key(t) for t in [l['titulo'],*l.get('aliases',[])]}: matches.append(l['id'])
        raw=r['bloco_tematico_ia']; block=blocks.get(norm(raw),raw if raw in ids else 'NAO_MAPEADO')
        missing=[k for k in ('autores','ano','resumo') if not r[k].strip()]
        if not doi(r['doi']): missing.append('doi')
        if not r['url_pdf_aberto'].strip(): missing.append('link_pdf')
        out.append({**r,'bloco_id':block,'lacunas_metadados':'; '.join(missing),'possiveis_duplicatas':'; '.join(sorted(flags[r['id_registro']])),'possiveis_fontes_locais':'; '.join(matches),'doi_local_confirmado':'; '.join(strong),**{k:'PENDENTE' if k==EDIT[0] else '' for k in EDIT}})
    out.sort(key=lambda r:(RECS[r['recomendacao_ia']],r['bloco_id'], -float(r['escore_aderencia_ia'] or 0),r['id_registro']))
    return out,pairs

def safe_cell(s):
    s=text(s)
    return "'"+s if s.lstrip().startswith(('=','+','-','@','\t','\r')) else s

def prepare(a):
    cfg,rows,raw,fp=validate(a.config,a.input,a.triagem,a.auditoria,a.checkpoint,ROOT/'prisma_busca_externa.py',ROOT/'prisma_pretriagem_reuso.py')
    local=local_sources(a.manifesto,a.fontes); result,pairs=candidates(rows,local,cfg)
    summary={'registros':len(rows),'recomendacoes':dict(Counter(r['recomendacao_ia'] for r in result)),'blocos':dict(Counter(r['bloco_id'] for r in result)),'sem_resumo':sum(not r['resumo'].strip() for r in result),'pares_alertados':len(pairs),'registros_com_alerta_duplicidade':sum(bool(r['possiveis_duplicatas']) for r in result),'registros_com_correspondencia_local':sum(bool(r['possiveis_fontes_locais']) for r in result),'doi_local_confirmado':sum(bool(r['doi_local_confirmado']) for r in result),'fontes_locais_verificadas':len(local),'decisao_final':'PENDENTE_PARA_TODOS','fingerprint':fp,'triagem_sha256':sha(a.triagem),'checkpoint_sha256':sha(a.checkpoint),'manifesto_sha256':sha(a.manifesto)}
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if not a.execute: print('[OK] Diagnóstico sem escrita ou rede.'); return
    a.out.mkdir(parents=True,exist_ok=False)
    write(a.out/'consolidacao.json',{'auditoria':summary,'fontes_locais':local,'registros':result,'candidatos_originais':raw})
    write(a.out/'duplicidades.json',pairs)
    write(a.out/'auditoria.json',summary)
    fields=REVIEW_FIELDS
    csv_write(a.out/'revisao_aquisicao.csv',[{k:safe_cell(r.get(k,'')) for k in fields} for r in result],fields)
    write(a.out/'fila_enriquecimento.json',[{'id_registro':r['id_registro'],'titulo':r['titulo'],'doi':r['doi'],'lacunas':r['lacunas_metadados']} for r in result if r['lacunas_metadados']])
    print('[OK] Consolidação preservada; nenhuma decisão científica tomada.')

def authorize(a):
    plan=read(a.plano); base=unique(plan['registros']); raw=unique(plan['candidatos_originais']); reviewed=unique(csv_read(a.revisao))
    if set(base)!=set(reviewed) or set(base)!=set(raw): raise ValueError('IDs da revisão divergentes.')
    decisions=[]; queue=[]; dois=set(); chosen=set()
    for id,r in reviewed.items():
        b=base[id]
        if any(r.get(k)!=safe_cell(b.get(k,'')) for k in REVIEW_FIELDS if k not in EDIT): raise ValueError('Campos não editáveis alterados: '+id)
        state=r[EDIT[0]].strip().upper(); reason=r[EDIT[1]].strip(); who=r[EDIT[2]].strip()
        if state not in ('PENDENTE','ADQUIRIR','NAO_ADQUIRIR','ADIAR','USAR_LOCAL'): raise ValueError('Decisão inválida: '+id)
        if state!='PENDENTE' and not (reason and who): raise ValueError('Decisão exige justificativa e responsável: '+id)
        if state=='USAR_LOCAL' and not b['possiveis_fontes_locais']: raise ValueError('Sem correspondência local: '+id)
        if state=='ADQUIRIR':
            if b['doi_local_confirmado']: raise ValueError('DOI já presente no corpus local: '+id)
            d=doi(b['doi'])
            if d and d in dois: raise ValueError('DOI repetido na fila aprovada: '+id)
            if d: dois.add(d)
            chosen.add(id); queue.append({'id_registro':id,'candidato':raw[id],'motivo':reason,'responsavel':who,'incluir_final':'PENDENTE'})
        decisions.append({'id_registro':id,'decisao_aquisicao':state,'motivo':reason,'responsavel':who})
    if not queue: raise ValueError('Nenhuma aquisição autorizada.')
    for l in plan['fontes_locais']:
        if not any(Path(p).is_file() and sha(Path(p))==l['sha256'] for p in l['arquivos_verificados']): raise ValueError('Fonte local alterada ou ausente: '+l['id'])
    warnings=[{'id':id,'pares':sorted(set(base[id]['possiveis_duplicatas'].split('; '))&chosen)} for id in sorted(chosen) if set(base[id]['possiveis_duplicatas'].split('; '))&chosen]
    if warnings: raise ValueError('Possíveis duplicatas selecionadas; revise antes de autorizar: '+str(warnings))
    write(a.out,{'plano_sha256':sha(a.plano),'revisao_sha256':sha(a.revisao),'decisoes':decisions,'fila_aquisicao':queue,'incluir_final':'PENDENTE','download_executado':False})
    print(f'[OK] {len(queue)} aquisições autorizadas; download ainda não executado.')

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('preparar')
    for k in ('config','input','triagem','auditoria','checkpoint','manifesto','fontes','out'): q.add_argument('--'+k,type=Path,required=True)
    q.add_argument('--execute',action='store_true'); q.set_defaults(func=prepare)
    q=sub.add_parser('autorizar')
    for k in ('plano','revisao','out'): q.add_argument('--'+k,type=Path,required=True)
    q.set_defaults(func=authorize)
    a=p.parse_args(); a.func(a)
if __name__=='__main__': main()
