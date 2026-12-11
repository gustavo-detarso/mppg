"""R13-I.2A: native-schema offline candidate, independent of provider transport.
No scientific decision, network access, credential handling or production writes.
The normalized occurrence is not a byte-identical provider record.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import json
import re

from app_bundle.scripts.pipeline import prisma_busca_externa as native

FIELDS = frozenset(('base','consulta','origem','id','doi','titulo','ano','autores','periodico','resumo','url','proveniencia'))
ACCEPTED = frozenset(('scopus','pubmed','crossref','openalex'))
PRESERVED = frozenset(('historico','bvs_lilacs','scielo'))

def digest(data):
    return sha256(data).hexdigest()

def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')

def group_key(row):
    if row['doi']:
        return 'DOI:'+row['doi']
    if row['id']:
        return 'ID:'+row['base']+':'+row['id']
    return 'OC:'+row['base']+':'+row['origem']

def check(row):
    if not isinstance(row, dict) or set(row)!=FIELDS or any(not isinstance(v,str) for v in row.values()):
        raise ValueError('CONTRATO_OCORRENCIA_INVALIDO')
    if row['base'] not in ACCEPTED|PRESERVED or not row['origem'] or not row['proveniencia']:
        raise ValueError('ORIGEM_INVALIDA')
    if row['doi'] and (row['doi'] != row['doi'].strip().lower() or not re.fullmatch(r'10\.\d{4,9}/\S+',row['doi'])):
        # Preserve anomalous legacy DOI as supplied; no silent normalization.
        # It remains in the source grouping and is flagged in the audit.
        return False
    return True

def make_record(row, ident):
    r = native._record(row['base'],row['id'],title=row['titulo'],authors=row['autores'],year=row['ano'],venue=row['periodico'],doi=row['doi'],url=row['url'],abstract=row['resumo'])
    # Native DOI normalization strips terminal punctuation; replay must not silently change the audited identity.
    r['doi']=row['doi']; r['id_registro']=ident
    r['consultas_busca']=[row['consulta']] if row['consulta'] else []
    return r

def materialize(rows):
    """One native row per occurrence and one candidate per audited provisional key.
    Does not call native title deduplication (would change the accepted baseline).
    """
    groups=defaultdict(list); raw=[]; invalid_doi=0
    for i,row in enumerate(rows,1):
        invalid_doi+=not check(row)
        key=group_key(row)
        h=digest(canonical(row)); ident='r13occ:'+digest(canonical([i,h]))
        r=make_record(row,ident)
        r['origem_replay']={'base':row['base'],'consulta':row['consulta'],'referencia_origem':row['origem'],'id_nativo_original':row['id'],'proveniencia':row['proveniencia'],'sha256_ocorrencia_normalizada':h,'ordinal':i,'natureza':'REPLAY_METADADOS_NORMALIZADOS'}
        r['chave_grupo_replay']=key
        raw.append(r);groups[key].append((row,r))
    candidates=[]
    for key,rs in sorted(groups.items()):
        orig=[a for a,_ in rs]
        def best(k):return max((r[k] for r in orig),key=len,default='')
        # Select longest field consistently with the previously audited provisional consolidation.
        seed=dict(orig[0]);seed.update({k:best(k) for k in ('doi','titulo','ano','autores','periodico','resumo','url')})
        candidate=make_record(seed,'r13grupo:'+digest(key.encode('utf-8')))
        candidate['fontes']=sorted({r['base'] for r in orig})
        candidate['consultas_busca']=sorted({r['consulta'] for r in orig if r['consulta']})
        candidate.update(chave_grupo_replay=key,ids_ocorrencias_replay=[r['id_registro'] for _,r in rs],variantes_titulo=len({r['titulo'] for r in orig if r['titulo']}),decisao_titulo_resumo='PENDENTE',texto_completo_local='',decisao_texto_completo='NAO_INICIADO',incluir_final='PENDENTE',observacoes='Replay provisório; cobertura e elegibilidade não homologadas.')
        candidates.append(candidate)
    summary={'ocorrencias':len(raw),'grupos_provisorios':len(candidates),'dois_distintos':len({r['doi'] for r in rows if r['doi']}),'grupos_sem_doi':sum(not r['doi'] for r in candidates),'grupos_sem_resumo_origem':sum(not any(r['resumo'] for r,_ in rs) for rs in groups.values()),'grupos_sem_resumo_normalizado':sum(not r['resumo'] for r in candidates),'ocorrencias_por_base':dict(sorted(Counter(r['base'] for r in rows).items())),'ocorrencias_doi_formato_atipico':invalid_doi,'decisoes_humanas_novas':0,'exclusoes_cientificas':0,'cobertura_homologada':False}
    return raw,candidates,summary

def csv_cell(v):
    if isinstance(v,list): v='; '.join(v)
    if isinstance(v,str) and v and (v.lstrip().startswith(('=','+','-','@')) or v.startswith(('\t','\r','\n'))):
        return "'"+v,1
    return v,0

def write_outputs(path,rows,raw,candidates):
    """Destination must be a new directory. All data stay local; JSON lossless for input rows."""
    path=Path(path);path.mkdir(mode=0o700,exist_ok=False)
    files={}
    for name,value in [('ocorrencias_normalizadas.jsonl',rows),('candidatos_brutos.json',raw),('candidatos_deduplicados_provisorios.json',candidates)]:
        file=path/name
        with file.open('xb') as f:
            if name.endswith('.jsonl'):
                for row in value:f.write(canonical(row)+b'\n')
            else:f.write(canonical(value)+b'\n')
        files[name]=digest(file.read_bytes())
    file=path/'triagem_nativa_provisoria.csv'; guarded=0
    with file.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=native.TRIAGE_HEADERS);w.writeheader()
        for r in candidates:
            vals={}
            for field in native.TRIAGE_HEADERS:
                vals[field],n=csv_cell(r.get(field,''));guarded+=n
            w.writerow(vals)
    files[file.name]=digest(file.read_bytes())
    return files,guarded
