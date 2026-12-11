"""R13-I.3C.4: provisional consolidation of OFFLINE simulation results only.
No title matching, scientific selection or live coverage assertion.
"""
from collections import Counter, defaultdict
import copy
import re
if __package__:
    from . import r13_bibliographic_authorization as auth
else:
    import r13_bibliographic_authorization as auth

FIELDS=('titulo','autores','ano','periodico','doi','url','resumo','url_pdf_aberto','tipo_publicacao')

def consolidate(scope, batches):
    auth.validate_scope(scope)
    expected={(q,p) for q in scope['consultas'] for p in scope['motores']}
    seen={}; raw=[]; groups=defaultdict(list); ids=defaultdict(set)
    for records, report in batches:
        p=report['provedor']; q=report['consulta_id']; key=(q,p)
        auth.need(key in expected and key not in seen,'PAR_FORA_ESCOPO_OU_DUPLICADO')
        auth.need(report['modo']=='SIMULACAO_OFFLINE' and report['cobertura_homologada'] is False,'MODO_INVALIDO')
        log=report['log_nativo']; complete=report['cobertura_simulada']
        auth.need(type(complete) is bool and log['coverage_exhausted'] is complete and log['coverage_truncated'] is (not complete) and log['provider']==p and log['retrieved']==len(records),'RELATORIO_DIVERGENTE')
        seen[key]={'consulta_id':q,'provedor':p,'estado':'SIMULADA_COMPLETA' if complete else 'SIMULADA_PARCIAL','registros':len(records),'total_declarado_simulado':log.get('source_total_available'),'checkpoint_id':log['checkpoint_id'],'avisos':copy.deepcopy(log.get('coverage_warnings',[]))}
        for record in records:
            origin=record['origem_provedor']; origin_data={k:v for k,v in origin.items() if k!='sha256'}
            auth.need(origin['sha256']==auth.pin(origin_data) and origin['provedor']==p and record['fontes']==[p] and origin['id_bibliografico_nativo']==record['id_registro'],'PROVENIENCIA_DIVERGENTE')
            doi=record.get('doi',''); native=record['id_registro']
            auth.need(isinstance(doi,str) and isinstance(native,str),'IDENTIDADE_INVALIDA')
            valid=bool(re.fullmatch(r'10\.\d{4,9}/\S+',doi)) and doi==doi.strip().lower()
            # Atypical DOI is retained, but never used to match providers.
            occurrence=auth.pin([q,p,len(raw),auth.pin(record)])
            g=('DOI:'+doi) if valid else ('ID:'+p+':'+native if native else 'OC:'+occurrence)
            item={'id_ocorrencia':occurrence,'consulta_id':q,'provedor':p,'sha256_registro':auth.pin(record),'registro':copy.deepcopy(record),'doi_atipico':bool(doi and not valid)}
            raw.append(item); groups[g].append(item)
            if native: ids[(p,native)].add(g)
    candidates=[]
    for g, rows in sorted(groups.items()):
        variants={}
        for f in FIELDS:
            values={}
            for r in rows:
                v=r['registro'].get(f,'')
                if v not in ('',None,[]):
                    h=auth.pin(v); values.setdefault(h,{'valor':copy.deepcopy(v),'ocorrencias':[]})['ocorrencias'].append(r['id_ocorrencia'])
            variants[f]=[values[k] for k in sorted(values)]
        candidates.append({'id_grupo':auth.pin(g),'chave_provisoria':g,'ocorrencias':[r['id_ocorrencia'] for r in rows],'fontes':sorted({r['provedor'] for r in rows}),'consultas':sorted({r['consulta_id'] for r in rows}),'variantes':variants,'decisao_titulo_resumo':'PENDENTE','incluir_final':'PENDENTE'})
    coverage=[seen.get((q,p),{'consulta_id':q,'provedor':p,'estado':'NAO_EXECUTADA','registros':None}) for q in scope['consultas'] for p in scope['motores']]
    return {'modo':'SIMULACAO_OFFLINE','escopo':copy.deepcopy(scope),'ocorrencias':raw,'grupos':candidates,'conflitos_identidade':[{'provedor':p,'id_nativo':n,'grupos':sorted(gs)} for (p,n),gs in sorted(ids.items()) if len(gs)>1],'cobertura':coverage,'resumo':{'ocorrencias':len(raw),'grupos_provisorios':len(candidates),'pares_planejados':len(expected),'pares_exercitados':len(seen),'estados':dict(Counter(r['estado'] for r in coverage)),'cobertura_homologada':False,'exclusoes_cientificas':0,'decisoes_humanas_novas':0}}
