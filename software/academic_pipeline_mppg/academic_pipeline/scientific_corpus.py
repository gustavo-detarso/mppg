"""Consolidação explícita do corpus acadêmico, sem chamadas à IA (M03-D1)."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re
import tomllib
from collections import Counter
from app_bundle.scripts.pipeline import prisma_avaliacao_reuso as av
from app_bundle.scripts.pipeline import prisma_sintese_reuso as sy
from app_bundle.scripts.pipeline import scientific_provenance as prov

NON_SUBSTANTIVE = {'REFERENCIA_BIBLIOGRAFICA','METADADO_EDITORIAL','INCERTA'}
META_REQUIRED = {'titulo','autores','ano','tipo','paginas_editoriais'}
META_OPTIONAL = {'periodico','volume','numero','booktitle','editor','publisher','location','edition','doi','isbn','issn','url','urldate'}


def digest(value):
    return hashlib.sha256(prov.canonical(value)).hexdigest()


def proposal(w):
    w.verify_inputs()
    history=w.completed_history()
    if w.history: w.evaluation_binding(require=True)
    plan,_=w.base_files()
    store=prov.CheckpointStore(w.checkpoint_for('sintetizar'))
    source=w.path('avaliacao')
    cfg, packets, fp=sy.prepare(w.paths['config'],plan,source,store)
    # Reconstituição das fontes reais e de suas páginas, inclusive as locais.
    rounds=[]
    for h in history:
        r=w.root/'cientifico'/h['execucao']
        rounds.append((r/'aquisicao',r/'autorizacao'))
    _,docs,failed=av.prepare(w.paths['config'],plan,rounds,w.data.get('intervalos',{}))
    afp=av.read(w.require('avaliacao/fingerprint.json'))
    index=[{k:v for k,v in d.items() if k!='paginas'}|{'numero_paginas':len(d['paginas']),'lotes':len(list(av.chunks(d['paginas']))),'paginas_texto_curto':[p['pagina_pdf'] for p in d['paginas'] if len(av.norm(p['texto']))<40]} for d in docs]
    if afp['documentos']!=index or afp['falhas']!=failed or afp['intervalos']!=w.data.get('intervalos',{}):
        raise ValueError('Avaliação não corresponde às rodadas/fontes atuais')
    if len(packets)!=len(docs): raise ValueError('Corpus avaliado incompleto')
    if av.read(w.require('sintese/fingerprint.json'))!=fp: raise ValueError('Fingerprint da síntese divergente')
    items=[]; recs=[]
    for i,(doc,packet) in enumerate(zip(docs,packets),1):
        if av.read(w.require(f'avaliacao/{i:03d}/paginas.json'))!=doc['paginas']:
            raise ValueError('Páginas extraídas divergentes do PDF atual')
        result=sy.validate(av.read(w.require(f'sintese/documento_{i:03d}.json')),packet)
        store.require_saved(sy.checkpoint_key(cfg,fp['modelo'],packet),result,lambda x:sy.validate(x,packet))
        recs.append({'id':doc['id'],'sintese':result})
        classes={x['id_evidencia']:x['classe'] for x in result['classificacoes']}
        evidence=[]
        for e in packet['evidencias']:
            c=classes[e['id_evidencia']]
            evidence.append(dict(e,classe=c,elegivel=c not in NON_SUBSTANTIVE and e['categoria']!='METADADO_EDITORIAL'))
        items.append({'documento':packet['documento'],'sintese':result,'evidencias':evidence})
    n=len(items)
    if av.read(w.require(f'sintese/recomendacoes_{n:03d}.json'))!=recs:
        raise ValueError('Recomendações consolidadas divergentes')
    w.verify_inputs()
    if w.completed_history()!=history: raise ValueError('Aquisição alterada durante validação')
    return {'versao':1,'natureza':'PROPOSTA_CORPUS_ACADEMICO_NAO_APROVADA','execucao':w.data['execucao'],'plano_sha256':w.identity['plano_sha256'],'rodadas':history,'avaliacao_sha256':av.sha(source/'fingerprint.json'),'sintese_sha256':av.sha(w.require('sintese/fingerprint.json')),'balanco':w.balance(),'documentos':items}


def template(p):
    return {'versao':1,'proposta_digest':digest(p),'decisoes':[{'id':x['documento']['id'],'decisao':'PENDENTE','justificativa':'','metadados':{},'evidencias':[]} for x in p['documentos']]}


def metadata(m):
    if not isinstance(m,dict) or not META_REQUIRED<=set(m) or set(m)-META_REQUIRED-META_OPTIONAL: raise ValueError('Metadados editoriais incompletos ou desconhecidos')
    for k,v in m.items():
        if k=='autores':
            if not isinstance(v,list) or not v or any(not isinstance(a,str) or not a.strip() for a in v): raise ValueError('Autores editoriais inválidos')
        elif not isinstance(v,str) or len(v)>4000: raise ValueError('Campo editorial inválido: '+k)
    if not m['titulo'].strip() or not re.fullmatch(r'[0-9]{4}|s\.d\.',m['ano']) or m['tipo'] not in {'article','incollection','book','report','thesis','inproceedings','misc'}:
        raise ValueError('Título, ano ou tipo editorial inválido')
    # Ausência de folio deve ser explícita, nunca inferida do índice do PDF.
    if not m['paginas_editoriais'].strip(): raise ValueError('Informe paginação editorial ou SEM_FOLIO/NAO_CONFIRMADA')
    if m['tipo']=='incollection' and not m.get('booktitle','').strip(): raise ValueError('Capítulo exige título da obra')
    return m


def finalize(p, d, responsible):
    if not isinstance(responsible,str) or not responsible.strip(): raise ValueError('Responsável obrigatório')
    if not isinstance(d,dict) or set(d)!={'versao','proposta_digest','decisoes'} or type(d['versao']) is not int or d['versao']!=1 or d['proposta_digest']!=digest(p): raise ValueError('Decisões não vinculadas à proposta')
    rows=d['decisoes']; items={x['documento']['id']:x for x in p['documentos']}
    if not isinstance(rows,list) or len(rows)!=len(items): raise ValueError('Decisão explícita para cada documento')
    seen=set(); included=[]; excluded=[]
    for r in rows:
        if not isinstance(r,dict) or set(r)!={'id','decisao','justificativa','metadados','evidencias'} or r['id'] not in items or r['id'] in seen: raise ValueError('ID de decisão inválido/repetido')
        seen.add(r['id']); x=items[r['id']]; doc=x['documento']
        if r['decisao'] not in {'INCLUIR','EXCLUIR'} or not isinstance(r['justificativa'],str) or not r['justificativa'].strip(): raise ValueError('Decisão final e justificativa obrigatórias')
        if r['decisao']=='EXCLUIR':
            if doc['origem']=='OBRIGATORIA_LOCAL': raise ValueError('Fonte obrigatória não pode ser excluída neste fluxo')
            if r['metadados']!={} or r['evidencias']!=[]: raise ValueError('Exclusão não autoriza metadados/evidências')
            excluded.append({'id':r['id'],'sha256':doc['sha256'],'justificativa':r['justificativa']}); continue
        m=metadata(r['metadados']); eids=r['evidencias']; eligible={e['id_evidencia']:e for e in x['evidencias'] if e['elegivel']}
        if not isinstance(eids,list) or not eids or any(not isinstance(e,str) or e not in eligible for e in eids) or len(eids)!=len(set(eids)): raise ValueError('Seleção de evidências vazia, repetida ou inelegível')
        included.append({'documento':doc,'metadados_editoriais_confirmados':m,'justificativa':r['justificativa'],'recomendacao_ia':x['sintese']['recomendacao'],'evidencias':[dict(eligible[e],autorizacao_redacao='AUTORIZADA_PELO_RESPONSAVEL') for e in eids]})
    if not included: raise ValueError('Corpus aprovado vazio')
    counts=Counter(x['documento']['origem'] for x in included)
    return {'versao':1,'natureza':'CORPUS_ACADEMICO_APROVADO_PELO_RESPONSAVEL','execucao':p['execucao'],'proposta_digest':digest(p),'decisoes_digest':digest(d),'responsavel':responsible,'incluidos':included,'excluidos':excluded,'balanco_documental':p['balanco'],'contagens':{'avaliados_externos':sum(x['documento']['origem']=='EXTERNA' for x in p['documentos']),'incluidos_externos':counts['EXTERNA'],'excluidos_externos':len(excluded),'locais_obrigatorios':counts['OBRIGATORIA_LOCAL'],'evidencias_autorizadas':sum(len(x['evidencias']) for x in included)},'limitacao':'Não comprova validade semântica, continuidade editorial do PDF nem vigência normativa; decisão humana declarada, não assinatura digital.'}


def publish(path, value):
    if path.exists():
        if av.read(path)!=value: raise ValueError('Artefato existente divergente; preserve-o e use nova execução')
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        av.write(path,value)


def read_decisions(raw):
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d: raise ValueError('Chave JSON duplicada: '+k)
            d[k]=v
        return d
    return json.loads(raw,object_pairs_hook=unique)


def approved(p, raw, proposal_sha, responsible):
    result=finalize(p,read_decisions(raw),responsible)
    return result|{'aprovacao':{'proposta_sha256':proposal_sha,'decisoes_sha256':hashlib.sha256(raw).hexdigest(),'decisoes_json':raw.decode('utf-8')}}


def run(w,a):
    p=proposal(w)
    dest=w.path('corpus/proposta.json')
    if a.etapa=='revisar-corpus':
        cfg = tomllib.loads(w.paths['config'].read_text(encoding='utf-8'))
        planning = cfg.get('planejamento_cientifico')
        guidance = None
        if planning is not None:
            from academic_pipeline.scientific_wizard import corpus_review_guidance
            guidance = corpus_review_guidance({'estado':'NAO_APROVADO', 'planejamento':planning}, p)
        if a.executar:
            publish(dest,p)
            publish(w.path('corpus/modelo_decisoes.json'),template(p))
            if guidance is not None: publish(w.path('corpus/orientacoes_planejamento.json'), guidance)
        result = {'proposta':str(dest),'proposta_digest':digest(p),'documentos':len(p['documentos']),'decisoes':'PENDENTES','gravado':a.executar}
        if guidance is not None: result['orientacoes_planejamento'] = guidance
        return result
    proposal_bytes=w.require('corpus/proposta.json').read_bytes()
    if json.loads(proposal_bytes)!=p: raise ValueError('Proposta anterior divergente das fontes atuais')
    proposal_sha=hashlib.sha256(proposal_bytes).hexdigest()
    if a.etapa=='corpus':
        saved=av.read(w.require('corpus/corpus_aprovado.json'))
        raw=saved['aprovacao']['decisoes_json'].encode('utf-8')
        if approved(p,raw,proposal_sha,saved['responsavel'])!=saved: raise ValueError('Corpus aprovado divergente')
        return {'status':'CORPUS_VALIDADO','contagens':saved['contagens'],'arquivo':str(w.path('corpus/corpus_aprovado.json'))}
    if not a.decisoes: raise ValueError('Informe arquivo de decisões revisado')
    from academic_pipeline.scientific_workflow import safe
    dp=safe(w.root,a.decisoes)
    if dp.is_relative_to(w.out) or dp.is_relative_to(w.checkpoint_store()) or dp.is_relative_to(w.budget_root): raise ValueError('Decisões devem ficar fora dos diretórios de saída/cache/orçamento')
    # Hash e interpretação dos mesmos bytes, sem reler a entrada após autorização.
    if not dp.is_file(): raise ValueError('Arquivo de decisões ausente ou não regular')
    raw=dp.read_bytes(); d=read_decisions(raw); sha=hashlib.sha256(raw).hexdigest()
    info={'proposta_sha256':proposal_sha,'decisoes_sha256':sha,'proposta':str(dest),'decisoes':str(dp)}
    if not a.executar:
        finalize(p,d,'DIAGNOSTICO_SEM_APROVACAO')
        return info|{'status':'PENDENTE_CONFIRMACAO_HUMANA'}
    if a.confirmar_sha256!=info['proposta_sha256'] or a.decisoes_sha256!=sha: raise ValueError('Confirme ambos os hashes da proposta e decisões')
    value=approved(p,raw,proposal_sha,a.responsavel)
    publish(w.path('corpus/corpus_aprovado.json'),value)
    return info|{'status':'CORPUS_APROVADO','contagens':value['contagens']}
