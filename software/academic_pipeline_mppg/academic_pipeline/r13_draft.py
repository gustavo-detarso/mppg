"""Native drafting and local/global revision from verified candidate packets.
Offline transcript rehearsal only. No approved corpus, publication or live transport.
"""
from copy import deepcopy
from pathlib import Path
import os, re, tomllib
from types import SimpleNamespace as NS
from . import scientific_budget as budget, scientific_writing as writer, r13_cycles as cy
from .scientific_autocorrection import evidence_contract as e, draft_correction as f, global_audit as g, continuity as c, systematized as r09
from .scientific_autocorrection.consumer_preview import locator
from app_bundle.scripts.pipeline.document_model import AcademicDocument
from app_bundle.scripts.pipeline import scientific_provenance as p

VERSION='r13g3d-v1'
NATURE='REDACAO_OFFLINE_NAO_PUBLICAVEL'
DONE='CANDIDATO_GLOBAL_REAUDITADO_NAO_HOMOLOGADO'

def validate_plan(report,packets,plan):
    e.exact(plan,'versao natureza correcao_sha256 secoes')
    stable={k:v for k,v in report.items() if k!='chamadas_simuladas_sessao'}
    e.require(type(plan['versao']) is int and plan['versao']==1 and plan['natureza']==NATURE and plan['correcao_sha256']==e.digest(stable),'Plano desvinculado da correção')
    e.require(report['natureza']==cy.NATURE and report['autorizadas_para_redacao']==0 and report['handoff_nativo'] is False and report['reservas_pendentes']==0 and report['respostas_nao_consumidas']==0 and all(k==c.ACCEPTED for k in report['ocorrencias']),'Correção documental não concluída')
    e.require(len(packets)==len(report['documentos']) and [e.digest(x) for x in packets]==[x['hash_pacote'] for x in report['documentos']],'Pacotes divergentes')
    idx={}
    for packet in packets:
        e.require(packet['estado']=='CANDIDATO_NAO_HOMOLOGADO','Pacote não candidato')
        for row in packet['evidencias']:
            i=row['id_evidencia'];e.require(i not in idx,'Evidência duplicada');idx[i]=row
    ss=plan['secoes']; e.require(type(ss) is list and ss,'Seções ausentes'); seen=set(); roles={}
    for s in ss:
        e.exact(s,'id titulo papel evidencias'); i=s['id'];ids=s['evidencias']
        e.require(type(i) is str and re.fullmatch('[A-Za-z0-9_-]+',i) and i not in seen and e.text(s['titulo']),'Seção inválida');seen.add(i)
        e.require(s['papel'] in (*g.ROLES,'OUTRA'),'Papel inválido');roles[i]=s['papel']
        e.require(type(ids) is list and ids and all(type(x) is str and x in idx for x in ids) and len(set(ids))==len(ids),'Evidência fora da seleção')
    e.require(set(g.ROLES)<=set(roles.values()),'Cobertura global incompleta')
    return idx,roles

def canonical_draft(plan,idx,responses):
    native={i:{'fonte':'diagnostico-'+e.digest(r['documento']),'evidencia':{'trecho':r['texto'],'pagina_editorial':locator(r)['localizador_editorial_preliminar']}} for i,r in idx.items()}
    sections=[]; rows=[]
    for s in plan['secoes']:
        sid=s['id']; spec={'id':sid,'titulo':s['titulo'],'evidencias':s['evidencias']}
        v=writer.validate_section(responses[sid],spec,native); sec=writer.section_from_response(v,spec,native);sections.append(sec)
        for n,par in enumerate(v['paragrafos'],1):
            rows.append({'id':f'{sid}:{n}','secao_id':sid,'ordem':n,'texto_sha256':p.digest(par['texto']),'natureza_afirmacao_declarada':par.get('natureza_afirmacao','NAO_DECLARADA'),'evidencias':[{'id':i,'fonte_id':native[i]['fonte'],'tipo':'CANDIDATA_DIAGNOSTICA','proveniencia_evidencia':{'trecho':idx[i]['texto'],'contrato_adaptativo':deepcopy(idx[i]),'localizador':locator(idx[i])}} for i in par['evidencias']]})
    doc=AcademicDocument.model_validate({'metadata':{'titulo':'DIAGNÓSTICO OFFLINE — NÃO PUBLICÁVEL','autor':'Fixture diagnóstica','instituicao':'Diagnóstico técnico','programa':'','curso':'','nota_capa':'Não constitui artigo autorizado.'},'sections':sections}).model_dump(mode='json')
    trace={'natureza':f.NATURE,'paragrafos':rows,'autorizadas_para_redacao':0,'handoff_nativo':False}
    f.packets(doc,trace)
    return doc,trace

def routing_report(doc,trace,local,glob):
    # Convert global anchors into a routing report ONLY, not a local scientific verdict.
    rr=deepcopy(f.rows(local))
    for row in glob['resposta']['criterios']:
        for finding in row['achados']:
            for a in finding['ancoras']:
                r=rr[a['paragrafo_id']];r['classificacao']='REVISAR';r['justificativa']='Encaminhamento de achado global, não parecer local.'
                r['achados'].append({'tipo':'INCERTEZA' if finding['tipo']=='INCERTEZA' else 'INCOMPATIBILIDADE','trecho_paragrafo':a['trecho'],'justificativa':finding['justificativa'],'evidencias':a['evidencias']})
    return f.report(doc,trace,{s['secao_id']:{'paragrafos':[rr[r['id']] for r in s['paragrafos']]} for s in f.packets(doc,trace)})

def engine(report,packets,plan,*,validated=None,build=None):
    """Deterministic request/response coroutine; each yield is separately checkpointed."""
    idx,roles=validate_plan(report,packets,plan) if validated is None else validated; responses={}
    for s in plan['secoes']:
        responses[s['id']]=yield ('redigir',{'fase':'REDACAO','secao':s,'evidencias':[idx[i] for i in s['evidencias']]})
        writer.validate_section(responses[s['id']],s,{i:{'fonte':idx[i]['documento']} for i in s['evidencias']})
    doc,trace=(build or canonical_draft)(plan,idx,responses)
    answers=yield ('auditar',{'fase':'LOCAL','pacotes':f.packets(doc,trace)})
    local=f.report(doc,trace,answers); glob=None; accepted=0; rejected=0; seen=set(); history=[]
    def result(status):
        return {'estado':status,'documento':doc,'rastreabilidade':trace,'local':local,'global':glob,'rodadas_aceitas':accepted,'historico':history}
    while True:
        pending=[i for i,r in f.rows(local).items() if r['classificacao']!='SUSTENTADO']
        if not pending and glob is None:
            packet=g.prepare(doc,trace,local,roles,authorized=validated is not None)
            answer=yield ('auditar',{'fase':'GLOBAL','pacote':packet})
            glob=g.validate(doc,trace,local,roles,packet,answer,authorized=validated is not None)
        if not pending and glob['estado']==DONE:return result(DONE)
        route=local if pending else routing_report(doc,trace,local,glob)
        target='LOCAL' if pending else 'GLOBAL'
        proposed=yield ('redigir',{'fase':'CORRECAO_'+target,'pacotes':f.packets(doc,trace),'encaminhamento':route,'historico':history,'global':glob})
        e.exact(proposed,'alteracoes'); plan_edit=f.propose(doc,trace,route,proposed['alteracoes'])
        for x in plan_edit['alteracoes']:writer.validate_literal_prose(x['texto'])
        key=p.digest(sorted((x['paragrafo_id'],x['texto']) for x in plan_edit['alteracoes']))
        nd,nt=f.candidate(doc,trace,route,plan_edit)
        ans=yield ('auditar',{'fase':'REAUDITORIA_LOCAL','pacotes':f.selective_packets(nd,nt,plan_edit)})
        edited=f.reaudited(doc,trace,route,plan_edit,ans)
        ok=edited['estado']=='CANDIDATO_REAUDITADO_NAO_HOMOLOGADO'; ng=None
        if ok and target=='GLOBAL':
            # Preserve genuine local judgments for untouched paragraphs, not the routing marks.
            rr={**f.rows(local),**{k:v for k,v in f.rows(edited['relatorio']).items() if k in edited['alterados']}}
            nl=f.report(nd,nt,{s['secao_id']:{'paragrafos':[rr[r['id']] for r in s['paragrafos']]} for s in f.packets(nd,nt)})
            q=g.prepare(nd,nt,nl,roles,authorized=validated is not None); a=yield ('auditar',{'fase':'REAUDITORIA_GLOBAL','pacote':q});ng=g.validate(nd,nt,nl,roles,q,a,authorized=validated is not None)
            ok=ng['achados']<glob['achados']
        elif ok: nl=edited['relatorio']
        history.append({'alvo':target,'proposta_sha256':key,'aceita':ok,'alterados':edited['alterados'],'achados_globais_candidato':ng['achados'] if ng else None})
        if ok:
            doc,trace,local,glob=nd,nt,nl,ng;accepted+=1;rejected=0;seen.clear()
        else:
            rejected+=1
            if key in seen or rejected>=3:return result('BLOQUEADO_ESTAGNACAO_REDACAO')
            seen.add(key)

def kwargs_for(policy,payload):
    return {'model':policy['modelo'],'messages':[{'role':'user','content':budget.canonical(payload).decode()}],'response_format':{'type':'json_object'},'max_completion_tokens':policy['max_completion_tokens']}

def advance(report,packets,plan,rows,n,policy):
    gen=engine(report,packets,plan)
    try:
        req=next(gen)
        for row in rows[:n]:
            stage,payload=req; e.require(row['etapa']==stage and row['requisicao_sha256']==budget.digest(budget.canonical(kwargs_for(policy,payload))),'Transcrição incompatível com requisição');req=gen.send(deepcopy(row['resposta']))
        return req,None
    except StopIteration as stop:
        # A terminal result must coincide exactly with the consumed prefix.
        return None,stop.value

def run(config,report,packets,*,plan_path,plan_sha,transcript,transcript_sha,root,initialize=False,pause_after=None):
    project=Path(config).expanduser().absolute().parent.resolve(); root=Path(root).expanduser().absolute()
    e.require(root.parent.is_dir() and not any(x.is_symlink() for x in (root,*root.parents)) and not root.resolve().is_relative_to(project) and not project.is_relative_to(root.resolve()),'Sessão de redação deve estar fora do projeto')
    for x in (plan_path,transcript):e.require(not Path(x).expanduser().resolve().is_relative_to(root.resolve()),'Entrada dentro da sessão')
    plan=r09.json_object(cy.raw_pinned(plan_path,plan_sha)); validate_plan(report,packets,plan)
    t=r09.json_object(cy.raw_pinned(transcript,transcript_sha));e.exact(t,'versao natureza plano_sha256 respostas');e.require(type(t['versao']) is int and t['versao']==1 and t['natureza']==NATURE and t['plano_sha256']==plan_sha and type(t['respostas']) is list,'Transcrição de redação inválida')
    rows=t['respostas'];e.require(all(type(x) is dict for x in rows),'Resposta inválida')
    for row in rows:e.exact(row,'etapa requisicao_sha256 resposta');e.require(row['etapa'] in ('auditar','redigir') and e.sha(row['requisicao_sha256']) and type(row['resposta']) is dict,'Resposta inválida')
    cfg=tomllib.loads(Path(config).read_text());policy_src=project/cfg['motor_cientifico']['politica_orcamento'];raw=cy.raw_pinned(policy_src,cfg['motor_cientifico']['politica_sha256']); pin=cfg['motor_cientifico']['politica_sha256']
    e.require(pause_after is None or type(pause_after) is int and pause_after>0,'Pausa inválida')
    scope={'plano':plan_sha,'transcricao':transcript_sha,'correcao':plan['correcao_sha256'],'politica':pin}
    if initialize:
        root.mkdir(mode=0o700); fd=os.open(root/'politica.json',os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'wb') as fp:fp.write(raw);fp.flush();os.fsync(fp.fileno())
    c.private_dir(root)
    with cy.runtime_lock(root):
        pol=root/'politica.json';c.private_file(pol);e.require(pol.read_bytes()==raw,'Política divergente')
        ledger=budget.Ledger(root/'ledger_simulado',pol,pin); path=root/'redacao_checkpoint.json'
        if initialize:
            ledger.initialize();budget.atomic(path,{'escopo':scope,'consumidas':0,'em_voo':False,'ledger_sha':ledger.status()['ledger_body_sha256']})
        c.private_file(path); env=r09.json_object(path.read_bytes());b=env['body'];e.require(env['sha256']==budget.digest(budget.canonical(b)) and b['escopo']==scope and b['em_voo'] is False,'Checkpoint divergente ou interrupção em voo')
        status=ledger.status();n=b['consumidas']; e.require(type(n) is int and 0<=n<=len(rows) and n==status['chamadas'] and b['ledger_sha']==status['ledger_body_sha256'] and not status['pendentes'] and not status['reservas_excedidas'],'Ledger divergente; conciliação necessária')
        e.require(all(x['stage']==y['etapa'] and x['request_sha256']==y['requisicao_sha256'] for x,y in zip(ledger._read()['calls'],rows[:n])),'Histórico divergente')
        start=n;req,final=advance(report,packets,plan,rows,n,ledger.policy)
        while req is not None and n<len(rows) and (pause_after is None or n-start<pause_after):
            stage,payload=req; kw=kwargs_for(ledger.policy,payload); row=rows[n]
            e.require(row['etapa']==stage and row['requisicao_sha256']==budget.digest(budget.canonical(kw)),'Requisição divergente da transcrição')
            # Validate next response before recording simulated consumption.
            next_req,next_final=advance(report,packets,plan,rows,n+1,ledger.policy)
            e.require(next_final is None or n+1==len(rows),'Respostas excedentes após conclusão')
            b['em_voo']=True;budget.atomic(path,b);rid=ledger.reserve(stage,kw);ledger.settle(rid,NS(id=f'offline-redacao-{n+1}',usage=NS(prompt_tokens=100,completion_tokens=40,total_tokens=140)))
            n+=1; b.update(consumidas=n,em_voo=False,ledger_sha=ledger.status()['ledger_body_sha256']);budget.atomic(path,b);req,final=next_req,next_final
        e.require(final is None or n==len(rows),'Transcrição excedente')
        cy.raw_pinned(plan_path,plan_sha);cy.raw_pinned(transcript,transcript_sha);cy.raw_pinned(policy_src,pin)
        out={'versao':VERSION,'natureza':NATURE,'estado':final['estado'] if final else 'REDACAO_OFFLINE_PENDENTE','chamadas_simuladas_sessao':n-start,'chamadas_simuladas_total':n,'tokens_simulados':ledger.status()['tokens_comprometidos'],'reservas_pendentes':ledger.status()['pendentes'],'autorizadas_para_redacao':0,'handoff_nativo':False,'geracao_disponivel':False,'chamadas_api':0,'bloqueios':report['bloqueios']}
        if final:
            out.update(rodadas_aceitas=final['rodadas_aceitas'],achados_globais=final['global']['achados'] if final['global'] else None,hash_documento=p.digest(final['documento']),hash_rastreabilidade=p.digest(final['rastreabilidade']))
            dest=root/'diagnostico.document.json';value={'natureza':NATURE,'resultado':final,'autorizadas_para_redacao':0,'handoff_nativo':False}
            if dest.exists():c.private_file(dest);e.require(r09.json_object(dest.read_bytes())==value,'Diagnóstico materializado divergente')
            else:
                fd=os.open(dest,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
                with os.fdopen(fd,'wb') as fp:fp.write(budget.canonical(value));fp.flush();os.fsync(fp.fileno())
        return out
