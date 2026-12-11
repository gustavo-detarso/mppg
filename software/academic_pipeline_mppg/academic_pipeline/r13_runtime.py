"""R13-G.3: entrada nativa de preparação, sem transporte ou autorização de redação."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
import subprocess
import sys
import sqlite3
import tomllib
from . import r13_memory
from .r13_config import inspect_config, require, ConfigError
from .scientific_autocorrection import adapter, evidence_contract as ec, systematized as r09

VERSION = 'r13g3-preparacao-v1'

def sha(raw): return hashlib.sha256(raw).hexdigest()

def read_pinned(root, rel, digest):
    require(ec.sha(digest), 'Hash externo inválido')
    return r09.pinned(root, rel, digest)

def prepare(config, *, plano=None, plano_sha256=None, manifesto=None, manifesto_sha256=None, devolver_pacotes=False, replay_spec=None, devolver_contexto=False):
    config=Path(config).expanduser().absolute()
    require(not any(p.is_symlink() for p in (config,*config.parents)), 'Link simbólico recusado no TOML')
    root=config.parent
    raw=config.read_bytes(); cfg=tomllib.loads(raw.decode('utf-8'))
    report=inspect_config(cfg,root); require(report['modo']=='r13','Preparação exige opt-in R13')
    route=report['metodo']; protocol_hash=None
    if route==r09.METHOD:
        require(plano is None and plano_sha256 is None and manifesto and manifesto_sha256,'R09 exige somente manifesto externo com hash')
        manifest=r09.json_object(read_pinned(root,manifesto,manifesto_sha256))
        require(set(manifest)=={'versao','metodo','r09','pins'} and type(manifest['versao']) is int and manifest['versao']==1 and manifest['metodo']==route,'Manifesto metodológico inválido')
        require(type(manifest['pins']) is dict and all(ec.sha(v) for v in manifest['pins'].values()),'Pins inválidos')
        bundles, method=r09.inspect_snapshot(root,manifest['r09'],manifest['pins'])
        protocol_hash=manifest['pins']['protocolo']
        read_pinned(root,manifesto,manifesto_sha256)
        blockers=method['bloqueios']
    elif route=='WORKFLOW_ESTRUTURADO':
        require(manifesto is None and manifesto_sha256 is None and plano and plano_sha256,'Workflow exige somente plano nativo e hash')
        read_pinned(root,plano,plano_sha256)
        from .scientific_workflow import Workflow
        w=Workflow(root,plano)
        # A aquisição histórica tem seu próprio TOML selado. A cópia opt-in deve
        # ser semanticamente idêntica, exceto a nova tabela; nenhum selo é refeito.
        old=tomllib.loads(w.paths['config'].read_text(encoding='utf-8'))
        require(w.paths['config'].parent==root and 'motor_cientifico' not in old and old=={k:v for k,v in cfg.items() if k!='motor_cientifico'},'TOML não corresponde ao plano nativo selado')
        require(w.identity.get('orcamento_sha256')==report['politica_sha256'],'Política não corresponde ao plano nativo selado')
        bundles,method=adapter.prepare_workflow(w)
        protocol_hash=plano_sha256; read_pinned(root,plano,plano_sha256)
        blockers=['ELEGIBILIDADE_E_EVIDENCIAS_PENDENTES','AUTORIZACAO_FINANCEIRA_PENDENTE']
        if method['falhas_aquisicao']: blockers.insert(0,'FALHAS_AQUISICAO_PENDENTES')
    else:
        raise ConfigError('R13_G3_RSL_ESTRITA_PENDENTE: integração específica não disponível; sem fallback')
    require(config.read_bytes()==raw and inspect_config(cfg,root)==report,'Configuração ou política alterada durante preparação')
    documents=[]; packets=[]; context=[]; replay_report=None
    if replay_spec is not None:
        require(sum(b['documento']==replay_spec['documento'] for b in bundles)==1,'Documento de replay ausente ou duplicado')
    for b in sorted(bundles,key=lambda x:x['documento']):
        plans=[]
        if replay_spec is not None and b['documento']==replay_spec['documento']:
            plans,replay_report=r13_memory.replay_bundle(b,replay_spec)
        packet=ec.prepare(b,route,protocol_hash,plans); ec.verify_packet(b,packet,route,protocol_hash,plans)
        context.append({'bundle':b,'packet':packet,'plans':plans}); packets.append(packet); rows=packet['evidencias']; documents.append({'documento':b['documento'],'pdf_sha256':b['baseline']['pdf_sha256_declarado'],'hash_pacote':ec.digest(packet),'candidatos':len(rows),'multipagina':sum(len(x['paginas_pdf'])>1 for x in rows),'acima_500':sum(len(x['texto'])>500 for x in rows),'editorial_incompleta':sum(not x['editorial_completa'] for x in rows),'sinais':len(b['sinais']),'autorizadas_para_redacao':0})
    require(bool(documents) and len({d['documento'] for d in documents})==len(documents),'Corpus vazio ou duplicado')
    result={'versao':VERSION,'natureza':'PREPARACAO_NATIVA_CANDIDATOS_NAO_HOMOLOGADOS','metodo':route,'config_sha256':sha(raw),'politica_sha256':report['politica_sha256'],'protocolo_sha256':protocol_hash,'documentos':documents,'candidatos_total':sum(d['candidatos'] for d in documents),'metodologia':method,'bloqueios':blockers,'autorizadas_para_redacao':0,'handoff_nativo':False,'autorizacao_real':False,'chamadas_api':0,'geracao_disponivel':False}
    if replay_spec is not None:
        require(replay_report is not None,'Replay não realizado')
        result['replay_memoria']=replay_report
        result['natureza']='PREPARACAO_COM_REPLAY_DIAGNOSTICO_NAO_HOMOLOGADO'
    require(config.read_bytes()==raw and inspect_config(cfg,root)==report,'Configuração ou política alterada durante replay')
    if devolver_contexto: return result,context
    return (result,packets) if devolver_pacotes else result

def save_candidates(path, root, report, packets):
    path=Path(path).expanduser().absolute(); root=Path(root).resolve(strict=True)
    require(path.suffix=='.json' and path.parent.is_dir() and not path.resolve().is_relative_to(root),'Saída candidata deve ser JSON fora do projeto, em diretório existente')
    require(not any(p.is_symlink() for p in (path,*path.parents)) and not path.exists(),'Saída já existe ou é link simbólico')
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        try:
            json.dump({'relatorio':report,'pacotes':packets,'natureza':'CANDIDATOS_NAO_AUTORIZADOS'},f,ensure_ascii=False,indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno()); f.close(); os.link(tmp,path)
        finally: tmp.unlink(missing_ok=True)

def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == 'configurar':
        from .r13_interface import opt_in, METHODS
        parser=argparse.ArgumentParser(prog='academic-pipeline cientifico r13 configurar',allow_abbrev=False)
        parser.add_argument('--config',required=True);parser.add_argument('--saida',required=True)
        parser.add_argument('--metodo',required=True,choices=METHODS);parser.add_argument('--politica',required=True)
        a=parser.parse_args(args[1:])
        try: result=opt_in(a.config,a.saida,a.metodo,a.politica)
        except (ValueError,OSError) as exc:
            print('R13 configuração recusada: '+str(exc),file=sys.stderr);return 2
        print(json.dumps(result,ensure_ascii=False,indent=2));return 0
    if args and args[0] in ('modelo-autorizacao-correcao','verificar-autorizacao-correcao','corrigir-autorizado'):
        from . import r13_document_live as dl
        lp=argparse.ArgumentParser(prog='academic-pipeline cientifico r13 '+args[0],allow_abbrev=False)
        for name in ('config','plano','plano-sha256','sessao')+ (('saida',) if args[0]=='modelo-autorizacao-correcao' else ('autorizacao','autorizacao-sha256')):lp.add_argument('--'+name,required=True)
        if args[0]=='corrigir-autorizado':
            lp.add_argument('--confirmacao',required=True);lp.add_argument('--iniciar-sessao',action='store_true');lp.add_argument('--pausar-apos',type=int)
        la=lp.parse_args(args[1:])
        try:
            if args[0]=='modelo-autorizacao-correcao':result=dl.template(la.config,la.plano,la.plano_sha256,la.sessao,la.saida)
            else:result=dl.run(la.config,la.plano,la.plano_sha256,la.autorizacao,la.autorizacao_sha256,la.sessao,confirm=getattr(la,'confirmacao',None),initialize=getattr(la,'iniciar_sessao',False),pause_after=getattr(la,'pausar_apos',None),verify_only=args[0]=='verificar-autorizacao-correcao')
        except Exception as exc:
            print('R13 correção recusada: '+(str(exc) if isinstance(exc,ConfigError) else type(exc).__name__),file=sys.stderr);return 2
        print(json.dumps(result,ensure_ascii=False,indent=2));return 0
    if args and args[0] in ('modelo-autorizacao','verificar-autorizacao','redigir-autorizado'):
        from . import r13_live
        lp=argparse.ArgumentParser(prog='academic-pipeline cientifico r13 '+args[0],allow_abbrev=False)
        for name in ('config','plano','plano-sha256','sessao')+ (('saida',) if args[0]=='modelo-autorizacao' else ('autorizacao','autorizacao-sha256')):
            lp.add_argument('--'+name,required=True)
        if args[0]=='modelo-autorizacao':
            for flag in ('sessao','autorizacao','autorizacao-sha256','checkpoint-sha256'):lp.add_argument('--correcao-'+flag)
        if args[0]=='redigir-autorizado':
            lp.add_argument('--confirmacao',required=True);lp.add_argument('--iniciar-sessao',action='store_true');lp.add_argument('--pausar-apos',type=int)
        la=lp.parse_args(args[1:]);verify=args[0]=='verificar-autorizacao'
        try:
            if args[0]=='modelo-autorizacao':
                correction={k:getattr(la,'correcao_'+k) for k in ('sessao','autorizacao','autorizacao_sha256','checkpoint_sha256')};require(not any(correction.values()) or all(correction.values()),'Referência de correção incompleta');result=r13_live.template(la.config,la.plano,la.plano_sha256,la.sessao,la.saida,correction=correction if all(correction.values()) else None)
            else:result=r13_live.run(la.config,la.plano,la.plano_sha256,la.autorizacao,la.autorizacao_sha256,la.sessao,confirm=getattr(la,'confirmacao',None),initialize=getattr(la,'iniciar_sessao',False),pause_after=getattr(la,'pausar_apos',None),verify_only=verify)
        except Exception as exc:
            # Do not echo provider errors, prompts or secrets to shared logs.
            print('R13 autorização/execução recusada: '+(str(exc) if isinstance(exc,ConfigError) else type(exc).__name__),file=sys.stderr);return 2
        print(json.dumps(result,ensure_ascii=False,indent=2));return 0
    p=argparse.ArgumentParser(prog='academic-pipeline cientifico r13',allow_abbrev=False)
    p.add_argument('etapa',choices=['configurar','preparar','reproduzir','corrigir-offline','redigir-offline','modelo-autorizacao','verificar-autorizacao','redigir-autorizado','modelo-autorizacao-correcao','verificar-autorizacao-correcao','corrigir-autorizado']); p.add_argument('--config',required=True)
    p.add_argument('--plano'); p.add_argument('--plano-sha256'); p.add_argument('--manifesto'); p.add_argument('--manifesto-sha256'); p.add_argument('--saida-candidatos')
    for flag in ('memoria','memoria-sha256','lote','escopo','documento','estado-apos-sha256'):
        p.add_argument('--'+flag)
    p.add_argument('--transcricao');p.add_argument('--transcricao-sha256');p.add_argument('--sessao');p.add_argument('--iniciar-sessao',action='store_true');p.add_argument('--pausar-apos',type=int);p.add_argument('--verificar-redacao',action='store_true')
    p.add_argument('--plano-redacao');p.add_argument('--plano-redacao-sha256');p.add_argument('--transcricao-redacao');p.add_argument('--transcricao-redacao-sha256');p.add_argument('--sessao-redacao')
    a=p.parse_args(argv)
    try:
        fields=('memoria','memoria_sha256','lote','escopo','documento','estado_apos_sha256')
        spec={k:getattr(a,k) for k in fields}
        require(all(spec.values()) if a.etapa=='reproduzir' else not any(v is not None for v in spec.values()),'Replay exige operação explícita e todos os parâmetros; preparar não admite memória')
        cycle_fields=(a.transcricao,a.transcricao_sha256,a.sessao,a.iniciar_sessao,a.pausar_apos,a.verificar_redacao)
        draft_fields=(a.plano_redacao,a.plano_redacao_sha256,a.transcricao_redacao,a.transcricao_redacao_sha256,a.sessao_redacao)
        if a.etapa=='redigir-offline':
            require(all(draft_fields) and all(cycle_fields[:3]) and not a.verificar_redacao and not a.saida_candidatos,'Redação exige sessão documental concluída, plano, transcrição e sessão de redação')
            from . import r13_cycles, r13_draft
            args=dict(plano=a.plano,plano_sha256=a.plano_sha256,manifesto=a.manifesto,manifesto_sha256=a.manifesto_sha256)
            droot=Path(a.sessao_redacao).expanduser().resolve(); croot=Path(a.sessao).expanduser().resolve()
            require(not droot.is_relative_to(croot) and not croot.is_relative_to(droot),'Sessões documental e redacional devem ser distintas')
            before,context=prepare(a.config,**args,devolver_contexto=True)
            corrected,packets=r13_cycles.run(a.config,before,context,transcript=a.transcricao,transcript_sha=a.transcricao_sha256,root=a.sessao,inspect_only=True)
            result=r13_draft.run(a.config,corrected,packets,plan_path=a.plano_redacao,plan_sha=a.plano_redacao_sha256,transcript=a.transcricao_redacao,transcript_sha=a.transcricao_redacao_sha256,root=a.sessao_redacao,initialize=a.iniciar_sessao,pause_after=a.pausar_apos)
            require(prepare(a.config,**args)==before,'Preparação alterada durante redação')
        elif a.etapa=='corrigir-offline':
            require(not any(draft_fields),'Parâmetros de redação fora da rota')
            require(all(cycle_fields[:3]),'Correção offline exige transcrição, hash e sessão explícitos')
            from . import r13_cycles
            args=dict(plano=a.plano,plano_sha256=a.plano_sha256,manifesto=a.manifesto,manifesto_sha256=a.manifesto_sha256)
            if a.saida_candidatos:
                dest=Path(a.saida_candidatos).expanduser().absolute(); project=Path(a.config).expanduser().absolute().parent.resolve()
                require(dest.suffix=='.json' and dest.parent.is_dir() and not dest.exists() and not any(p.is_symlink() for p in (dest,*dest.parents)) and not dest.resolve().is_relative_to(project) and not dest.resolve().is_relative_to(Path(a.sessao).expanduser().resolve()),'Saída candidata inválida; nenhuma sessão executada')
            before,context=prepare(a.config,**args,devolver_contexto=True)
            result,packets=r13_cycles.run(a.config,before,context,transcript=a.transcricao,transcript_sha=a.transcricao_sha256,root=a.sessao,initialize=a.iniciar_sessao,pause_after=a.pausar_apos,check_writing=a.verificar_redacao)
            require(prepare(a.config,**args)==before,'Preparação original alterada durante correção')
            require(not a.saida_candidatos or not Path(a.saida_candidatos).expanduser().resolve().is_relative_to(Path(a.sessao).expanduser().resolve()),'Saída não pode ocupar a sessão')
        else:
            require(not any(draft_fields),'Parâmetros de redação fora da rota')
            require(not any(v is not None and v is not False for v in cycle_fields),'Parâmetros de correção fora da rota')
            result,packets=prepare(a.config,replay_spec=spec if a.etapa=='reproduzir' else None,plano=a.plano,plano_sha256=a.plano_sha256,manifesto=a.manifesto,manifesto_sha256=a.manifesto_sha256,devolver_pacotes=True)
        if a.saida_candidatos: save_candidates(a.saida_candidatos,Path(a.config).expanduser().absolute().parent,result,packets)
    except (ValueError,OSError,KeyError,TypeError,subprocess.SubprocessError,sqlite3.Error) as exc:
        print('R13 preparação recusada: '+str(exc),file=sys.stderr); return 2
    print(json.dumps(result,ensure_ascii=False,indent=2)); return 0
