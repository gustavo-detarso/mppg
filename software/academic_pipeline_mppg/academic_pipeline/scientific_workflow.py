"""Ponto de entrada nativo do fluxo científico (M03-C2).
Uma etapa explícita por comando; nenhuma promoção automática de elegibilidade.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import stat
import sys
import tomllib
from contextlib import contextmanager
import fcntl

from app_bundle.scripts.pipeline import prisma_aquisicao_reuso as acq
from app_bundle.scripts.pipeline import scientific_provenance as prov
from academic_pipeline import scientific_budget as budget
from academic_pipeline import scientific_incremental as inc
from academic_pipeline import scientific_normative as normative

MODULE = 'app_bundle.scripts.pipeline.prisma_'
STAGES = ('estado','balanco','pretriagem','consolidar','propor','aprovar','adquirir','avaliar','sintetizar','revisar-corpus','aprovar-corpus','corpus','redigir','rastrear','auditar') + normative.STAGES
PLAN_FIELDS = {'versao','execucao','config','candidatos','manifesto','fontes','registros','quotas','intervalos','orcamento','incremental_de'}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def safe(root, value):
    if not isinstance(value,str) or not value or '::' in value:
        raise ValueError('Caminho inválido')
    rel=Path(value)
    if rel.is_absolute() or '..' in rel.parts or rel == Path('.'):
        raise ValueError('Use caminho relativo interno ao projeto')
    path=root/rel
    for p in (path,*path.parents):
        if p==root: break
        if p.is_symlink(): raise ValueError('Link simbólico recusado: '+str(p))
    if not path.resolve().is_relative_to(root): raise ValueError('Caminho externo')
    return path


def integer(value,label):
    if type(value) is not int or value<1: raise ValueError(label+' deve ser inteiro positivo')
    return value


def separate_inputs_from_output(output, *inputs):
    """Valida a topologia mesmo quando entradas ainda não existem."""
    for path in inputs:
        if path.is_relative_to(output) or output.is_relative_to(path):
            raise ValueError('Entradas e saídas devem ser separadas')


class Workflow:
    def __init__(self, project, plan, _ancestors=()):
        self.root=Path(project).resolve(strict=True)
        if not self.root.is_dir(): raise ValueError('Projeto não é diretório')
        self.plan=safe(self.root,plan)
        if len(_ancestors)>=32 or self.plan in _ancestors: raise ValueError('Ciclo ou limite de rodadas excedido')
        self.parent=None
        self.history=[]
        self.data=json.loads(self.plan.read_text(encoding='utf-8'))
        d=self.data
        if not isinstance(d,dict) or set(d)-PLAN_FIELDS or PLAN_FIELDS-{'intervalos','orcamento','incremental_de'}-set(d) or type(d['versao']) is not int or d['versao']!=1:
            raise ValueError('Contrato de plano v1 inválido')
        if not isinstance(d['execucao'],str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',d['execucao']):
            raise ValueError('Identificador de execução inválido')
        self.out=safe(self.root,'cientifico/'+d['execucao'])
        self.paths={k:safe(self.root,d[k]) for k in ('config','candidatos','manifesto','fontes')}
        separate_inputs_from_output(self.out, self.plan, *self.paths.values())
        for k in ('config','candidatos','manifesto'):
            if not self.paths[k].is_file(): raise ValueError('Entrada ausente: '+k)
        if not self.paths['fontes'].is_dir(): raise ValueError('Diretório de fontes ausente')
        self.n=integer(d['registros'],'registros')
        q=d['quotas']
        if not isinstance(q,dict) or not q: raise ValueError('Quotas por bloco obrigatórias')
        for k,v in q.items():
            if not isinstance(k,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',k): raise ValueError('Bloco inválido')
            integer(v,'quota')
        intervals=d.get('intervalos',{})
        if not isinstance(intervals,dict): raise ValueError('Intervalos inválidos')
        for k,v in intervals.items():
            if not isinstance(k,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',k) or not isinstance(v,list) or len(v)!=3: raise ValueError('Intervalo inválido')
            for n in v: integer(n,'intervalo')
            if v[1]<v[0]: raise ValueError('Intervalo invertido')
        cfg=tomllib.loads(self.paths['config'].read_text(encoding='utf-8'))
        from .r13_config import require_legacy
        require_legacy(cfg, self.paths['config'].parent)
        if cfg.get('pipeline',{}).get('executar_documento') is not False: raise ValueError('Exigido TOML de pesquisa sem geração de documento')
        prefix=cfg.get('paths',{}).get('research_prefix') or 'relatorio_prisma'
        if not isinstance(prefix,str) or not prefix or Path(prefix).name!=prefix or prefix in ('.','..'): raise ValueError('Prefixo inválido')
        self.prefix=prefix
        self.budget_path=safe(self.root,d['orcamento']) if 'orcamento' in d else None
        self.budget_root=safe(self.root,'cientifico/.orcamento')
        self.budget=None
        if self.budget_path is not None:
            prov.separate_store(self.budget_root,self.out,self.plan,self.budget_path,*self.paths.values())
            if self.budget_path.is_relative_to(self.out): raise ValueError('Política dentro da saída')
            policy,policy_sha=budget.load_policy(self.budget_path)
            if policy['modelo']!=cfg.get('openai',{}).get('model'): raise ValueError('Modelo do orçamento diverge do TOML')
            self.budget=budget.Ledger(self.budget_root,self.budget_path,policy_sha)
            self.budget.status()
        elif self.budget_root.exists(): raise ValueError('Projeto com orçamento vinculado exige política explícita')
        self.seal=self.out/'plano_vinculado.json'
        self.identity={'versao':1,'plano_sha256':sha(self.plan),**{k+'_sha256':sha(self.paths[k]) for k in ('config','candidatos','manifesto')}}
        if self.budget is not None: self.identity['orcamento_sha256']=self.budget.sha
        if 'incremental_de' in d:
            self.parent=Workflow(self.root,d['incremental_de'],(*_ancestors,self.plan))
            if self.out in [self.parent.out,*[self.root/'cientifico'/h['execucao'] for h in self.parent.history]]:
                raise ValueError('Rodada incremental exige novo identificador')
            if any(self.paths[k]!=self.parent.paths[k] for k in self.paths) or any(self.identity[k+'_sha256']!=self.parent.identity[k+'_sha256'] for k in ('config','candidatos','manifesto')) or any(d.get(k,{})!=self.parent.data.get(k,{}) for k in ('intervalos','orcamento')) or self.n!=self.parent.n:
                raise ValueError('Rodada incremental exige a mesma base, configuração, intervalos e política orçamentária')
            self.history=self.parent.completed_history()
            if any(self.plan.is_relative_to(self.root/'cientifico'/h['execucao']) for h in self.history):
                raise ValueError('Plano incremental deve ficar fora das saídas anteriores')
            inc.exclude_ids(self.history)
            self.identity['rodadas_anteriores']=self.history
        # Fontes locais continuam verificadas por hash pelos adaptadores nativos.
        self.check_seal()

    def base_files(self):
        if self.parent is not None: return self.parent.base_files()
        return self.require('consolidacao/consolidacao.json'),self.require('consolidacao/revisao_aquisicao.csv')

    def completed_history(self):
        self.verify_inputs()
        if not self.seal.is_file(): raise ValueError('Rodada anterior não vinculada')
        self.check_seal()
        current=inc.snapshot(self)
        history=[*self.history,current]
        inc.exclude_ids(history)
        if self.history:
            plan,_=self.base_files()
            queue=acq.validate_queue(plan,self.require('autorizacao/revisao_autorizada.csv'),self.require('autorizacao/fila_aquisicao.json'))
            inc.validate_queue(acq.load_plan(plan)[0],queue,self.history)
        return history

    def verify_inputs(self):
        if sha(self.plan)!=self.identity['plano_sha256'] or any(sha(self.paths[k])!=self.identity[k+'_sha256'] for k in ('config','candidatos','manifesto')):
            raise ValueError('Entradas alteradas após leitura inicial')
        if self.budget is not None: budget.load_policy(self.budget_path,self.budget.sha)
        if self.parent is not None and self.parent.completed_history()!=self.history:
            raise ValueError('Rodadas anteriores alteradas após vinculação')

    def evaluation_binding(self, *, create=False, require=False):
        if not self.history: return
        data={'versao':1,'rodadas':self.completed_history()}
        target=self.path('rodadas_avaliacao.json')
        if target.exists():
            if json.loads(target.read_text(encoding='utf-8'))!=data:
                raise ValueError('Rodadas de avaliação alteradas; nova execução necessária')
        elif require or self.path('avaliacao/fingerprint.json').exists():
            raise ValueError('Avaliação incremental sem vínculo das rodadas')
        elif create:
            # Publicação sem sobrescrita; queda durante a escrita falha de forma fechada.
            with target.open('x',encoding='utf-8') as f:
                json.dump(data,f,ensure_ascii=False,indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())

    def balance(self):
        plan,_=self.base_files()
        return inc.balance(self.completed_history(),acq.load_plan(plan)[0])

    def path(self, rel):
        return safe(self.root,(self.out/self._relative(rel)).relative_to(self.root).as_posix())

    @staticmethod
    def _relative(rel):
        p=Path(rel)
        if p.is_absolute() or '..' in p.parts: raise ValueError('Saída inválida')
        return p

    def check_seal(self):
        seal=self.path('plano_vinculado.json')
        if seal.exists():
            if json.loads(seal.read_text(encoding='utf-8'))!=self.identity: raise ValueError('Plano ou entradas alterados; nova execução necessária')
        elif self.out.exists() and any(p.name!='.execucao.lock' for p in self.out.iterdir()):
            raise ValueError('Saída anterior sem plano vinculado; use novo identificador')

    @contextmanager
    def lock(self):
        self.out.mkdir(parents=True,exist_ok=True)
        lock=self.path('.execucao.lock')
        # O lock vazio também é reconhecido durante a primeira vinculação.
        fd=os.open(lock,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'r+') as f:
            try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as e: raise ValueError('Outra etapa em execução') from e
            self.check_seal_locked()
            yield

    def check_seal_locked(self):
        self.verify_inputs()
        if self.seal.exists():
            self.check_seal()
        else:
            if any(p.name!='.execucao.lock' for p in self.out.iterdir()): raise ValueError('Saída não vinculada')
            with self.seal.open('x',encoding='utf-8') as f:
                json.dump(self.identity,f,ensure_ascii=False,indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())

    def require(self, rel):
        p=self.path(rel)
        if not p.is_file(): raise ValueError('Pré-requisito ausente: '+rel)
        return p

    def triage(self, suffix):
        return f'pretriagem/{self.prefix}.pretriagem_reuso.{self.n}.{suffix}'

    def checkpoint_store(self):
        # Uma raiz estável por projeto, não por execução. Não sobrepor entradas.
        store=safe(self.root,'cientifico/.checkpoints')
        prov.separate_store(store,self.out,self.plan,*self.paths.values())
        if store.exists():
            info=store.stat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid!=os.geteuid() or info.st_mode & 0o077:
                raise ValueError('Cache deve ser diretório privado do usuário (0700)')
        return store

    def checkpoint_state(self,stage):
        fp=self.path(stage+'/fingerprint.json')
        if not fp.exists(): return 'SEM_FINGERPRINT'
        data=json.loads(fp.read_text(encoding='utf-8'))
        if not isinstance(data,dict): raise ValueError('Fingerprint científico inválido: '+stage)
        protocol=data.get('checkpoint_protocol')
        if protocol is None: return 'LEGADO_SEM_PROVA'
        if protocol!=prov.PROTOCOL: return 'PROTOCOLO_INCOMPATIVEL'
        return 'PROTOCOLO_PRESENTE_REQUER_VALIDACAO'

    def checkpoint_for(self,stage):
        store=self.checkpoint_store()
        stages=('avaliacao',) if stage=='avaliar' else ('avaliacao','sintese')
        for name in stages:
            status=self.checkpoint_state(name)
            if status in ('LEGADO_SEM_PROVA','PROTOCOLO_INCOMPATIVEL'):
                raise ValueError('Checkpoint legado/incompatível em '+name+'; preserve a saída e use nova execução ou adaptador legado explícito')
            if status=='PROTOCOLO_PRESENTE_REQUER_VALIDACAO' and not store.is_dir():
                raise ValueError('Cache de execução vinculada ausente; restaure o cache antes de retomar')
        return store

    def state(self):
        items={'pretriagem':self.triage('auditoria.json'),'consolidar':'consolidacao/consolidacao.json','propor':'proposta/proposta.json','aprovar':'autorizacao/fila_aquisicao.json','adquirir':'aquisicao/execucao.json','avaliar':'avaliacao/fingerprint.json','sintetizar':'sintese/fingerprint.json'}
        if self.parent is not None:
            for k in ('pretriagem','consolidar'): items.pop(k)
        return {'incremental':{'rodadas_anteriores':[h['execucao'] for h in self.history],'ids_ja_autorizados':inc.exclude_ids(self.history),'ids_bloqueados':inc.blocked_ids(self.history),'base_reutilizada':self.parent is not None},'execucao':self.data['execucao'],'plano_sha256':self.identity['plano_sha256'],'etapas':{k:('ARTEFATO_PRESENTE_REQUER_VALIDACAO' if self.path(v).is_file() else 'SEM_ARTEFATO') for k,v in items.items()},'normativo':{'proposta_presente':self.path('normativo/proposta.json').is_file(),'aprovacao_presente':self.path('normativo/corpus_normativo_aprovado.json').is_file(),'integrar_prisma_artigos':False},'inclusao_final':('ARTEFATO_APROVADO_PRESENTE_REQUER_VALIDACAO' if self.path('corpus/corpus_aprovado.json').is_file() else 'NAO_DECIDIDA_PELO_ORQUESTRADOR'),'corpus':{'proposta_presente':self.path('corpus/proposta.json').is_file(),'aprovacao_presente':self.path('corpus/corpus_aprovado.json').is_file(),'validacao':'Use a etapa corpus para revalidar'},'orcamento':self.budget.status() if self.budget else {'status':'LEGADO_SEM_CONTROLE_ORCAMENTARIO'},'checkpoints':{'protocolo':prov.PROTOCOL,'diretorio':str(self.checkpoint_store()),'presente':self.checkpoint_store().is_dir(),'avaliacao':self.checkpoint_state('avaliacao'),'sintese':self.checkpoint_state('sintese'),'escopo':['avaliacao','sintese']}}

    def command(self,a):
        stage=a.etapa; p=self.paths; args=[]
        if self.parent is not None and stage in ('pretriagem','consolidar'): raise ValueError('Base consolidada reutilizada; etapa não permitida em rodada incremental')
        def base(): return self.base_files()[0]
        def review_base(): return self.base_files()[1]
        def exclusions():
            for i in inc.blocked_ids(self.history): add(excluir_id=i)
        def add(**kwargs):
            for k,v in kwargs.items(): args.extend(['--'+k.replace('_','-'),str(v)])
        def req(rel): return self.require(rel)
        def out(rel): return self.path(rel)
        if stage=='pretriagem':
            mod='pretriagem'; add(config=p['config'],input=p['candidatos'],out_dir=out('pretriagem'),expected=self.n,limit=self.n)
        elif stage=='consolidar':
            mod='consolidacao'; args.append('preparar'); add(config=p['config'],input=p['candidatos'],triagem=req(self.triage('csv')),auditoria=req(self.triage('auditoria.json')),checkpoint=req('pretriagem/checkpoint_pretriagem.json'),manifesto=p['manifesto'],fontes=p['fontes'],out=out('consolidacao'))
        elif stage=='propor':
            mod='aquisicao';args.append('propor');add(plano=base(),revisao=review_base(),out=out('proposta')); exclusions()
            for k,v in sorted(self.data['quotas'].items()): add(quota=f'{k}={v}')
        elif stage=='aprovar':
            mod='aquisicao';args.append('aprovar'); proposal=req('proposta/proposta.json')
            if not a.executar:
                return None,{'proposta_sha256':sha(proposal),'proposta':str(proposal),'decisao':'PENDENTE_CONFIRMACAO_HUMANA'}
            if not a.responsavel or not a.responsavel.strip() or not a.confirmar_sha256 or sha(proposal)!=a.confirmar_sha256 or bool(a.todos)==bool(a.id):
                raise ValueError('Informe SHA-256 da proposta, responsável e --todos OU --id explicitamente')
            add(plano=base(),revisao=review_base(),proposta=proposal,out=out('autorizacao'),confirmar_sha256=a.confirmar_sha256,responsavel=a.responsavel); exclusions()
            for i in a.id or []: add(id=i)
        elif stage=='adquirir':
            mod='aquisicao';args.append('adquirir');plan=base();review=req('autorizacao/revisao_autorizada.csv');queue=req('autorizacao/fila_aquisicao.json')
            records=acq.validate_queue(plan,review,queue)
            if self.history: inc.validate_queue(acq.load_plan(plan)[0],records,self.history)
            count=len(records);add(plano=plan,revisao=review,fila=queue,out=out('aquisicao'),offset=0,limit=count)
        elif stage=='avaliar':
            mod='avaliacao'; req('aquisicao/execucao.json');req('autorizacao/fila_aquisicao.json')
            n=integer(a.esperados,'esperados');add(config=p['config'],plano=base(),out=out('avaliacao'),expected=n,limit=n)
            if self.history:
                self.evaluation_binding()
                for h in self.history:
                    previous=safe(self.root,'cientifico/'+h['execucao'])
                    add(rodada=str(previous/'aquisicao')+'::'+str(previous/'autorizacao'))
            add(rodada=str(out('aquisicao'))+'::'+str(out('autorizacao')))
            for k,v in sorted(self.data.get('intervalos',{}).items()):add(intervalo=k+'='+':'.join(map(str,v)))
            add(checkpoint_store=self.checkpoint_for(stage))
        elif stage=='sintetizar':
            if self.history: self.evaluation_binding(require=True)
            mod='sintese'; fp=json.loads(req('avaliacao/fingerprint.json').read_text(encoding='utf-8'));n=integer(len(fp['documentos']),'documentos');req(f'avaliacao/evidencias_{n:03d}.json');req(f'avaliacao/revisao_{n:03d}.csv');add(config=p['config'],plano=base(),avaliacao=out('avaliacao'),out=out('sintese'),expected=n,limit=n)
            add(checkpoint_store=self.checkpoint_for(stage))
        else: raise ValueError('Etapa desconhecida')
        if a.executar and stage!='aprovar': args.append('--execute')
        return [sys.executable,'-m',MODULE+mod+'_reuso',*args],None


def _run_adapter(command, **kwargs):
    # StringIO é usado pela TUI; processos filhos não herdam seus descritores.
    import io
    if isinstance(sys.stdout, io.StringIO) or isinstance(sys.stderr, io.StringIO):
        result = subprocess.run(command, capture_output=True, text=True, **kwargs)
        if result.stdout: print(result.stdout, end='')
        if result.stderr: print(result.stderr, end='', file=sys.stderr)
        return result
    return subprocess.run(command, **kwargs)


def main(argv=None):
    parser=argparse.ArgumentParser(prog='academic_pipeline cientifico',description='Fluxo científico nativo, uma etapa por vez; sem inclusão automática.', epilog='Outras operações: cientifico pesquisa --help (busca inicial); cientifico fechamento --help (proposta e renderização editorial); cientifico reconciliar-prisma --help (decisões humanas).')
    parser.add_argument('--projeto',required=True,type=Path);parser.add_argument('--plano',required=True)
    parser.add_argument('etapa',choices=STAGES);parser.add_argument('--executar',action='store_true')
    parser.add_argument('--autorizar-orcamento-sha256',help='Confirma a política de orçamento antes de etapa com IA')
    parser.add_argument('--esperados',type=int);parser.add_argument('--confirmar-sha256');parser.add_argument('--responsavel');parser.add_argument('--todos',action='store_true');parser.add_argument('--id',action='append')
    parser.add_argument('--decisoes');parser.add_argument('--decisoes-sha256')
    parser.add_argument('--manifesto-normativo');parser.add_argument('--plano-redacao')
    a=parser.parse_args(argv)
    try:
        if a.etapa not in ('aprovar','aprovar-corpus','adquirir-normas','aprovar-normas','redigir','auditar') and (a.confirmar_sha256 or a.responsavel or a.todos or a.id): raise ValueError('Opções de aprovação exclusivas da etapa aprovar')
        if a.etapa not in ('aprovar-corpus','aprovar-normas') and (a.decisoes or a.decisoes_sha256): raise ValueError('Opções de decisões exclusivas de aprovar-corpus')
        if a.etapa in ('aprovar-corpus',*normative.STAGES) and (a.todos or a.id): raise ValueError('Aprovação de corpus exige decisões individuais')
        if a.etapa in ('corpus','normas') and a.executar: raise ValueError('Corpus é consulta somente leitura')
        if a.etapa!='avaliar' and a.esperados is not None: raise ValueError('--esperados exclusivo da etapa avaliar')
        if a.etapa in ('estado','balanco') and a.executar: raise ValueError('Consulta é somente leitura')
        if a.manifesto_normativo and a.etapa!='adquirir-normas': raise ValueError('Manifesto normativo exclusivo da aquisição')
        if bool(a.plano_redacao) != (a.etapa in ('redigir','rastrear','auditar')): raise ValueError('--plano-redacao exclusivo e obrigatório para redigir')
        w=Workflow(a.projeto,a.plano)
        if a.autorizar_orcamento_sha256 and (not a.executar or a.etapa not in budget.STAGES or not w.budget): raise ValueError('Autorização orçamentária fora de contexto')
        if a.executar and a.etapa in budget.STAGES and w.budget and a.autorizar_orcamento_sha256!=w.budget.sha: raise ValueError('Confirme o SHA-256 da política exibido em estado')
        if a.etapa=='auditar':
            from academic_pipeline import scientific_semantic_audit
            if a.executar:
                with w.lock(): result=scientific_semantic_audit.run(w,a)
            else: result=scientific_semantic_audit.run(w,a)
            print(json.dumps(result,ensure_ascii=False,indent=2));return 0
        if a.etapa=='rastrear':
            from academic_pipeline import scientific_traceability
            if a.executar:
                with w.lock(): result=scientific_traceability.run(w,a)
            else: result=scientific_traceability.run(w,a)
            print(json.dumps(result,ensure_ascii=False,indent=2));return 0
        if a.etapa=='redigir':
            from academic_pipeline import scientific_writing
            if a.executar:
                if not w.seal.is_file(): raise ValueError('Rodada sem vínculo')
                with w.lock():
                    result=scientific_writing.run(w,a)
            else: result=scientific_writing.run(w,a)
            print(json.dumps(result,ensure_ascii=False,indent=2));return 0
        if a.etapa in normative.STAGES:
            if a.executar:
                with w.lock(): result=normative.run(w,a)
            else: result=normative.run(w,a)
            print(json.dumps(result,ensure_ascii=False,indent=2));return 0
        if a.etapa in ('revisar-corpus','aprovar-corpus','corpus'):
            from academic_pipeline import scientific_corpus
            if a.executar:
                if not w.seal.is_file(): raise ValueError('Rodada sem vínculo')
                with w.lock(): result=scientific_corpus.run(w,a)
            else: result=scientific_corpus.run(w,a)
            print(json.dumps(result,ensure_ascii=False,indent=2));return 0
        if a.etapa=='estado': print(json.dumps(w.state(),ensure_ascii=False,indent=2));return 0
        if a.etapa=='balanco': print(json.dumps(w.balance(),ensure_ascii=False,indent=2));return 0
        if not a.executar:
            command,info=w.command(a)
            if info is not None: print(json.dumps(info,ensure_ascii=False,indent=2));return 0
            # Os adaptadores têm diagnósticos próprios, sem rede ou escrita.
            return _run_adapter(command,check=False).returncode
        # Validar a intenção antes de criar qualquer diretório.
        w.command(a)
        with w.lock():
            command,_=w.command(a)
            if a.etapa=='avaliar': w.evaluation_binding(create=True)
            if a.etapa in ('avaliar','sintetizar'):
                # Inicializar antes de gravar fingerprints nos adaptadores.
                # Diagnósticos e etapas anteriores continuam sem criar cache.
                store=w.checkpoint_for(a.etapa)
                store.mkdir(mode=0o700,parents=False,exist_ok=True)
                w.checkpoint_store()
            if w.budget and a.etapa in budget.STAGES:
                w.budget.initialize()
                env=os.environ.copy()
                env[budget.ENV]=json.dumps({'root':str(w.budget_root),'policy':str(w.budget_path),'sha':w.budget.sha,'stage':a.etapa})
                result=_run_adapter(command,check=False,env=env)
            else:
                result=_run_adapter(command,check=False)
            return result.returncode
    except (ValueError,OSError,KeyError,TypeError) as e:
        print('Fluxo científico recusado: '+str(e),file=sys.stderr);return 2

if __name__=='__main__': sys.exit(main())
