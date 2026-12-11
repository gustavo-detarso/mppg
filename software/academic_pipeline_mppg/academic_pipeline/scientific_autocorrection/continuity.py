"""Checkpoint experimental, offline. Não promove evidências nem reusa lotes automaticamente.
Uma sessão exclusiva por diretório; interrupção em voo é fail-closed.
"""
import json, os, fcntl, stat, sqlite3
from pathlib import Path
from contextlib import contextmanager, closing
from copy import deepcopy
from .adapter import validate_bundle
from .revisao_semantica import digest, require, verify_state
from .memoria_corretiva import Memory, scope_check
from .motor_autonomo import detect, validate_problem
from .motor_progress import run_case
from .progress_bridge import ProgressBridge
from .budget_qualidade import atomic

VERSION='r13f-3a-v1'
ACCEPTED='CANDIDATO_REVISADO_NAO_HOMOLOGADO'

def private_dir(root):
    root=Path(root).absolute()
    require(not any(p.is_symlink() for p in (root,*root.parents)),'Symlink no checkpoint')
    s=root.stat(); require(stat.S_ISDIR(s.st_mode) and s.st_uid==os.geteuid() and not s.st_mode&0o077,'Diretório privado obrigatório')
    return root

def private_file(p):
    s=p.lstat(); require(stat.S_ISREG(s.st_mode) and s.st_uid==os.geteuid() and not s.st_mode&0o077,'Arquivo privado obrigatório')

class Session:
    def __init__(self,root,bundles,scope,ledger):
        self.root=private_dir(root); scope_check(scope)
        require(scope['tipo']=='PROJETO','Escopo de projeto obrigatório')
        self.scope=deepcopy(scope); self.ledger=ledger; self.bundles={}
        for b in bundles:
            validate_bundle(b); require(b['documento'] not in self.bundles,'Documento duplicado')
            self.bundles[b['documento']]=deepcopy(b)
        require(bool(self.bundles),'Corpus vazio')
        self.identity={'escopo':self.scope,'documentos':{k:digest(b) for k,b in self.bundles.items()},'politica_sha256':ledger.sha,'ledger':str(ledger.root),'natureza':'SIMULACAO_OFFLINE'}
        self.path=self.root/'checkpoint.json'; self.db=self.root/'memoria.sqlite3'
    @contextmanager
    def lock(self):
        fd=os.open(self.root/'sessao.lock',os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
        try:
            s=os.fstat(fd); require(stat.S_ISREG(s.st_mode) and s.st_uid==os.geteuid() and not s.st_mode&0o077,'Lock inseguro')
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB); yield
        finally: os.close(fd)
    def _save(self,body): atomic(self.path,body)
    def _read(self):
        private_file(self.path); env=json.loads(self.path.read_text()); body=env['body']
        # Budget atomic usa a mesma serialização canônica de digest do executor.
        from .budget_qualidade import digest as sha, canonical
        require(env['sha256']==sha(canonical(body)) and body['versao']==VERSION and body['identidade']==self.identity,'Checkpoint divergente')
        return body
    def _ledger(self):
        s=self.ledger.status(); require(s['pendentes']==0 and s['reservas_excedidas']==0,'Ledger exige conciliação'); return s
    def _enqueue(self,body,doc,problem):
        validate_problem(body['estados'][doc],problem)
        ident=digest([doc,problem['tipo'],problem['ids']]);
        if any(x['id']==ident for x in body['fila']): return False
        body['fila'].append({'id':ident,'documento':doc,'problema':deepcopy(problem),'status':'PENDENTE','relatorio':None}); return True
    def initialize(self,manual=()):
        with self.lock():
            require(not self.path.exists() and not self.db.exists() and not self.path.is_symlink() and not self.db.is_symlink(),'Sessão já existente')
            ls=self._ledger(); require(ls['chamadas']==0,'Ledger novo dedicado obrigatório')
            body={'versao':VERSION,'identidade':self.identity,'estados':{k:deepcopy(b['estado']) for k,b in self.bundles.items()},'fila':[],'lotes':[],'em_voo':None,'ledger_sha':ls['ledger_body_sha256']}
            for k,b in sorted(self.bundles.items()):
                for p in detect(b['estado']): self._enqueue(body,k,p)
            for k,p in manual: self._enqueue(body,k,p)
            # Diretório privado; restringe a permissão do banco mesmo com umask externo permissivo.
            fd=os.open(self.db,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600); os.close(fd)
            Memory(self.db); self._save(body)
            return deepcopy(body)
    def _verified(self):
        body=self._read(); require(body['em_voo'] is None,'Interrupção em voo; conciliação manual obrigatória')
        ls=self._ledger(); require(ls['ledger_body_sha256']==body['ledger_sha'],'Ledger divergente do checkpoint')
        private_file(self.db)
        with closing(sqlite3.connect(self.db.resolve().as_uri()+'?mode=ro',uri=True)) as db:
            require(db.execute('PRAGMA integrity_check').fetchone()[0]=='ok','SQLite inconsistente')
            require(db.execute("SELECT v FROM meta WHERE k='version'").fetchone()==('r13d-1',),'Versão de memória divergente')
            require(db.execute('SELECT count(*) FROM reversals').fetchone()[0]==0,'Reversão externa não conciliada')
        m=Memory(self.db); records=dict(m.records()); require(set(records)=={x['lote'] for x in body['lotes']},'Memória divergente do checkpoint')
        states={k:deepcopy(b['estado']) for k,b in self.bundles.items()}
        for x in body['lotes']:
            doc=x['documento']; b=self.bundles[doc]; p=records[x['lote']]
            require(p['origem']=='SIMULACAO_OFFLINE','Origem de memória incompatível')
            states[doc]=m.replay(x['lote'],b['paginas'],b['baseline'],states[doc],self.scope)
        require(states==body['estados'],'Estado não reproduzível')
        require(len({x['id'] for x in body['fila']})==len(body['fila']),'Fila duplicada')
        for x in body['fila']:
            require(x['id']==digest([x['documento'],x['problema']['tipo'],x['problema']['ids']]),'Identidade de ocorrência divergente')
            if x['status']==ACCEPTED:
                require(any(l['ocorrencia']==x['id'] for l in body['lotes']),'Correção sem lote')
        return body,m
    def inspect(self):
        with self.lock(): return deepcopy(self._verified()[0])
    def run(self,bridge,*,pause_after=None):
        require(type(bridge) is ProgressBridge and bridge.transport=='TRANSPORTE_SIMULADO' and bridge.ledger is self.ledger,'Bridge offline vinculado obrigatório')
        require(pause_after is None or type(pause_after) is int and pause_after>0,'Pausa inválida')
        with self.lock():
            body,m=self._verified(); count=0
            while True:
                item=next((x for x in body['fila'] if x['status']=='PENDENTE'),None)
                if item is None or (pause_after is not None and count>=pause_after) or bridge.remaining()<2: return deepcopy(body)
                k=item['documento']; b=self.bundles[k]; state=body['estados'][k]; p=item['problema']
                try: validate_problem(state,p)
                except ValueError:
                    item['status']='ALVO_OBSOLETO_REQUER_REVISAO'; self._save(body); count+=1; continue
                body['em_voo']=item['id']; self._save(body)
                candidate,report=run_case(b['paginas'],b['baseline'],state,p,self.scope,m,bridge.plan,bridge.review,bridge,origin='SIMULACAO_OFFLINE',transport='TRANSPORTE_SIMULADO')
                verify_state(b['paginas'],b['baseline'],candidate)
                require(report['aprovacao_semantica'] is False and not any(u['aprovada'] for u in candidate['unidades']),'Promoção indevida')
                if report['status']==ACCEPTED:
                    lots=[e['id_lote'] for e in report['eventos'] if e['evento']=='CANDIDATO_REGISTRADO']; require(len(lots)==1,'Lote ausente')
                    require(m.replay(lots[0],b['paginas'],b['baseline'],state,self.scope)==candidate,'Replay divergente')
                    body['lotes'].append({'documento':k,'ocorrencia':item['id'],'lote':lots[0]}); body['estados'][k]=candidate
                    for new in detect(candidate): self._enqueue(body,k,new)
                else: require(candidate==state,'Alteração em ciclo bloqueado')
                item['status']=report['status']; item['relatorio']=report
                # Se a chamada deixou reserva pendente, preserva o checkpoint em voo.
                body['ledger_sha']=self._ledger()['ledger_body_sha256']; body['em_voo']=None; self._save(body); count+=1
