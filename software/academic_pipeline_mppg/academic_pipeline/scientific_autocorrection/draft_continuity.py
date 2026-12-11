"""R13-F.4B — durable rehearsal of iterative selective editing, exclusively offline.
Journal replays the F4A validators; it is not an academic approval or live gateway.
"""
import json, os, fcntl, stat
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from . import draft_correction as f, evidence_contract as e
from .continuity import private_dir, private_file
from .budget_qualidade import atomic, canonical, digest
from app_bundle.scripts.pipeline import scientific_provenance as p

VERSION='r13f-4b-v1'
DONE='CANDIDATO_LOCAL_REAUDITADO_AUDITORIA_GLOBAL_PENDENTE'
BLOCK='BLOQUEADO_ESTAGNACAO_LOCAL'
ACTIVE='CORRECAO_LOCAL_PENDENTE'


def outstanding(report):
    return sorted(k for k,v in f.rows(report).items() if v['classificacao']!='SUSTENTADO')


def replay(events):
    d,t=f.fixture(); r=None; rejected=0; accepted=0; seen=set(); status=ACTIVE
    for n,event in enumerate(events):
        e.require(status==ACTIVE,'Eventos após estado terminal')
        if n==0:
            e.exact(event,'tipo resposta'); e.require(event['tipo']=='AUDITORIA_INICIAL','Auditoria inicial ausente')
            r=f.report(d,t,event['resposta'])
        else:
            e.exact(event,'tipo alteracoes resposta'); e.require(event['tipo']=='RODADA','Evento inválido')
            plan=f.propose(d,t,r,event['alteracoes'])
            key=p.digest(sorted((x['paragrafo_id'],x['texto']) for x in plan['alteracoes']))
            result=f.reaudited(d,t,r,plan,event['resposta'])
            if result['estado']=='CANDIDATO_REAUDITADO_NAO_HOMOLOGADO':
                d,t,r=result['documento'],result['rastreabilidade'],result['relatorio']; accepted+=1; rejected=0; seen.clear()
            else:
                rejected+=1
                if key in seen or rejected>=3: status=BLOCK
                seen.add(key)
        if r is not None and not outstanding(r): status=DONE
    return {'documento':d,'rastreabilidade':t,'relatorio':r,'pendentes':outstanding(r) if r is not None else None,'estado':status,'rodadas_aceitas':accepted,'falhas_consecutivas':rejected,'propostas_rejeitadas':sorted(seen),'autorizadas_para_redacao':0,'handoff_nativo':False}


class Session:
    def __init__(self,root,ledger):
        self.root=private_dir(root); self.ledger=ledger; self.path=self.root/'redacao_checkpoint.json'
        e.require(ledger.policy['modelo']=='simulado','Somente ledger simulado')
        d,t=f.fixture(); self.scope={'natureza':f.NATURE,'entrada':f.identity(d,t),'politica_sha256':ledger.sha,'ledger':str(ledger.root)}
    @contextmanager
    def lock(self):
        fd=os.open(self.root/'redacao.lock',os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
        try:
            s=os.fstat(fd);e.require(stat.S_ISREG(s.st_mode) and s.st_uid==os.geteuid() and not s.st_mode&0o077,'Lock inseguro')
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB); yield
        finally:os.close(fd)
    def _status(self):
        s=self.ledger.status();e.require(not s['pendentes'] and not s['reservas_excedidas'],'Ledger exige conciliação');return s
    def initialize(self):
        with self.lock():
            e.require(not self.path.exists() and not self.path.is_symlink(),'Checkpoint já existente')
            s=self._status();e.require(s['chamadas']==0,'Ledger dedicado vazio obrigatório')
            atomic(self.path,{'versao':VERSION,'escopo':self.scope,'eventos':[],'em_voo':None,'ledger_sha':s['ledger_body_sha256']})
    def _read(self):
        private_file(self.path); env=json.loads(self.path.read_text()); b=env['body'];e.require(env['sha256']==digest(canonical(b)),'Checkpoint adulterado')
        e.exact(b,'versao escopo eventos em_voo ledger_sha'); e.require(b['versao']==VERSION and b['escopo']==self.scope,'Escopo divergente')
        e.require(b['em_voo'] is None,'Interrupção em voo: conciliação obrigatória, sem reenvio')
        s=self._status();e.require(s['ledger_body_sha256']==b['ledger_sha'],'Ledger divergente')
        e.require(type(b['eventos']) is list and s['chamadas']==(2*len(b['eventos'])-1 if b['eventos'] else 0),'Número de chamadas divergente')
        stages=[x['stage'] for x in self.ledger._read()['calls']]; e.require(stages==(['auditar']+['redigir','auditar']*(len(b['eventos'])-1) if b['eventos'] else []),'Etapas divergentes')
        return b,replay(b['eventos'])
    def inspect(self):
        with self.lock():return self._read()[1]
    def step(self,request):
        # The shipped runner provides a closed fixture-only transport. No SDK here.
        with self.lock():
            b,state=self._read()
            if state['estado']!=ACTIVE:return state
            count=self._status()['chamadas']; d,t,r=state['documento'],state['rastreabilidade'],state['relatorio']
            b['em_voo']={'indice':len(b['eventos']),'entrada_sha256':f.identity(d,t)}; atomic(self.path,b)
            if r is None:
                response=request('auditar',{'pacotes':f.packets(d,t),'fase':'INICIAL'})
                event={'tipo':'AUDITORIA_INICIAL','resposta':response}; expected=1
            else:
                response=request('redigir',{'pacotes':f.packets(d,t),'relatorio':r,'pendentes':state['pendentes'],'memoria':deepcopy(b['eventos'][1:]),'fase':'CORRECAO'})
                e.exact(response,'alteracoes'); plan=f.propose(d,t,r,response['alteracoes']); nd,nt=f.candidate(d,t,r,plan)
                answer=request('auditar',{'pacotes':f.selective_packets(nd,nt,plan),'fase':'REAUDITORIA'})
                event={'tipo':'RODADA','alteracoes':response['alteracoes'],'resposta':answer}; expected=2
            result=replay([*b['eventos'],event]); s=self._status();e.require(s['chamadas']==count+expected,'Contabilização divergente')
            b['eventos'].append(deepcopy(event)); b['em_voo']=None;b['ledger_sha']=s['ledger_body_sha256'];atomic(self.path,b)
            return result
