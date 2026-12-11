"""Candidato R13-E.3: orçamento v1/v2, limites globais opcionais em v2. Valores inteiros em microdólares (USD).
Reservas conservadoras locais, não garantia de faturamento do provedor.
"""
from __future__ import annotations
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import uuid
import sys
import argparse
from types import SimpleNamespace
from datetime import datetime, timezone

ENV = 'MPPG_SCIENTIFIC_BUDGET_CONTEXT'
FIELDS = {'versao','modelo','limite_tokens','limite_micro_usd','limite_chamadas','max_completion_tokens','entrada_micro_usd_por_milhao','saida_micro_usd_por_milhao'}
STAGES = {'pretriagem','avaliar','sintetizar','redigir','auditar'}
HEX = re.compile(r'[a-f0-9]{64}\Z')

class BudgetError(ValueError): pass

def need(condition, message):
    if not condition: raise BudgetError(message)

def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')

def digest(data): return hashlib.sha256(data).hexdigest()

def integer(value, minimum=0): return type(value) is int and minimum <= value <= 10**15

def load_policy(path, expected=None):
    raw=Path(path).read_bytes(); h=digest(raw)
    need(expected is None or h==expected,'Política de orçamento alterada')
    p=json.loads(raw)
    need(isinstance(p,dict) and set(p)==FIELDS,'Campos de orçamento inválidos')
    need(type(p['versao']) is int and p['versao'] in (1,2),'Versão de orçamento inválida')
    need(isinstance(p['modelo'],str) and bool(p['modelo'].strip()),'Modelo obrigatório')
    for k in FIELDS-{'versao','modelo'}:
        if p['versao']==2 and k in {'limite_tokens','limite_micro_usd','limite_chamadas'} and p[k] is None: continue
        need(integer(p[k],1),'Limite/tarifa inteira positiva obrigatória: '+k)
    need(p['limite_tokens'] is None or p['max_completion_tokens']<=p['limite_tokens'],'Limite de saída maior que orçamento total')
    return p,h

def remaining(limit, used):
    return None if limit is None else max(0,limit-used)

def cost(p, inp, out):
    return (inp*p['entrada_micro_usd_por_milhao']+out*p['saida_micro_usd_por_milhao']+999999)//1000000

def estimate(kwargs):
    # Chat textual/JSON schema: bytes UTF-8 + margem de protocolo. Não é tokenizador exato.
    need(isinstance(kwargs.get('messages'),list),'Somente chamadas textuais são suportadas')
    for msg in kwargs['messages']:
        need(isinstance(msg,dict) and isinstance(msg.get('content'),str),'Conteúdo não textual não suportado')
    need(set(kwargs)<= {'model','messages','temperature','response_format','max_completion_tokens','max_tokens'},'Parâmetro de chamada fora do contrato de orçamento')
    return len(canonical(kwargs))+512

def atomic(path, body):
    fd,name=tempfile.mkstemp(prefix='.ledger-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(canonical({'body':body,'sha256':digest(canonical(body))})+b'\n'); f.flush(); os.fsync(f.fileno())
        os.replace(name,path)
        d=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try: os.fsync(d)
        finally: os.close(d)
    finally:
        Path(name).unlink(missing_ok=True)

def now(): return datetime.now(timezone.utc).isoformat()

class Ledger:
    def __init__(self, root, policy_path, policy_sha):
        self.root=Path(root).absolute(); self.policy_path=Path(policy_path).absolute()
        need(not any(x.is_symlink() for p in (self.root,self.policy_path) for x in (p,*p.parents)),'Link simbólico recusado no orçamento')
        self.policy,self.sha=load_policy(self.policy_path,policy_sha)
        self.path=self.root/'ledger.json'; self.lock=self.root/'ledger.lock'
        if self.root.exists():
            s=self.root.stat();need(stat.S_ISDIR(s.st_mode) and s.st_uid==os.geteuid() and not s.st_mode&0o077,'Diretório de orçamento deve ser privado (0700)')
        for p in (self.path,self.lock):
            if p.exists() or p.is_symlink():
                s=p.lstat();need(stat.S_ISREG(s.st_mode) and s.st_uid==os.geteuid() and not s.st_mode&0o077,'Arquivo de orçamento inseguro')

    def _read(self):
        e=json.loads(self.path.read_text(encoding='utf-8')); b=e['body']
        need(e['sha256']==digest(canonical(b)),'Ledger alterado ou corrompido')
        need(b['policy_sha256']==self.sha and b['policy']==self.policy,'Política diferente da vinculada ao projeto')
        need(isinstance(b['calls'],list),'Ledger inválido')
        return b

    def _empty(self): return {'versao':1,'policy_sha256':self.sha,'policy':self.policy,'calls':[]}

    @contextmanager
    def transaction(self, initialize=False):
        self.root.mkdir(mode=0o700,parents=False,exist_ok=True)
        # A presença do lock sem ledger é um estado ambíguo. Não recriar silenciosamente.
        try: fd=os.open(self.lock,os.O_CREAT|os.O_EXCL|os.O_RDWR|os.O_NOFOLLOW,0o600); created=True
        except FileExistsError: fd=os.open(self.lock,os.O_RDWR|os.O_NOFOLLOW); created=False
        with os.fdopen(fd,'r+') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            load_policy(self.policy_path,self.sha)
            if self.path.exists(): b=self._read()
            else:
                need(created and initialize,'Ledger ausente: restaure o registro original')
                b=self._empty();atomic(self.path,b)
            yield b

    def initialize(self):
        with self.transaction(initialize=True): pass

    def totals(self,b):
        rows=b['calls']; inp=out=money=actual_in=actual_out=actual_money=pending=violations=0
        by_stage={}
        for r in rows:
            confirmed=r['status']=='confirmado'
            i,o=(r['input'],r['output']) if confirmed else (r['reserve_input'],r['reserve_output'])
            c=cost(self.policy,i,o); inp+=i;out+=o;money+=c
            if confirmed: actual_in+=i;actual_out+=o;actual_money+=c
            else: pending+=1
            violations+=int(r.get('excedeu_reserva',False))
            s=by_stage.setdefault(r['stage'],{'chamadas':0,'tokens_comprometidos':0,'micro_usd_comprometidos':0})
            s['chamadas']+=1;s['tokens_comprometidos']+=i+o;s['micro_usd_comprometidos']+=c
        return {'chamadas':len(rows),'input_confirmado':actual_in,'output_confirmado':actual_out,'micro_usd_estimados_confirmados':actual_money,'tokens_comprometidos':inp+out,'micro_usd_comprometidos':money,'pendentes':pending,'reservas_excedidas':violations,'tokens_restantes':remaining(self.policy['limite_tokens'],inp+out),'micro_usd_restantes':remaining(self.policy['limite_micro_usd'],money),'por_etapa':by_stage}

    def status(self):
        # Leitura atômica, sem criação de diretórios/locks.
        if self.path.exists(): b=self._read()
        else:
            need(not self.root.exists(),'Diretório de orçamento sem ledger: investigar')
            b=self._empty()
        return {'policy_sha256':self.sha,'ledger_body_sha256':digest(canonical(b)),'politica':self.policy,**self.totals(b),'chamadas_pendentes':[{'id':r['id'],'stage':r['stage'],'started':r['started'],'reserve_input':r['reserve_input'],'reserve_output':r['reserve_output']} for r in b['calls'] if r['status']=='pendente']}

    def reserve(self,stage,kwargs,*,expected_body_sha=None):
        need(stage in STAGES,'Etapa fora do escopo')
        need(kwargs.get('model')==self.policy['modelo'],'Modelo não autorizado pelo orçamento')
        need('max_tokens' not in kwargs,'max_tokens legado não suportado neste contrato')
        limit=kwargs.get('max_completion_tokens',self.policy['max_completion_tokens'])
        need(integer(limit,1),'Limite de saída inválido')
        if self.policy['versao']==2:
            need(limit<=self.policy['max_completion_tokens'],'Saída solicitada excede capacidade configurada; replanejar sem truncar')
        kwargs['max_completion_tokens']=min(limit,self.policy['max_completion_tokens'])
        i,o=estimate(kwargs),kwargs['max_completion_tokens']
        with self.transaction() as b:
            need(expected_body_sha is None or digest(canonical(b))==expected_body_sha,'Ledger mudou antes da reserva')
            t=self.totals(b)
            need(not t['pendentes'] and not t['reservas_excedidas'],'Consumo indeterminado ou reserva excedida; revisão explícita necessária')
            need(self.policy['limite_chamadas'] is None or t['chamadas']<self.policy['limite_chamadas'],'Limite de chamadas atingido')
            need(t['tokens_restantes'] is None or i+o<=t['tokens_restantes'],'Orçamento de tokens insuficiente para reserva')
            need(t['micro_usd_restantes'] is None or cost(self.policy,i,o)<=t['micro_usd_restantes'],'Orçamento monetário insuficiente para reserva')
            key=uuid.uuid4().hex
            b['calls'].append({'id':key,'stage':stage,'status':'pendente','started':now(),'model':kwargs['model'],'request_sha256':digest(canonical(kwargs)),'reserve_input':i,'reserve_output':o})
            atomic(self.path,b)
        print(f'[MPPG orçamento] Reserva {stage}: entrada estimada {i}, saída máxima {o}, custo nominal máximo estimado {cost(self.policy,i,o)} micro-USD.',file=sys.stderr,flush=True)
        return key

    def settle(self,key,response):
        usage=getattr(response,'usage',None)
        i=getattr(usage,'prompt_tokens',None);o=getattr(usage,'completion_tokens',None);t=getattr(usage,'total_tokens',None)
        need(integer(i) and integer(o) and integer(t) and i+o==t,'Uso ausente ou inconsistente; reserva mantida')
        with self.transaction() as b:
            r=next(r for r in b['calls'] if r['id']==key)
            need(r['status']=='pendente','Reserva já encerrada')
            exceeded=i>r['reserve_input'] or o>r['reserve_output']
            r.update(status='confirmado',input=i,output=o,finished=now(),excedeu_reserva=exceeded,origem_uso='API',response_id=str(getattr(response,'id','') or ''))
            atomic(self.path,b)
        # O retorno válido pode ser salvo no checkpoint; chamadas futuras bloqueadas.

    def reconcile(self, key, expected_body_sha, inp, out, reason, responsible):
        """Conciliação declarada pelo operador após conferir a cobrança. Nunca chama API."""
        need(integer(inp) and integer(out),'Tokens informados inválidos')
        need(isinstance(reason,str) and bool(reason.strip()) and isinstance(responsible,str) and bool(responsible.strip()),'Justificativa e responsável obrigatórios')
        with self.transaction() as b:
            need(digest(canonical(b))==expected_body_sha,'Ledger mudou; confira novamente')
            r=next((r for r in b['calls'] if r['id']==key),None)
            need(r is not None and r['status']=='pendente','Somente reserva pendente pode ser conciliada')
            r.update(status='confirmado',input=inp,output=out,finished=now(),excedeu_reserva=inp>r['reserve_input'] or out>r['reserve_output'],origem_uso='DECLARACAO_HUMANA',justificativa=reason,responsavel=responsible)
            atomic(self.path,b)

class BudgetClient:
    """Superfície restrita a chat.completions.create; sem fallback de SDK."""
    def __init__(self,client,ledger,stage):
        self.client=client.with_options(max_retries=0);self.ledger=ledger;self.stage=stage
        self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))
    def with_options(self,**kwargs):
        need(kwargs=={'max_retries':0},'Opções do cliente fora do contrato');return self
    def create(self,**kwargs):
        key=self.ledger.reserve(self.stage,kwargs)
        response=self.client.chat.completions.create(**kwargs)
        self.ledger.settle(key,response)
        return response

def wrap_from_context(client, model, context):
    if not context: return client
    d=json.loads(context)
    need(set(d)=={'root','policy','sha','stage'} and d['stage'] in STAGES and HEX.fullmatch(d['sha']),'Contexto orçamentário inválido')
    ledger=Ledger(d['root'],d['policy'],d['sha'])
    need(model==ledger.policy['modelo'],'Modelo efetivo divergente')
    # Tarifas são fornecidas pelo usuário; restringir a origem oficial nesta versão.
    need(str(client.base_url).rstrip('/')=='https://api.openai.com/v1','Endpoint não coberto pela política orçamentária')
    return BudgetClient(client,ledger,d['stage'])


def main(argv=None):
    p=argparse.ArgumentParser(description='Conferência e conciliação manual do orçamento científico; sem API.')
    p.add_argument('--projeto',type=Path,required=True);p.add_argument('--politica',required=True)
    sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('estado')
    r=sub.add_parser('reconciliar');r.add_argument('--id',required=True);r.add_argument('--confirmar-ledger-sha256',required=True);r.add_argument('--entrada',type=int,required=True);r.add_argument('--saida',type=int,required=True);r.add_argument('--justificativa',required=True);r.add_argument('--responsavel',required=True);r.add_argument('--confirmo-conferencia-cobranca',action='store_true',required=True)
    a=p.parse_args(argv)
    try:
        from academic_pipeline.scientific_workflow import safe
        root=a.projeto.resolve(strict=True);policy=safe(root,a.politica);ledger=Ledger(safe(root,'cientifico/.orcamento'),policy,load_policy(policy)[1])
        if a.action=='reconciliar':
            need(ledger.path.is_file(),'Ledger não existe')
            ledger.reconcile(a.id,a.confirmar_ledger_sha256,a.entrada,a.saida,a.justificativa,a.responsavel)
        print(json.dumps(ledger.status(),ensure_ascii=False,indent=2));return 0
    except (ValueError,OSError,KeyError,TypeError) as e:
        print('Orçamento recusado: '+str(e),file=sys.stderr);return 2

if __name__=='__main__': sys.exit(main())
