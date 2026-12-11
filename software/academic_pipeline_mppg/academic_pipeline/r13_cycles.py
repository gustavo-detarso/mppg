"""Persistent correction on prepared native sources. Closed local transcript transport only.
Never invokes a provider, authorizes evidence, or writes a publishable article.
"""
from __future__ import annotations
import hashlib, json, os, tempfile, fcntl, stat
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from collections import Counter
from . import scientific_budget as budget
from .scientific_autocorrection import continuity as c, evidence_contract as e, writing_preview as wp
from .scientific_autocorrection.memoria_corretiva import Memory
from .scientific_autocorrection.progress_bridge import ProgressBridge
from .scientific_autocorrection.ponte_ia import canonical, sha
from .scientific_autocorrection import systematized as r09

VERSION='r13g3c-v1'
NATURE='CORRECAO_NATIVA_OFFLINE_NAO_HOMOLOGADA'

def raw_pinned(path, pin):
    p=Path(path).expanduser().absolute()
    e.require(e.sha(pin) and not any(x.is_symlink() for x in (p,*p.parents)) and p.is_file(),'Arquivo ou pin inválido')
    raw=p.read_bytes();e.require(hashlib.sha256(raw).hexdigest()==pin,'Arquivo divergente do pin');return raw

def load_transcript(path,pin,report):
    raw=raw_pinned(path,pin); e.require(len(raw)<=10_000_000,'Transcrição excessiva')
    t=r09.json_object(raw);e.exact(t,'versao natureza preparacao_sha256 respostas')
    e.require(type(t['versao']) is int and t['versao']==1 and t['natureza']=='RESPOSTAS_OFFLINE_NAO_AUTENTICADAS' and t['preparacao_sha256']==e.digest(report),'Transcrição incompatível com a preparação')
    e.require(type(t['respostas']) is list,'Respostas inválidas')
    for r in t['respostas']:
        e.exact(r,'etapa requisicao_sha256 resposta');e.require(r['etapa'] in ('avaliar','auditar') and e.sha(r['requisicao_sha256']) and type(r['resposta']) is dict,'Resposta offline inválida')
    return t

def scope(report):return {'tipo':'PROJETO','nome':'R13_OFFLINE_'+e.digest(report)}

def session(root,report,inputs,ledger,pin):
    e.require(all(not x['plans'] for x in inputs),'Correção requer preparação inicial; replay histórico não é aprovação')
    s=c.Session(root,[x['bundle'] for x in inputs],scope(report),ledger)
    # Identity binds the full response file without affecting the scientific scope or lot IDs.
    s.identity['transcricao_sha256']=pin
    return s

class TranscriptClient:
    """No SDK, socket, credentials or external callable. Each request is hash-bound."""
    base_url='https://api.openai.com/v1'  # interface compatibility only; no HTTP implementation
    def __init__(self,rows,start):
        self.rows=rows;self.index=start;self.chat=NS(completions=NS(create=self.create))
    def with_options(self,**kw):
        e.require(kw=={'max_retries':0},'Reenvio vedado');return self
    def create(self,**kw):
        e.require(self.index<len(self.rows),'Transcrição esgotada')
        r=self.rows[self.index];p=json.loads(kw['messages'][1]['content']);stage='avaliar' if 'unidades' in p else 'auditar'
        e.require(stage==r['etapa'] and sha(canonical(kw))==r['requisicao_sha256'],'Requisição não corresponde à transcrição')
        self.index+=1
        # Units explicitly synthetic; not estimates of provider usage.
        return NS(id=f'offline-{self.index}',usage=NS(prompt_tokens=100,completion_tokens=40,total_tokens=140),choices=[NS(finish_reason='stop',message=NS(content=canonical(r['resposta']),refusal=None))])

@contextmanager
def runtime_lock(root):
    fd=os.open(root/'runtime.lock',os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    try:
        st=os.fstat(fd);e.require(stat.S_ISREG(st.st_mode) and st.st_uid==os.geteuid() and not st.st_mode&0o077,'Lock runtime inseguro')
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);yield
    finally:os.close(fd)

def run(config,report,inputs,*,transcript,transcript_sha,root,initialize=False,pause_after=None,check_writing=False,inspect_only=False):
    from .r13_config import inspect_config
    import tomllib
    config=Path(config).expanduser().absolute();project=config.parent.resolve(strict=True)
    cfg=tomllib.loads(config.read_text());r=inspect_config(cfg,project)
    e.require(r['politica_sha256']==report['politica_sha256'] and hashlib.sha256(config.read_bytes()).hexdigest()==report['config_sha256'],'Configuração divergente')
    e.require(bool(inputs) and len(inputs)==len(report['documentos']) and {x['bundle']['documento']:e.digest(x['packet']) for x in inputs}=={x['documento']:x['hash_pacote'] for x in report['documentos']},'Contexto de preparação divergente')
    for x in inputs:e.verify_packet(x['bundle'],x['packet'],report['metodo'],report['protocolo_sha256'],x['plans'])
    original_policy=project/cfg['motor_cientifico']['politica_orcamento']
    policy_raw=raw_pinned(original_policy,report['politica_sha256'])
    t=load_transcript(transcript,transcript_sha,report)
    root=Path(root).expanduser().absolute()
    e.require(root.parent.is_dir() and not any(x.is_symlink() for x in (root,*root.parents)) and not root.resolve().is_relative_to(project) and not project.is_relative_to(root.resolve()),'Sessão deve estar fora do projeto, sem links')
    e.require(not Path(transcript).expanduser().resolve().is_relative_to(root.resolve()),'Transcrição deve estar fora da sessão')
    e.require(pause_after is None or type(pause_after) is int and pause_after>0,'Pausa inválida')
    e.require(not inspect_only or not initialize and pause_after is None,'Inspeção não inicia nem avança sessão')
    if initialize:
        root.mkdir(mode=0o700) # exclusive; existing dirs refused
        fd=os.open(root/'politica_simulacao.json',os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'wb') as f:f.write(policy_raw);f.flush();os.fsync(f.fileno())
    c.private_dir(root)
    with runtime_lock(root):
        return _run_locked(report,inputs,transcript,transcript_sha,root,initialize,pause_after,check_writing,t,policy_raw,original_policy,inspect_only)

def _run_locked(report,inputs,transcript,transcript_sha,root,initialize,pause_after,check_writing,t,policy_raw,original_policy,inspect_only):
    policy=root/'politica_simulacao.json';c.private_file(policy);e.require(policy.read_bytes()==policy_raw,'Política da sessão divergente')
    ledger=budget.Ledger(root/'ledger_simulado',policy,report['politica_sha256'])
    if initialize:ledger.initialize()
    s=session(root,report,inputs,ledger,transcript_sha)
    if initialize:s.initialize()
    initial=s.inspect();calls=ledger._read()['calls'];n=len(calls)
    e.require(n<=len(t['respostas']) and all(x['stage']==y['etapa'] and x['request_sha256']==y['requisicao_sha256'] for x,y in zip(calls,t['respostas'])),'Histórico de chamadas divergente da transcrição')
    remaining=len(t['respostas'])-n
    if not inspect_only and remaining>=2 and any(x['status']=='PENDENTE' for x in initial['fila']):
        client=TranscriptClient(t['respostas'],n)
        logdir=Path(tempfile.mkdtemp(prefix='invocacao-',dir=root))
        bridge=ProgressBridge(budget,client,ledger,logdir/'chamadas.jsonl',transport='TRANSPORTE_SIMULADO',session_limit=remaining)
        state=s.run(bridge,pause_after=pause_after)
        e.require(client.index==ledger.status()['chamadas'],'Consumo offline divergente')
    else:state=initial
    e.require(s.inspect()==state,'Checkpoint não reproduzível')
    records=dict(Memory(s.db).records()); plans={k:[] for k in s.bundles}
    for x in state['lotes']:plans[x['documento']].append(records[x['lote']]['plano'])
    corrected=[];docs=[]
    for x in inputs:
        b=x['bundle'];k=b['documento']; pp=plans[k]
        packet=e.prepare(b,report['metodo'],report['protocolo_sha256'],pp)
        e.require(e.replay(b,pp)==state['estados'][k],'Estado corrigido divergente da projeção')
        corrected.append({'bundle':b,'packet':packet,'plans':pp})
        docs.append({'documento':k,'candidatos':len(packet['evidencias']),'hash_pacote':e.digest(packet)})
    ls=ledger.status();counts=dict(sorted(Counter(x['status'] for x in state['fila']).items()))
    result={'versao':VERSION,'natureza':NATURE,'preparacao_sha256':e.digest(report),'transcricao_sha256':transcript_sha,'documentos':docs,'candidatos_antes':report['candidatos_total'],'candidatos_depois':sum(x['candidatos'] for x in docs),'ocorrencias':counts,'lotes':len(state['lotes']),'chamadas_simuladas_sessao':ls['chamadas']-n,'chamadas_simuladas_total':ls['chamadas'],'tokens_simulados':ls['tokens_comprometidos'],'respostas_nao_consumidas':len(t['respostas'])-ls['chamadas'],'reservas_pendentes':ls['pendentes'],'hash_estados':e.digest(state['estados']),'bloqueios':report['bloqueios'],'autorizadas_para_redacao':0,'handoff_nativo':False,'autorizacao_real':False,'chamadas_api':0,'geracao_disponivel':False}
    if check_writing:
        e.require(all(x['status']==c.ACCEPTED for x in state['fila']) and result['respostas_nao_consumidas']==0,'Correção local pendente; consumo diagnóstico recusado')
        specs=[];responses={}
        for i,x in enumerate(corrected):
            ids=[y['id_evidencia'] for y in x['packet']['evidencias']]
            if not ids:continue
            sid=f'diagnostico_{i+1}';specs.append({'id':sid,'evidencias':ids})
            responses[sid]={'paragrafos':[{'texto':wp.MARKER,'evidencias':[eid],'natureza_afirmacao':'NAO_DECLARADA'} for eid in ids]}
        sel=wp.selection(corrected,report['metodo'],report['protocolo_sha256'],specs)
        result['consumo_redacao_sintetica']=wp.native_diagnostic(corrected,report['metodo'],report['protocolo_sha256'],specs,sel,responses)
    if check_writing:
        wr=result['consumo_redacao_sintetica'];e.require(wr['evidencias_distintas']==result['candidatos_depois'] and wr['paragrafos']==result['candidatos_depois'] and wr['autorizadas_para_redacao']==0 and wr['handoff_nativo'] is False,'Consumo diagnóstico divergente')
    e.require(raw_pinned(original_policy,report['politica_sha256'])==policy_raw,'Política original alterada')
    load_transcript(transcript,transcript_sha,report)
    return result,[x['packet'] for x in corrected]
