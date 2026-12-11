"""F.3B.1: diagnóstico de interrupção exclusivamente offline, sem reenvio.
O checkpoint, ledger e SQLite são analisados sob lock da sessão. Não há
transação distribuída; estados ambíguos permanecem bloqueados.
"""
from contextlib import closing
from copy import deepcopy
import json, os, sqlite3
from . import budget_qualidade as q
from .continuity import Session, private_file, ACCEPTED
from .memoria_corretiva import features
from .revisao_semantica import apply, digest, require, verify_state, VERSION as EXECUTOR

VERSION='r13f-3b1-v1'


def _inspect(s):
    require(type(s) is Session and s.identity['natureza']=='SIMULACAO_OFFLINE','Somente sessão offline')
    body=s._read(); private_file(s.db); private_file(s.ledger.path)
    q.load_policy(s.ledger.policy_path,s.ledger.sha)
    ledger=s.ledger._read(); calls=ledger['calls']; status=s.ledger.status()
    require(status['ledger_body_sha256']==q.digest(q.canonical(ledger)),'Ledger mudou durante leitura')
    prefixes=[i for i in range(len(calls)+1) if q.digest(q.canonical(dict(ledger,calls=calls[:i])))==body['ledger_sha']]
    require(len(prefixes)==1,'Ledger não descende do checkpoint')
    n=prefixes[0]; extra=calls[n:]
    require(len({r['id'] for r in calls})==len(calls),'Reserva duplicada')
    require(all(r['status']=='confirmado' and not r.get('excedeu_reserva',False) for r in calls[:n]),'Ledger anterior não conciliado')
    with closing(sqlite3.connect(s.db.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        require(db.execute('PRAGMA integrity_check').fetchone()==('ok',),'SQLite inconsistente')
        require(db.execute("SELECT v FROM meta WHERE k='version'").fetchone()==('r13d-1',),'Versão da memória inválida')
        require(db.execute('SELECT count(*) FROM reversals').fetchone()[0]==0,'Reversão externa')
        records={}
        for ident,raw in db.execute('SELECT id,payload FROM batches ORDER BY id'):
            p=json.loads(raw)
            require(digest(p)==ident and p['origem']=='SIMULACAO_OFFLINE' and p['escopo']==s.scope and p['executor']==EXECUTOR and p['versao']=='r13d-1' and p['reuso_automatico'] is False and p['status']=='PENDENTE_VALIDACAO_SEMANTICA','Lote inválido')
            records[ident]=p
    states={k:deepcopy(b['estado']) for k,b in s.bundles.items()}; known=set()
    for x in body['lotes']:
        ident=x['lote']; doc=x['documento']; b=s.bundles[doc]
        require(ident in records and ident not in known,'Lote anterior ausente ou duplicado'); known.add(ident)
        p=records[ident]; require(p['antes']==states[doc],'Contexto de lote divergente')
        result,events=apply(b['paginas'],b['baseline'],states[doc],p['plano'],origin=p['origem'])
        require(result==p['depois'] and events==p['eventos'] and p['assinaturas']==[features(states[doc],o) for o in p['plano']['operacoes']],'Replay divergente')
        states[doc]=result
    require(states==body['estados'],'Estados anteriores divergentes')
    queue=body['fila']; ids=[x['id'] for x in queue]
    require(len(ids)==len(set(ids)) and all(x['id']==digest([x['documento'],x['problema']['tipo'],x['problema']['ids']]) for x in queue),'Fila inválida')
    require({x['ocorrencia'] for x in body['lotes']}=={x['id'] for x in queue if x['status']==ACCEPTED},'Vínculo fila/memória divergente')
    orphan=sorted(set(records)-known); inflight=body['em_voo']
    if inflight is None:
        require(not extra and not orphan and not status['pendentes'] and not status['reservas_excedidas'],'Divergência sem ocorrência em voo')
        label='CHECKPOINT_CONSISTENTE'
    else:
        require(len([x for x in queue if x['id']==inflight and x['status']=='PENDENTE'])==1,'Ocorrência em voo inválida')
        if status['pendentes'] or status['reservas_excedidas']: label='BLOQUEADO_CONSUMO_INDETERMINADO_OU_EXCEDIDO'
        elif orphan: label='BLOQUEADO_LOTE_SEM_CHECKPOINT'
        elif extra: label='BLOQUEADO_CONSUMO_CONFIRMADO_SEM_CHECKPOINT'
        else: label='INTERROMPIDO_SEM_EFEITOS_LOCAIS'
    report={'versao':VERSION,'natureza':'SIMULACAO_OFFLINE','status':label,'checkpoint_sha256':digest(body),'ledger_sha256':status['ledger_body_sha256'],'em_voo':inflight,'chamadas_anteriores':n,'chamadas_posteriores':len(extra),'pendentes':status['pendentes'],'reservas_excedidas':status['reservas_excedidas'],'lotes_no_checkpoint':len(known),'lotes_sem_checkpoint':orphan,'reenvio_automatico':False,'autorizacao_api':False}
    return body,report


def inspect(s):
    with s.lock(): return _inspect(s)[1]


def reconcile_no_effects(s, expected, confirmation):
    """Só simulação comprovadamente sem efeitos locais; decisão explícita.
    Não reconcilia consumo ou lotes órfãos, nem autoriza transporte real.
    """
    require(confirmation=='CONFIRMO_RETOMADA_OFFLINE_SEM_EFEITOS','Confirmação explícita obrigatória')
    with s.lock():
        body,report=_inspect(s)
        require(report['status']=='INTERROMPIDO_SEM_EFEITOS_LOCAIS' and digest(report)==expected,'Diagnóstico alterado ou recuperação não permitida')
        backup=s.root/('checkpoint-antes-reconciliacao-'+digest(body)+'.json')
        with os.fdopen(os.open(backup,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600),'wb') as f:
            f.write(s.path.read_bytes()); f.flush(); os.fsync(f.fileno())
        d=os.open(s.root,os.O_RDONLY|os.O_DIRECTORY)
        try: os.fsync(d)
        finally: os.close(d)
        body['em_voo']=None
        body.setdefault('reconciliacoes_offline',[]).append({'diagnostico_sha256':expected,'checkpoint_anterior':report['checkpoint_sha256'],'ocorrencia':report['em_voo'],'decisao':confirmation,'reenvio_automatico':False})
        s._save(body)
        require(_inspect(s)[1]['status']=='CHECKPOINT_CONSISTENTE','Reconciliação divergente')
        return body
