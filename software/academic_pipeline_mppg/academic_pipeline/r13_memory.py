"""Replay diagnóstico explicitamente solicitado; não autoriza reuso nem transporte."""
import hashlib, sqlite3, tempfile
from pathlib import Path
from contextlib import closing
from .scientific_autocorrection import memoria_corretiva as m, evidence_contract as e, systematized as s
from .scientific_autocorrection.revisao_semantica import apply


def read_record(path, expected_sha, lot):
    e.require(e.sha(expected_sha) and e.sha(lot), 'Hash de memória ou lote inválido')
    path=Path(path).expanduser().absolute()
    e.require(path.is_file() and not any(p.is_symlink() for p in (path,*path.parents)), 'Memória ausente ou link simbólico')
    def no_sidecars():
        e.require(not any(Path(str(path)+suffix).exists() or Path(str(path)+suffix).is_symlink() for suffix in ('-wal','-shm','-journal')), 'Memória em uso ou journal não conciliado')
    no_sidecars(); raw=path.read_bytes(); e.require(hashlib.sha256(raw).hexdigest()==expected_sha,'Hash do banco divergente')
    # Consultar exclusivamente cópia privada, nunca inicializar SQLite no original.
    with tempfile.TemporaryDirectory(prefix='r13-memory-') as td:
        copy=Path(td)/'memory.sqlite3'; copy.write_bytes(raw)
        with closing(sqlite3.connect(copy.as_uri()+'?mode=ro&immutable=1',uri=True)) as c:
            e.require(c.execute('PRAGMA integrity_check').fetchall()==[('ok',)],'SQLite inconsistente')
            e.require(c.execute("SELECT v FROM meta WHERE k='version'").fetchall()==[(m.VERSION,)],'Versão de memória divergente')
            e.require(c.execute('SELECT count(*) FROM reversals').fetchone()==(0,), 'Reversões pendentes de conciliação')
            rows=c.execute('SELECT payload FROM batches WHERE id=?',(lot,)).fetchall()
            e.require(len(rows)==1,'Lote ausente ou duplicado')
            p=s.json_object(rows[0][0].encode('utf-8'))
    no_sidecars(); e.require(path.read_bytes()==raw,'Banco alterado durante leitura')
    e.require(e.digest(p)==lot and p['versao']==m.VERSION and p['executor']==m.EXECUTOR and p['reuso_automatico'] is False and p['status']=='PENDENTE_VALIDACAO_SEMANTICA','Contrato de lote divergente')
    return p


def replay_bundle(bundle, spec):
    e.exact(spec,'memoria memoria_sha256 lote escopo documento estado_apos_sha256')
    e.require(bundle['documento']==spec['documento'] and e.sha(spec['estado_apos_sha256']), 'Documento ou estado esperado inválido')
    scope={'tipo':'PROJETO','nome':spec['escopo']}; m.scope_check(scope)
    p=read_record(spec['memoria'],spec['memoria_sha256'],spec['lote'])
    e.require(p['escopo']==scope and p['antes']==bundle['estado'],'Contexto ou escopo divergente')
    e.require(p['origem']=='PROPOSTA_EXTERNA_NAO_VERIFICADA','Origem não elegível para replay histórico real')
    after,events=apply(bundle['paginas'],bundle['baseline'],bundle['estado'],p['plano'],origin=p['origem'])
    e.require(after==p['depois'] and events==p['eventos'] and e.digest(after)==spec['estado_apos_sha256'],'Replay ou estado final divergente')
    e.require(p['assinaturas']==[m.features(bundle['estado'],o) for o in p['plano']['operacoes']],'Assinaturas divergentes')
    plans=[p['plano']]; e.require(e.replay(bundle,plans)==after,'Contrato de evidências divergente')
    return plans, {'natureza':'REPLAY_DIAGNOSTICO_NAO_HOMOLOGADO','documento':bundle['documento'],'lote':spec['lote'],'memoria_sha256':spec['memoria_sha256'],'hash_antes':e.digest(bundle['estado']),'hash_depois':e.digest(after),'reuso_automatico':False,'aprovacao_semantica':False,'somente_leitura':True}
