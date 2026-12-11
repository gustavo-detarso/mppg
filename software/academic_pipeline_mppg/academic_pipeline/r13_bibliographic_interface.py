"""I.2C: configuração bibliográfica explícita e preflight offline, sem autorização.
A cópia TOML preserva valores, não a formatação/comentários da origem.
"""
from __future__ import annotations
import argparse, copy, datetime, hashlib, json, math, os, sys, tempfile, tomllib
from pathlib import Path
from unittest.mock import patch

MOTORS=('openalex','scopus','pubmed','crossref')
FLAGS=dict(openalex='openalex_cursor_r13',scopus='scopus_offset_r13',pubmed='pubmed_pmid_r13',crossref='crossref_cursor_r13')
MARK='r13_bibliografia'
class ConfigError(ValueError): pass

def require(ok,code):
    if not ok: raise ConfigError(code)
def sha(b): return hashlib.sha256(b).hexdigest()
def regular(path):
    p=Path(path).expanduser().absolute()
    require(p.is_file() and not any(x.is_symlink() for x in (p,*p.parents)),'ARQUIVO_AUSENTE_OU_LINK')
    return p

def absolute(path):
    require(isinstance(path,str) and bool(path.strip()),'CAMINHO_OBRIGATORIO')
    p=Path(path).expanduser()
    require(p.is_absolute() and '..' not in p.parts and not any(x.is_symlink() for x in (p,*p.parents)), 'CAMINHO_ABSOLUTO_SEM_LINK_OBRIGATORIO')
    return p

def quote(s): return json.dumps(s,ensure_ascii=False)
def value(v):
    if type(v) is str:return quote(v)
    if type(v) is bool:return 'true' if v else 'false'
    if type(v) is int:return str(v)
    if type(v) is float:
        require(math.isfinite(v),'TOML_FLOAT_NAO_FINITO');return repr(v)
    if isinstance(v,(datetime.date,datetime.time)):return v.isoformat()
    if type(v) is list:return '['+', '.join(value(x) for x in v)+']'
    if type(v) is dict:return '{'+', '.join(quote(k)+' = '+value(x) for k,x in v.items())+'}'
    raise ConfigError('TOML_TIPO_NAO_SUPORTADO')

def dump(cfg):
    lines=['# Cópia candidata R13 bibliográfica. Origem preservada.\n']
    def emit(d,keys=()):
        if keys:lines.append('['+'.'.join(quote(x) for x in keys)+']\n')
        for k,v in d.items():
            if type(v) is not dict:lines.append(quote(k)+' = '+value(v)+'\n')
        for k,v in d.items():
            if type(v) is dict:lines.append('\n');emit(v,keys+(k,))
    emit(cfg);raw=''.join(lines).encode('utf8')
    require(tomllib.loads(raw.decode())==cfg,'TOML_ROUNDTRIP_DIVERGENTE')
    return raw

def inspect(cfg):
    marker=cfg.get(MARK)
    require(type(marker) is dict and set(marker)=={'versao','modo','bloqueio_financeiro'} and type(marker['versao']) is int and marker['versao']==1 and marker['modo']=='staging_offline' and marker['bloqueio_financeiro'] is True,'CONTRATO_BIBLIOGRAFICO_INVALIDO')
    search=cfg.get('busca_prisma');require(type(search) is dict,'BUSCA_PRISMA_AUSENTE')
    require(search.get('bases')==list(MOTORS),'ESCOPO_MOTORES_DIVERGENTE')
    require(search.get('pre_triagem_ia') is False and search.get('enriquecer_unpaywall') is False,'ENRIQUECIMENTO_OU_IA_NAO_AUTORIZADO')
    cov=search.get('cobertura');require(type(cov) is dict and cov.get('habilitada') is True and cov.get('auditoria') is True,'COBERTURA_INVALIDA')
    require(all(cov.get(f) is True for f in FLAGS.values()),'FLAGS_DIVERGENTES')
    for k,lo,hi in [('limite_por_consulta',1,10000),('tamanho_pagina',1,100),('max_paginas',1,200)]:
        require(type(cov.get(k)) is int and lo<=cov[k]<=hi,'LIMITE_INVALIDO')
    paths=[absolute(cov.get(m+'_checkpoint_dir')) for m in MOTORS]
    env=absolute(cov.get('openalex_env_path'))
    require(all(not (a==b or a.is_relative_to(b) or b.is_relative_to(a)) for i,a in enumerate(paths+[env]) for b in (paths+[env])[i+1:]),'CAMINHOS_SOBREPOSTOS')
    require(type(cov.get('scopus_particionar_r13')) is bool and cov.get('crossref_query_field') in ('title','bibliographic'),'OPCAO_PROVEDOR_INVALIDA')
    return {'contrato_valido':True,'motores':list(MOTORS),'financeiro_bloqueado':True,'autorizacao_real':False,'modo':'staging_offline','chamadas_api':0,'cobertura_homologada':False}

def preflight(cfg):
    report=inspect(cfg)
    # Native parser/configuration hook, but never reads credentials or performs transport.
    from app_bundle.scripts.pipeline import prisma_busca_externa as native
    temporary=copy.deepcopy(cfg);temporary['__mppg_r13_biblio_preflight__']=True
    ref=temporary['busca_prisma'].get('estrategia_busca_path')
    if ref:
        require(isinstance(ref,str),'ESTRATEGIA_CAMINHO_INVALIDO')
        rp=Path(ref).expanduser()
        if not rp.is_absolute():
            require(bool(temporary.get('__config_dir__')),'ESTRATEGIA_BASE_AUSENTE')
            rp=Path(temporary['__config_dir__'])/rp
        require(rp.suffix=='.toml','ESTRATEGIA_DEVE_SER_TOML')
        regular(rp)

    with patch.object(native,'load_search_environment'),patch.object(native,'_provider_email',return_value=''):
        result=native._query_config(temporary)
    c=result.get('__mppg_cobertura__',{})
    require(result.get('providers')==list(MOTORS) and all(c.get(m+'_r13') for m in MOTORS),'ROTEAMENTO_NATIVO_DIVERGENTE')
    require(bool(result['query_plans']) and all(x['consulta'].strip() for x in result['query_plans']),'CONSULTA_VAZIA')
    require(result.get('ai_screen_enabled') is False and result.get('enrich_unpaywall') is False,'ROTEAMENTO_FINANCEIRO_DIVERGENTE')
    report.update(hooks_nativos=list(MOTORS),consultas_planejadas=len(result['query_plans']),integracao_runtime_ativa=False)
    return report

def configure(source,destination,checkpoint,env,*,limit=800,page=100,pages=60,split=False,field='bibliographic'):
    src=regular(source);dst=Path(destination).expanduser().absolute()
    require(dst.parent==src.parent and dst.suffix=='.toml' and not dst.exists() and not dst.is_symlink(),'DESTINO_TOML_NOVO_MESMO_DIRETORIO')
    raw=src.read_bytes();original=tomllib.loads(raw.decode('utf8'))
    require(MARK not in original,'ORIGEM_JA_OPT_IN')
    root=absolute(str(checkpoint));envpath=absolute(str(env))
    require(not root.is_relative_to(src.parent) and not src.parent.is_relative_to(root),'CHECKPOINT_FORA_PROJETO')
    cfg=copy.deepcopy(original);search=cfg.setdefault('busca_prisma',{})
    require(type(search) is dict,'BUSCA_PRISMA_INVALIDA')
    coverage=search.setdefault('cobertura',{});require(type(coverage) is dict,'COBERTURA_INVALIDA')
    require(not any(f in coverage for f in FLAGS.values()),'ORIGEM_JA_CONFIGURADA_R13')
    search.update(bases=list(MOTORS),pre_triagem_ia=False,enriquecer_unpaywall=False)
    coverage.update(habilitada=True,auditoria=True,limite_por_consulta=limit,tamanho_pagina=page,max_paginas=pages,scopus_particionar_r13=split,crossref_query_field=field,openalex_env_path=str(envpath))
    for m in MOTORS:coverage[FLAGS[m]]=True;coverage[m+'_checkpoint_dir']=str(root/m)
    cfg[MARK]={'versao':1,'modo':'staging_offline','bloqueio_financeiro':True}
    report=preflight(dict(cfg,__config_dir__=str(src.parent)));new=dump(cfg)
    # atomic creation, no overwrite, no credentials read
    with tempfile.NamedTemporaryFile(dir=src.parent,delete=False) as f:
        tmp=Path(f.name)
        try:
            f.write(new);f.flush();os.fsync(f.fileno());f.close()
            require(src.read_bytes()==raw,'ORIGEM_ALTERADA');os.link(tmp,dst)
        finally:tmp.unlink(missing_ok=True)
    report.update(config=str(dst),origem_sha256=sha(raw),config_sha256=sha(new));return report

def verify(path):
    p=regular(path);raw=p.read_bytes();report=preflight(dict(tomllib.loads(raw.decode('utf8')),__config_dir__=str(p.parent)))
    report.update(config_sha256=sha(raw));return report

def collect(ask):
    def get(label,default=''):
        v=ask(label,default);require(isinstance(v,str) and bool(v.strip()),'OPERACAO_CANCELADA');return v.strip()
    src=regular(get('TOML existente (caminho)'))
    name=get('Nome da nova cópia TOML (mesmo diretório)',src.stem+'.bibliografia-r13.toml');require(Path(name).name==name,'NOME_TOML_INVALIDO')
    root=get('Diretório absoluto de checkpoints, fora do projeto')
    env=get('Caminho absoluto do .env (não será lido)',str(Path.home()/'Documentos/mppg/.env'))
    limit=int(get('Limite de registros por consulta (operacional, não científico)','800'))
    field=get('Campo Crossref: bibliographic ou title','bibliographic')
    return configure(src,src.parent/name,root,env,limit=limit,field=field)

def main(argv=None):
    p=argparse.ArgumentParser(prog='academic-pipeline cientifico bibliografia-r13');subs=p.add_subparsers(dest='op',required=True)
    c=subs.add_parser('configurar');c.add_argument('--config',required=True);c.add_argument('--saida',required=True);c.add_argument('--checkpoints',required=True);c.add_argument('--env-path',required=True);c.add_argument('--limite',type=int,default=800);c.add_argument('--pagina',type=int,default=100);c.add_argument('--max-paginas',type=int,default=60);c.add_argument('--particionar-scopus',action='store_true');c.add_argument('--campo-crossref',choices=['bibliographic','title'],default='bibliographic')
    v=subs.add_parser('verificar');v.add_argument('--config',required=True)
    s=subs.add_parser('simular-plano');s.add_argument('--config',required=True);s.add_argument('--saida',required=True);s.add_argument('--indice',type=int,required=True)
    r=subs.add_parser('reproduzir-corpus');r.add_argument('--config',required=True);r.add_argument('--origem',required=True);r.add_argument('--manifesto',required=True);r.add_argument('--saida',required=True)
    a=p.parse_args(argv)
    try:
        if a.op=='verificar':r=verify(a.config)
        elif a.op=='configurar':r=configure(a.config,a.saida,a.checkpoints,a.env_path,limit=a.limite,page=a.pagina,pages=a.max_paginas,split=a.particionar_scopus,field=a.campo_crossref)
        elif a.op=='simular-plano':
            from .r13_bibliographic_runtime import simulate
            r=simulate(a.config,a.saida,a.indice)
        else:
            from .r13_bibliographic_runtime import replay_corpus
            r=replay_corpus(a.config,a.origem,a.manifesto,a.saida)
        print(json.dumps(r,ensure_ascii=False,indent=2));return 0
    except (ValueError,OSError,RuntimeError,KeyError,TypeError) as e:
        print('Configuração bibliográfica recusada: '+(str(e) if isinstance(e,ConfigError) else type(e).__name__),file=sys.stderr);return 2
