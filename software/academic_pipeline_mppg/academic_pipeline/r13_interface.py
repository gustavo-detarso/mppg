"""R13-G4: opt-in não destrutivo e interface para as rotas nativas."""
from __future__ import annotations
import hashlib, json, os, tempfile, tomllib
from pathlib import Path
from .r13_config import inspect_config, require, _policy_path, ROUTES

METHODS = ('WORKFLOW_ESTRUTURADO','REVISAO_SISTEMATIZADA_PESQUISADOR_UNICO','RSL_ESTRITA')
OPERATIONS = ('preparar','modelo-autorizacao-correcao','verificar-autorizacao-correcao','corrigir-autorizado','modelo-autorizacao','verificar-autorizacao','redigir-autorizado')
PAID = {'corrigir-autorizado':('verificar-autorizacao-correcao','CONFIRMO_ENVIO_E_COBRANCA_CORRECAO_R13'), 'redigir-autorizado':('verificar-autorizacao','CONFIRMO_ENVIO_E_COBRANCA_R13')}

def sha(raw): return hashlib.sha256(raw).hexdigest()

def regular(path):
    p=Path(path).expanduser().absolute()
    require(not any(x.is_symlink() for x in (p,*p.parents)) and p.is_file(),'Arquivo ausente ou link simbólico recusado')
    return p

def opt_in(config, output, method, policy):
    src=regular(config); dst=Path(output).expanduser().absolute(); root=src.parent
    require(dst.parent==root and dst.suffix=='.toml' and not dst.exists() and not dst.is_symlink(),'Destino deve ser TOML novo no mesmo diretório')
    require(method in ROUTES,'Método desconhecido')
    raw=src.read_bytes(); cfg=tomllib.loads(raw.decode('utf-8'))
    require('motor_cientifico' not in cfg,'TOML de origem deve ser legado, sem tabela motor_cientifico')
    pp=_policy_path(root,policy); pb=pp.read_bytes()
    sec=dict(versao=1,modo='r13',metodo=method,autonomia=3,politica_orcamento=policy,politica_sha256=sha(pb))
    new=raw+b'\n\n[motor_cientifico]\n'+''.join(f'{k} = {json.dumps(v,ensure_ascii=False)}\n' for k,v in sec.items()).encode()
    parsed=tomllib.loads(new.decode()); require(parsed==dict(cfg,motor_cientifico=sec),'Cópia não preserva configuração original')
    report=inspect_config(parsed,root)
    with tempfile.NamedTemporaryFile(dir=root,delete=False) as f:
        tmp=Path(f.name)
        try:
            f.write(new); f.flush(); os.fsync(f.fileno()); f.close()
            require(src.read_bytes()==raw and pp.read_bytes()==pb,'Origem ou política alterada durante configuração')
            os.link(tmp,dst)
        finally: tmp.unlink(missing_ok=True)
    return {'config':str(dst),'config_sha256':sha(new),'origem_sha256':sha(raw),'contrato':report,'autorizacao_real':False,'chamadas_api':0}

def collect(ask, *, config=None):
    """Uma pergunta de cada vez. Cancelamento não cria arquivos."""
    def get(label,default=''):
        v=ask(label,default)
        require(isinstance(v,str) and bool(v.strip()),'Configuração cancelada ou campo vazio')
        return v.strip()
    src=regular(config or get('TOML legado existente (caminho)'))
    method=get('Método: 1 Workflow estruturado; 2 revisão sistematizada; 3 RSL estrita')
    require(method in ('1','2','3'),'Método inválido')
    policy=get('Política de orçamento JSON relativa ao TOML')
    name=get('Nome da nova cópia TOML (mesmo diretório)',src.stem+'.r13.toml')
    require(Path(name).name==name,'Informe apenas o nome do TOML')
    return opt_in(src,src.parent/name,METHODS[int(method)-1],policy)

def route_args(config, operation, *, reference, session=None, output=None, auth=None, correction=None):
    """Argumentos estruturados, sem shell e sem autorização implícita."""
    require(operation in OPERATIONS,'Operação desconhecida'); p=regular(config); root=p.parent
    info=inspect_config(tomllib.loads(p.read_text()),root);require(info['modo']=='r13','Selecione TOML opt-in R13')
    require(info['metodo']!='RSL_ESTRITA','RSL estrita ainda não integrada')
    if operation!='preparar':
        from .r13_live import method_guard
        method_guard(root,info)
    rel=Path(reference);require(not rel.is_absolute() and '..' not in rel.parts and rel.suffix=='.json','Plano/manifesto deve ser JSON relativo ao projeto')
    ref=regular(root/rel); flag='manifesto' if info['metodo']==METHODS[1] else 'plano'
    argv=['cientifico','r13',operation,'--config',str(p),'--'+flag,str(rel),'--'+flag+'-sha256',sha(ref.read_bytes())]
    if operation=='preparar':
        require(session is None and output is None and auth is None and correction is None,'Opções fora da rota');return argv
    require(bool(session),'Sessão obrigatória');argv+=['--sessao',str(Path(session).expanduser().absolute())]
    if operation.startswith('modelo-'):
        require(bool(output) and auth is None,'Saída de modelo obrigatória');argv+=['--saida',str(Path(output).expanduser().absolute())]
        if correction is not None:
            require(operation=='modelo-autorizacao' and set(correction)=={'sessao','autorizacao','checkpoint_sha256'},'Referência corretiva inválida')
            ca=regular(correction['autorizacao']);argv+=['--correcao-sessao',str(Path(correction['sessao']).expanduser().absolute()),'--correcao-autorizacao',str(ca),'--correcao-autorizacao-sha256',sha(ca.read_bytes()),'--correcao-checkpoint-sha256',correction['checkpoint_sha256']]
    else:
        require(bool(auth) and output is None and correction is None,'Autorização externa obrigatória'); a=regular(auth);argv+=['--autorizacao',str(a),'--autorizacao-sha256',sha(a.read_bytes())]
    return argv

def paid_args(argv, *, verified, confirmation, initialize):
    require(argv[:2]==['cientifico','r13'] and argv[2] in PAID,'Rota faturável inválida')
    require(verified is True and confirmation==PAID[argv[2]][1],'Verificação e confirmação literal obrigatórias')
    require('--confirmacao' not in argv and '--iniciar-sessao' not in argv,'Argumentos de execução duplicados')
    session=Path(argv[argv.index('--sessao')+1]);require(bool(initialize) != session.exists(),'Inicialização incompatível com a existência da sessão')
    return argv+['--confirmacao',confirmation]+(['--iniciar-sessao'] if initialize else [])
