"""R13-G.2: contrato opt-in, sem autorização de transporte ou execução R13."""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
import re
import tomllib

SECTION = 'motor_cientifico'
ROUTES = frozenset({'WORKFLOW_ESTRUTURADO', 'RSL_ESTRITA', 'REVISAO_SISTEMATIZADA_PESQUISADOR_UNICO'})
BASE_FIELDS = {'versao', 'modo'}
R13_FIELDS = BASE_FIELDS | {'metodo', 'autonomia', 'politica_orcamento', 'politica_sha256'}
PENDING = 'R13_G3_INTEGRACAO_PENDENTE: geração R13 indisponível; nenhuma queda para o motor legado.'

class ConfigError(ValueError):
    pass

def require(condition, message):
    if not condition:
        raise ConfigError(message)

def _policy_path(root, value):
    require(isinstance(value, str) and bool(value) and '\\' not in value, 'Caminho de política inválido')
    path = Path(value)
    require(not path.is_absolute() and '..' not in path.parts and path.suffix == '.json', 'Política deve ser JSON relativo ao TOML, sem travessia')
    root = Path(root).absolute()
    target = root / path
    require(not any(p.is_symlink() for p in (target, *target.parents)), 'Link simbólico recusado na política')
    require(target.is_file(), 'Arquivo de política não encontrado')
    return target

def inspect_config(cfg, root=None):
    """Valida contrato sem modificar cfg, arquivos ou ledgers."""
    if SECTION not in cfg:
        return {'modo':'legado','explicito':False,'configuracao_valida':True,'pronto_execucao_r13':False,'autorizacao_real':False}
    sec = cfg[SECTION]
    require(type(sec) is dict, '[motor_cientifico] deve ser tabela')
    require(type(sec.get('versao')) is int and sec['versao'] == 1, 'Versão do contrato R13 inválida')
    mode = sec.get('modo')
    require(type(mode) is str and mode in ('legado','r13'), 'Modo de motor científico inválido')
    require(set(sec) == (BASE_FIELDS if mode == 'legado' else R13_FIELDS), 'Campos do contrato R13 ausentes ou desconhecidos; autorização não pertence ao TOML')
    if mode == 'legado':
        return {'modo':'legado','explicito':True,'configuracao_valida':True,'pronto_execucao_r13':False,'autorizacao_real':False}
    method = sec['metodo']
    require(type(method) is str and method in ROUTES, 'Método científico não reconhecido')
    require(type(sec['autonomia']) is int and sec['autonomia'] == 3, 'Nesta versão somente autonomia supervisionada nível 3 é suportada')
    require(type(sec['politica_sha256']) is str and bool(re.fullmatch('[a-f0-9]{64}',sec['politica_sha256'])), 'SHA-256 da política inválido')
    root = root if root is not None else cfg.get('__config_dir__')
    require(root is not None, 'Diretório do TOML necessário')
    path = _policy_path(root, sec['politica_orcamento'])
    # Implementação candidata V1/V2 já validada na F.3B.2; não troca módulo produtivo.
    from .scientific_autocorrection.budget_qualidade import load_policy
    try:
        # Detectar duplicatas antes do carregador histórico, que usa json.loads.
        def unique(pairs):
            d = {}
            for k,v in pairs:
                require(k not in d, 'Chave duplicada na política')
                d[k]=v
            return d
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == sec['politica_sha256'], 'Política de orçamento alterada')
        json.loads(raw, object_pairs_hook=unique)
        policy, digest = load_policy(path, sec['politica_sha256'])
    except (ValueError, OSError, TypeError) as e:
        raise ConfigError('Política de orçamento recusada: '+str(e)) from e
    model = cfg.get('openai',{})
    require(type(model) is dict and model.get('model') == policy['modelo'], 'Modelo explícito do TOML deve coincidir com política')
    return {'modo':'r13','explicito':True,'configuracao_valida':True,'metodo':method,'autonomia':3,'politica_versao':policy['versao'],'politica_sha256':digest,'limite_tokens':policy['limite_tokens'],'limite_chamadas':policy['limite_chamadas'],'limite_micro_usd':policy['limite_micro_usd'],'max_completion_tokens':policy['max_completion_tokens'],'pronto_execucao_r13':False,'autorizacao_real':False,'bloqueio':PENDING}

def require_legacy(cfg, root=None):
    report = inspect_config(cfg, root)
    if report['modo'] == 'r13':
        raise ConfigError(PENDING)
    return report

def guard_default_args(args):
    """Antes do wrapper PRISMA e de quaisquer operações de geração."""
    if not args.config:
        return
    path=Path(args.config).expanduser().absolute()
    with path.open('rb') as f:
        cfg=tomllib.load(f)
    require("r13_bibliografia" not in cfg, "R13_BIBLIOGRAFIA_STAGING_OFFLINE")
    require_legacy(cfg, path.parent)
