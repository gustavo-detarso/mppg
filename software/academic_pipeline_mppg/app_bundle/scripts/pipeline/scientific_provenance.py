"""Proveniência local verificável e checkpoints científicos por conteúdo.

Não é assinatura digital, nem garantia de execução exatamente uma vez em API remota.
Cache privado por projeto; dependências explícitas e validação científica obrigatória.
"""
from __future__ import annotations

import argparse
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

PROTOCOL = 'mppg-scientific-checkpoint-v1'
HEX = re.compile(r'[0-9a-f]{64}\Z')

class ProvenanceError(ValueError):
    pass

class PendingCheckpoint(ProvenanceError):
    pass


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha(path):
    path = Path(path)
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as f:
        before = os.fstat(f.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ProvenanceError('Arquivo não regular')
        value = hashlib.file_digest(f, 'sha256').hexdigest()
        after = os.fstat(f.fileno())
    current = path.stat()
    def identity(s):
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns
    if identity(before) != identity(after) or identity(after) != identity(current):
        raise ProvenanceError('Arquivo alterado durante leitura')
    return value


def _safe_root(path):
    p = Path(os.path.abspath(path))
    if any(x.is_symlink() for x in (p, *p.parents)):
        raise ProvenanceError('Link simbólico no caminho do cache')
    if p.exists() and not p.is_dir():
        raise ProvenanceError('Cache não é diretório')
    return p


def separate_store(path, *directories):
    p = _safe_root(path)
    for directory in directories:
        d = Path(directory).resolve()
        if p.is_relative_to(d) or d.is_relative_to(p):
            raise ProvenanceError('Cache e saídas devem ocupar diretórios independentes')
    return p


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic(path, value):
    fd, name = tempfile.mkstemp(prefix='.checkpoint-', dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(canonical(value) + b'\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _sync_dir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def _envelope(body):
    return {'body': body, 'sha256': digest(body)}


def _read(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                raise ProvenanceError('Registro não regular')
            record = json.load(f)
        if set(record) != {'body', 'sha256'} or digest(record['body']) != record['sha256']:
            raise ProvenanceError('Checksum do registro divergente')
        return record['body']
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ProvenanceError(f'Registro inválido: {path.name}') from exc


def unit_key(stage, inputs):
    if not isinstance(stage, str) or not stage.strip():
        raise ProvenanceError('Etapa inválida')
    return digest({'protocol': PROTOCOL, 'stage': stage, 'inputs': inputs})


def prepare_client_environment():
    # Espelha a busca ascendente de .env a partir do runtime acadêmico.
    # Não cria cliente, não lê nem registra o valor da chave no checkpoint.
    from dotenv import load_dotenv
    runtime = Path(__file__).resolve().parents[3] / 'academic_pipeline'
    for directory in (runtime, *runtime.parents):
        candidate = directory / '.env'
        if candidate.is_file():
            load_dotenv(candidate, override=False)
            break


def scientific_context(cfg, model):
    # Somente os campos usados pelos prompts de avaliação/síntese.
    scope = digest({'base_url': os.getenv('OPENAI_BASE_URL') or 'https://api.openai.com/v1',
                    'organization': os.getenv('OPENAI_ORG_ID') or '',
                    'project': os.getenv('OPENAI_PROJECT_ID') or ''})
    return {'model': model, 'provider_scope': scope, 'research': cfg['pesquisa'], 'criteria': {
        k: cfg['busca_prisma'].get(k) for k in ('criterios_inclusao', 'criterios_exclusao')}}


class CheckpointStore:
    def __init__(self, path):
        self.root = _safe_root(path)

    def _path(self, key):
        if not isinstance(key, str) or not HEX.fullmatch(key):
            raise ProvenanceError('Chave SHA-256 inválida')
        return self.root / (key + '.json')

    @contextmanager
    def _locked(self, key, *, create=True):
        path = self._path(key)
        if create:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not self.root.is_dir():
            raise ProvenanceError('Cache ausente')
        # Linux/Debian, bloqueio cooperativo entre processos.
        fd = os.open(self.root / (key + '.lock'), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ProvenanceError('Lock não regular')
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield path
        finally:
            os.close(fd)

    def _load(self, path, key):
        if not path.exists() and not path.is_symlink():
            return None
        body = _read(path)
        if not isinstance(body, dict) or body.get('protocol') != PROTOCOL or body.get('key') != key:
            raise ProvenanceError('Identidade do checkpoint divergente')
        status = body.get('status')
        expected = {'protocol', 'key', 'status'} | ({'payload'} if status == 'complete' else set())
        if status not in {'pending', 'complete'} or set(body) != expected:
            raise ProvenanceError('Estado de checkpoint inválido')
        return body

    def _payload(self, body, key, validate):
        if body is None:
            raise ProvenanceError('Checkpoint ausente: ' + key)
        if body['status'] == 'pending':
            raise PendingCheckpoint('Execução anterior indeterminada; não repetir automaticamente: ' + key)
        return validate(body['payload'])

    def require_saved(self, key, expected, validate):
        # Registros completos são imutáveis pelo protocolo; leitura sem criar locks.
        result = self._payload(self._load(self._path(key), key), key, validate)
        if canonical(result) != canonical(expected):
            raise ProvenanceError('Artefato local diverge do checkpoint: ' + key)
        return result

    def get_or_compute(self, key, validate, compute):
        """Retorna (payload, reutilizado). Persiste intenção ANTES da chamada.

        Falhas/interrupções preservam pending. Nunca inicia nova chamada por conta própria.
        """
        with self._locked(key) as path:
            body = self._load(path, key)
            if body is not None:
                return self._payload(body, key, validate), True
            marker = {'protocol': PROTOCOL, 'key': key, 'status': 'pending'}
            _atomic(path, _envelope(marker))
            result = validate(compute())
            # Materializa JSON canônico antes de liberar o resultado.
            result = json.loads(canonical(result))
            _atomic(path, _envelope(dict(marker, status='complete', payload=result)))
            return result, False

    def abandon_pending(self, key, reason):
        """Liberação humana explícita; preserva marcador e justificativa.

        Autoriza uma futura tentativa, possivelmente com nova cobrança.
        """
        if not isinstance(reason, str) or not reason.strip():
            raise ProvenanceError('Justificativa obrigatória')
        with self._locked(key, create=False) as path:
            body = self._load(path, key)
            if body is None or body['status'] != 'pending':
                raise ProvenanceError('Somente checkpoint pendente pode ser liberado')
            archive = self.root / ('abandonado-' + key + '-' + uuid.uuid4().hex + '.json')
            _atomic(archive, _envelope({'marker': body, 'reason': reason}))
            path.unlink()
            _sync_dir(self.root)
            return archive


def capture_graph(root, nodes):
    """Captura DAG genérico. nodes: id -> {'path': relativo, 'deps': [ids]}.

    Sem escrever/sobrescrever manifestos. Deve ser chamado após validação do produtor.
    """
    root = Path(root).resolve()
    result = {}
    visiting = set()
    def visit(name):
        if name in result:
            return
        if name in visiting or name not in nodes:
            raise ProvenanceError('Dependência ausente ou ciclo: ' + str(name))
        visiting.add(name)
        spec = nodes[name]
        rel, deps = spec['path'], spec['deps']
        if not isinstance(deps, list) or len(set(deps)) != len(deps):
            raise ProvenanceError('Dependências inválidas')
        for dep in deps:
            visit(dep)
        path = graph_path(root, rel)
        result[name] = {'path': rel, 'deps': deps.copy(), 'sha256': file_sha(path)}
        visiting.remove(name)
    for name in nodes:
        visit(name)
    body = {'protocol': PROTOCOL, 'nodes': result}
    return dict(body, manifest_sha256=digest(body))


def graph_path(root, rel):
    p = Path(rel)
    if p.is_absolute() or '..' in p.parts or p == Path('.'):
        raise ProvenanceError('Caminho de artefato inválido')
    full = root / p
    if not full.resolve().is_relative_to(root) or any(x.is_symlink() for x in (full, *full.parents) if x.is_relative_to(root)):
        raise ProvenanceError('Artefato fora do projeto ou link simbólico')
    return full


def inspect_graph(root, manifest):
    """Verifica sem escrever; propaga invalidação transitiva, nunca apaga arquivos."""
    if (manifest.get('protocol') != PROTOCOL or set(manifest) != {'protocol','nodes','manifest_sha256'}
            or digest({k: manifest[k] for k in ('protocol','nodes')}) != manifest['manifest_sha256']):
        raise ProvenanceError('Versão ou checksum de manifesto divergente')
    root = Path(root).resolve()
    nodes = manifest['nodes']
    result = {}
    visiting = set()
    def visit(name):
        if name in result:
            return result[name]
        if name in visiting or name not in nodes:
            raise ProvenanceError('Dependência ausente ou ciclo: ' + str(name))
        visiting.add(name)
        node = nodes[name]
        if not HEX.fullmatch(node['sha256']) or not isinstance(node['deps'], list) or len(set(node['deps'])) != len(node['deps']):
            raise ProvenanceError('Manifesto inválido')
        deps = [visit(dep) for dep in node['deps']]
        path = graph_path(root, node['path'])
        if not path.is_file():
            status = 'AUSENTE'
        elif file_sha(path) != node['sha256']:
            status = 'ALTERADO'
        elif any(dep != 'VALIDO' for dep in deps):
            status = 'DEPENDENCIA_INVALIDA'
        else:
            status = 'VALIDO'
        result[name] = status
        visiting.remove(name)
        return status
    for name in nodes:
        visit(name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--abandon-pending', required=True)
    parser.add_argument('--reason', required=True)
    parser.add_argument('--authorize-possible-new-charge', action='store_true', required=True)
    a = parser.parse_args()
    print(CheckpointStore(a.store).abandon_pending(a.abandon_pending, a.reason))

if __name__ == '__main__':
    main()
