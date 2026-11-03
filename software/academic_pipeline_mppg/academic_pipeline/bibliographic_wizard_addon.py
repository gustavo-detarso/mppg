"""Extensão opcional do TOML Wizard: lista fechada de referências, sem PRISMA.

Executa após o Wizard salvar o TOML. Resposta padrão N preserva comportamento anterior.
"""
from __future__ import annotations

import csv
import functools
import json
import shutil
import tempfile
import tomllib
from pathlib import Path
from typing import Any, Callable


def _manifest_rows(p: Path) -> list[dict[str, Any]]:
    if p.suffix.lower() == ".json":
        value = json.loads(p.read_text(encoding="utf-8"))
        rows = value.get("referencias", []) if isinstance(value, dict) else value
    elif p.suffix.lower() == ".csv":
        with p.open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
    else:
        raise ValueError("Somente .json e .csv são aceitos.")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Manifesto não contém referências.")
    for row in rows:
        if not isinstance(row, dict) or len(str(row.get("titulo") or row.get("title") or "").strip()) < 8:
            raise ValueError("Cada referência precisa de um título válido.")
    return rows


def _write_exclusive(path: Path, contents: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as out:
        out.write(contents)


def _configure(path: Path, source: Path | None, rows: list[dict[str, Any]] | None) -> None:
    toml = path.read_text(encoding="utf-8")
    config = tomllib.loads(toml)
    if config.get("aquisicao_bibliografica"):
        print("[AVISO] Aquisição já configurada: arquivo mantido sem alterações.")
        return
    local = config.get("documentos_locais", {})
    if not isinstance(local, dict) or not local.get("ativos", True) or not local.get("input_dir"):
        print("[AVISO] Este perfil não tem diretório local ativo: aquisição não configurada.")
        return
    directory = path.parent / "bibliografia"
    directory.mkdir(exist_ok=True)
    if source is not None:
        _manifest_rows(source)
        dest = directory / ("referencias_dirigidas" + source.suffix.lower())
        if not dest.exists():
            _write_exclusive(dest, source.read_bytes())
        elif dest.read_bytes() != source.read_bytes():
            raise RuntimeError(f"Manifesto já existe com conteúdo diferente: {dest}")
    else:
        assert rows is not None
        dest = directory / "referencias_dirigidas.json"
        content = json.dumps({"referencias": rows}, ensure_ascii=False, indent=2).encode("utf-8")
        if not dest.exists():
            _write_exclusive(dest, content)
        elif dest.read_bytes() != content:
            raise RuntimeError(f"Manifesto já existe com conteúdo diferente: {dest}")
    rel = dest.relative_to(path.parent).as_posix()
    addition = (
        "\n[aquisicao_bibliografica]\n"
        "ativa = true\n"
        f"manifest_path = {json.dumps(rel, ensure_ascii=False)}\n"
        "falhar_sem_obrigatorias = true\n"
        "permitir_html = true\n"
        "min_caracteres = 1000\n"
    )
    candidate = toml.rstrip() + "\n" + addition
    tomllib.loads(candidate)
    backup = path.with_suffix(path.suffix + ".pre_aquisicao.bak")
    if not backup.exists():
        _write_exclusive(backup, toml.encode("utf-8"))
    fd, tmp = tempfile.mkstemp(prefix=".toml_bibliografia_", dir=str(path.parent))
    try:
        import os
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(candidate)
        Path(tmp).replace(path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    print(f"[OK] Aquisição bibliográfica configurada: {path}")
    print(f"[OK] Referências: {dest}")


def attach_wizard_acquisition(original: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        if result is None:
            return result
        path = Path(result).expanduser().resolve()
        if not path.is_file() or path.suffix.lower() != ".toml":
            return result
        try:
            cfg = tomllib.loads(path.read_text(encoding="utf-8"))
            if cfg.get("pipeline", {}).get("modo_entrada") != "documentos_locais":
                return result
            if not cfg.get("documentos_locais", {}).get("input_dir"):
                return result
            answer = input("Ativar aquisição automática das referências acadêmicas (sem PRISMA)? (s/n) [n]: ").strip().lower()
            if answer not in {"s", "sim", "yes", "y"}:
                return result
            raw = input("Caminho de manifesto .json/.csv (Enter para inserir referências): ").strip()
            if raw:
                source = Path(raw).expanduser().resolve()
                if not source.is_file():
                    raise RuntimeError(f"Manifesto não encontrado: {source}")
                _configure(path, source, None)
                return result
            rows: list[dict[str, Any]] = []
            print("Cadastre as leituras. Título vazio encerra a lista.")
            while True:
                title = input("Título da leitura (Enter para finalizar): ").strip()
                if not title:
                    break
                if len(title) < 8:
                    print("Título muito curto. Tente novamente.")
                    continue
                authors = input("Autores: ").strip()
                year = input("Ano: ").strip()
                url = input("URL oficial (pode deixar em branco): ").strip()
                doi = input("DOI (pode deixar em branco): ").strip()
                required = input("Leitura obrigatória? (s/n) [s]: ").strip().lower()
                rows.append({"titulo": title, "autores": authors, "ano": year, "url": url, "doi": doi, "obrigatoria": required not in {"n", "não", "nao", "no"}})
            if not rows:
                print("[AVISO] Nenhuma referência informada. TOML original preservado.")
                return result
            _configure(path, None, rows)
        except (ValueError, RuntimeError, OSError, json.JSONDecodeError) as exc:
            print(f"[AVISO] Falha ao configurar aquisição bibliográfica: {exc}")
            print("[AVISO] O TOML original continua utilizável; revise as referências antes de gerar.")
        return result
    return wrapper
