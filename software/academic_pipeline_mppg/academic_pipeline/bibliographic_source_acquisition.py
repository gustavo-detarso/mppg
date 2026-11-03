"""Aquisição dirigida de bibliografia para documentos MPPG, sem fluxo PRISMA.

Configuração opcional [aquisicao_bibliografica]. Inerte quando desabilitada.
Os documentos adquiridos são armazenados em [documentos_locais].input_dir.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable


def _norm(value: Any) -> str:
    value = unicodedata.normalize("NFKD", str(value or ""))
    value = "".join(c for c in value if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", value).casefold().strip()


def _tokens(value: Any) -> set[str]:
    return {x for x in re.findall(r"[a-z0-9]{4,}", _norm(value)) if x not in {"sobre", "para", "como", "com", "uma", "the", "and", "from"}}


def _boolean(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return _norm(value) in {"1", "true", "sim", "s", "yes", "y"}


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_copy_if_absent(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tempname = tempfile.mkstemp(prefix=".aquisicao_", dir=str(dst.parent))
    try:
        with os.fdopen(fd, "wb") as out, src.open("rb") as inp:
            shutil.copyfileobj(inp, out)
        if dst.exists():
            return
        os.replace(tempname, dst)
    finally:
        if os.path.exists(tempname):
            os.unlink(tempname)


def _atomic_bytes_if_absent(contents: bytes, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tempname = tempfile.mkstemp(prefix=".aquisicao_", dir=str(dst.parent))
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(contents)
        if dst.exists():
            return
        os.replace(tempname, dst)
    finally:
        if os.path.exists(tempname):
            os.unlink(tempname)


class _HTMLText(HTMLParser):
    _skip = {"script", "style", "nav", "footer", "aside", "noscript", "svg", "form"}
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.all_parts: list[str] = []
        self.article_parts: list[str] = []
        self.main_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.stack.append(tag)
        if tag in {"p", "h1", "h2", "h3", "li", "blockquote", "section", "div", "br"}:
            self._add("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "br":
            self._add("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.stack:
            # Consome o elemento mais interno de mesmo nome e elementos aninhados.
            pos = len(self.stack) - 1 - self.stack[::-1].index(tag)
            self.stack = self.stack[:pos]
        if tag in {"p", "h1", "h2", "h3", "li", "blockquote", "section", "div"}:
            self._add("\n")

    def _add(self, s: str) -> None:
        if any(x in self._skip for x in self.stack):
            return
        self.all_parts.append(s)
        if "main" in self.stack:
            self.main_parts.append(s)
        if "article" in self.stack:
            self.article_parts.append(s)

    def handle_data(self, data: str) -> None:
        if data.strip():
            self._add(data + " ")


def _html_to_text(data: bytes) -> str:
    decoder = _HTMLText()
    decoder.feed(data.decode("utf-8", errors="replace"))
    for parts in (decoder.article_parts, decoder.main_parts, decoder.all_parts):
        value = "".join(parts)
        lines = [re.sub(r"\s+", " ", line).strip() for line in value.splitlines()]
        result = "\n".join(x for x in lines if x)
        if len(result) >= 800:
            return html.unescape(result)
    return ""


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data["referencias"] if isinstance(data, dict) and "referencias" in data else data
        if not isinstance(rows, list):
            raise RuntimeError("Manifesto JSON deve conter lista 'referencias'.")
        return [dict(x) for x in rows]
    if path.suffix.lower() == ".csv":
        with path.open("r", newline="", encoding="utf-8-sig") as fh:
            return [dict(x) for x in csv.DictReader(fh)]
    raise RuntimeError("Manifesto bibliográfico deve ser .json ou .csv.")


def _validated_pdf(path: Path, title: str, min_chars: int) -> tuple[bool, str]:
    if not path.is_file():
        return False, "arquivo_nao_pdf"
    with path.open("rb") as fh:
        if fh.read(5) != b"%PDF-":
            return False, "arquivo_nao_pdf"
    from app_bundle.scripts.pipeline.corpus_manager import read_text_file_with_diagnostics
    text, warnings = read_text_file_with_diagnostics(path, max_chars=120000)
    if len(str(text or "").strip()) < min_chars:
        return False, "texto_insuficiente"
    title_tokens = _tokens(title)
    overlap = len(title_tokens & _tokens(str(text or "")[:20000])) / max(1, len(title_tokens))
    if overlap < 0.55:
        return False, f"titulo_pdf_nao_verificado:{overlap:.2f}"
    return True, "pdf_substantivo_e_titulo_conferidos"


def _try_ocr_pdf(
    source: Path, title: str, min_chars: int, root: Path, ident: str,
    *, language: str = "por", enabled: bool = True,
) -> tuple[Path | None, str, str]:
    """OCR temporário com verificação; original só é preservado após êxito."""
    if not enabled:
        return None, "ocr_desabilitado", ""
    binary = shutil.which("ocrmypdf")
    if not binary:
        return None, "ocrmypdf_indisponivel_instale_ocrmypdf_e_tesseract-ocr-por", ""
    originals = root / "pdf_originais"
    originals.mkdir(parents=True, exist_ok=True)
    source_hash = _hash_file(source)
    original_copy = originals / f"ref_{ident}_{source_hash[:12]}.pdf"
    fd, temporary = tempfile.mkstemp(prefix=".ocr_", suffix=".pdf", dir=str(root))
    os.close(fd)
    os.unlink(temporary)
    succeeded = False
    try:
        result = subprocess.run(
            [binary, "--language", language, "--rotate-pages", "--deskew",
             "--skip-text", "--output-type", "pdf", str(source), temporary],
            capture_output=True, text=True, timeout=480, check=False,
        )
        if result.returncode != 0:
            return None, f"ocr_falhou:{result.returncode}:{result.stderr[-300:]}", ""
        output_path = Path(temporary)
        valid, reason = _validated_pdf(output_path, title, min_chars)
        if not valid:
            return None, "ocr_nao_validado:" + reason, ""
        # Cópia de custódia sem alterar o arquivo de origem.
        _atomic_copy_if_absent(source, original_copy)
        # O chamador deve copiar/renomear o arquivo verificado antes de sair.
        succeeded = True
        return output_path, "ocr_pdf_substantivo_e_titulo_conferidos", str(original_copy)
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        return None, "ocr_erro:" + type(exc).__name__ + ":" + str(exc), ""
    finally:
        if not succeeded and os.path.exists(temporary):
            os.unlink(temporary)


def _html_fallback(url: str, title: str, originals: Path, target: Path, min_chars: int) -> tuple[bool, str, str]:
    if not url.lower().startswith("https://"):
        return False, "url_html_sem_https", ""
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 AcademicPipelineMPPG/1.0", "Accept": "text/html"})
        with urllib.request.urlopen(request, timeout=30) as response:
            final_url = response.geturl()
            ct = response.headers.get("Content-Type", "").lower()
            if not final_url.lower().startswith("https://") or "text/html" not in ct:
                return False, "resposta_nao_html_https", ""
            content = response.read(4_000_001)
            if len(content) > 4_000_000:
                return False, "html_maior_que_limite", ""
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        return False, "falha_http_html: " + str(exc), ""

    text = _html_to_text(content)
    if len(text) < min_chars:
        return False, "html_sem_texto_integral_substantivo", ""
    lowered = _norm(text[:12000])
    if any(x in lowered for x in ("verify you are human", "attention required cloudflare", "enable javascript and cookies", "acesso negado")):
        return False, "pagina_bloqueio_ou_desafio", ""
    original_tokens = _tokens(title)
    overlap = len(original_tokens & _tokens(text[:12000])) / max(1, len(original_tokens))
    if overlap < 0.70:
        return False, f"titulo_html_nao_verificado:{overlap:.2f}", ""
    original = originals / (target.stem + ".html")
    _atomic_bytes_if_absent(content, original)
    _atomic_bytes_if_absent(text.encode("utf-8"), target)
    return True, "html_integral_extraido_com_verificacao_de_titulo", str(original)


def acquire_bibliographic_sources(cfg: dict[str, Any], *, progress: Callable[[str], None] | None = None) -> dict[str, Any] | None:
    section = cfg.get("aquisicao_bibliografica") or {}
    if not isinstance(section, dict) or not _boolean(section.get("ativa")):
        return None
    config_dir = Path(str(cfg.get("__config_dir__") or Path.cwd())).expanduser().resolve()
    rel_manifest = str(section.get("manifest_path") or "").strip()
    if not rel_manifest:
        raise RuntimeError("Aquisição ativa sem [aquisicao_bibliografica].manifest_path.")
    manifest = Path(rel_manifest).expanduser()
    if not manifest.is_absolute():
        manifest = config_dir / manifest
    manifest = manifest.resolve()
    if not manifest.is_file():
        raise RuntimeError(f"Manifesto bibliográfico inexistente: {manifest}")
    rows = _load_manifest(manifest)
    if not rows:
        raise RuntimeError("Manifesto bibliográfico está vazio.")

    local_cfg = cfg.get("documentos_locais") or {}
    if not isinstance(local_cfg, dict) or not _boolean(local_cfg.get("ativos"), True):
        raise RuntimeError("Aquisição dirigida requer [documentos_locais].ativos = true.")
    input_dir = str(local_cfg.get("input_dir") or "").strip()
    if not input_dir:
        raise RuntimeError("Aquisição dirigida requer [documentos_locais].input_dir.")
    output = Path(input_dir).expanduser()
    if not output.is_absolute():
        output = config_dir / output
    output = output.resolve()
    if not output.is_relative_to(config_dir) or output == config_dir:
        raise RuntimeError("Por segurança, a aquisição exige input_dir dentro da pasta do projeto.")
    output.mkdir(parents=True, exist_ok=True)
    root = config_dir / "bibliografia" / "aquisicao"
    originals = root / "html_originais"
    downloads = root / "downloads_pdf"
    downloads.mkdir(parents=True, exist_ok=True)
    originals.mkdir(parents=True, exist_ok=True)
    min_chars = max(800, int(section.get("min_caracteres", 1000)))
    allow_html = _boolean(section.get("permitir_html"), True)
    strict = _boolean(section.get("falhar_sem_obrigatorias"), True)
    ocr_enabled = _boolean(section.get("ocr_automatico"), True)
    ocr_language = str(section.get("ocr_idiomas") or "por").strip()
    if not re.fullmatch(r"[a-z]{3}(?:\+[a-z]{3}){0,3}", ocr_language):
        raise RuntimeError("[aquisicao_bibliografica].ocr_idiomas inválido.")

    from app_bundle.scripts.pipeline.prisma_fulltext_garantido import Candidate, try_download_candidate

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, row in enumerate(rows, start=1):
        title = str(row.get("titulo") or row.get("title") or "").strip()
        url = str(row.get("url") or "").strip()
        doi = str(row.get("doi") or "").strip()
        required = _boolean(row.get("obrigatoria"), False)
        record = {"indice": index, "titulo": title, "autores": str(row.get("autores") or row.get("authors") or ""), "ano": str(row.get("ano") or row.get("year") or ""), "periodico": str(row.get("periodico") or row.get("journal") or ""), "obrigatoria": required, "url": url, "doi": doi}
        records.append(record)
        if len(title) < 8:
            record.update(status="invalido", motivo="titulo_ausente_ou_curto")
            continue
        ident = hashlib.sha256((doi.lower() or _norm(title)).encode("utf-8")).hexdigest()[:16]
        if ident in seen:
            record.update(status="duplicado", motivo="referencia_repetida")
            continue
        seen.add(ident)
        pdf_target = output / f"ref_{ident}.pdf"
        txt_target = output / f"ref_{ident}.txt"
        if progress:
            progress(f"Aquisição dirigida [{index}/{len(rows)}]: {title[:80]}")
        if pdf_target.is_file():
            try:
                ok, why = _validated_pdf(pdf_target, title, min_chars)
            except Exception as exc:
                ok, why = False, "erro_ao_validar_pdf_existente: " + str(exc)
            if ok:
                record.update(status="reutilizado", formato="pdf", caminho=str(pdf_target), sha256=_hash_file(pdf_target), validacao=why)
                continue
            if why == "texto_insuficiente":
                derived, reason, custody = _try_ocr_pdf(
                    pdf_target, title, min_chars, root, ident,
                    language=ocr_language, enabled=ocr_enabled,
                )
                if derived:
                    try:
                        # Original preservado em pdf_originais; substituição atômica
                        # somente depois do OCR e da validação de título.
                        os.replace(derived, pdf_target)
                        record.update(
                            status="reutilizado", formato="pdf_ocr", caminho=str(pdf_target),
                            sha256=_hash_file(pdf_target), validacao=reason,
                            original_pdf=custody,
                        )
                        continue
                    finally:
                        if derived.exists():
                            derived.unlink()
                record["motivo_ocr"] = reason
            record.update(status="pendente", motivo="pdf_existente_invalido_nao_sobrescrito: " + why)
            continue
        if txt_target.is_file():
            existing_text = txt_target.read_text(encoding="utf-8", errors="replace")
            overlap = len(_tokens(title) & _tokens(existing_text[:12000])) / max(1, len(_tokens(title)))
            if len(existing_text) >= min_chars and overlap >= 0.7:
                record.update(status="reutilizado", formato="html_extraido", caminho=str(txt_target), sha256=_hash_file(txt_target))
                continue
            record.update(status="pendente", motivo="texto_existente_invalido_nao_sobrescrito")
            continue
        candidate = Candidate(
            pool_id=index, source_csv=str(manifest), source_row_number=index,
            title=title, authors=str(row.get("autores") or row.get("authors") or ""),
            year=str(row.get("ano") or row.get("year") or ""),
            journal=str(row.get("periodico") or row.get("journal") or ""),
            doi=doi, url=url, abstract=str(row.get("resumo") or ""),
            score_aderencia=1.0, prioridade_manual=required,
            row_raw_json=json.dumps(row, ensure_ascii=False),
        )
        try:
            ok, details = try_download_candidate(
                candidate, downloads,
                email=os.environ.get("UNPAYWALL_EMAIL") or os.environ.get("OPENALEX_EMAIL") or os.environ.get("EMAIL") or "",
                s2_key=os.environ.get("SEMANTIC_SCHOLAR_API_KEY"),
                core_key=os.environ.get("CORE_API_KEY"),
                elsevier_key=os.environ.get("ELSEVIER_API_KEY") or os.environ.get("SCOPUS_API_KEY"),
                elsevier_insttoken=os.environ.get("ELSEVIER_INSTTOKEN"),
                min_title_similarity=0.82,
                priority_min_title_similarity=0.78,
            )
            details = dict(details or {})
            source = Path(str(details.get("pdf_path") or "")).expanduser()
            if ok and source.is_file():
                valid, why = _validated_pdf(source, title, min_chars)
                if valid:
                    _atomic_copy_if_absent(source, pdf_target)
                    record.update(status="validado", formato="pdf", caminho=str(pdf_target), sha256=_hash_file(pdf_target), validacao=why, origem=str(details.get("pdf_url") or details.get("source") or ""))
                    continue
                if why == "texto_insuficiente":
                    derived, reason, custody = _try_ocr_pdf(
                        source, title, min_chars, root, ident,
                        language=ocr_language, enabled=ocr_enabled,
                    )
                    if derived:
                        try:
                            _atomic_copy_if_absent(derived, pdf_target)
                            record.update(
                                status="validado", formato="pdf_ocr", caminho=str(pdf_target),
                                sha256=_hash_file(pdf_target), validacao=reason,
                                original_pdf=custody,
                                origem=str(details.get("pdf_url") or details.get("source") or ""),
                            )
                            continue
                        finally:
                            if derived.exists():
                                derived.unlink()
                    record["motivo_ocr"] = reason
                record["motivo_pdf"] = why
            else:
                record["motivo_pdf"] = str(details.get("motivo") or details.get("reason") or "pdf_nao_recuperado")
        except Exception as exc:
            record["motivo_pdf"] = type(exc).__name__ + ": " + str(exc)
        if allow_html and url:
            try:
                good, why, html_path = _html_fallback(url, title, originals, txt_target, min_chars)
                if good:
                    record.update(status="validado", formato="html_extraido", caminho=str(txt_target), original_html=html_path, sha256=_hash_file(txt_target), validacao=why, origem=url)
                    continue
                record["motivo_html"] = why
            except Exception as exc:
                record["motivo_html"] = type(exc).__name__ + ": " + str(exc)
        record["status"] = "pendente"

    result = {
        "modo": "aquisicao_dirigida", "manifesto": str(manifest), "documentos_locais": str(output),
        "total": len(records),
        "validados_ou_reutilizados": sum(r.get("status") in {"validado", "reutilizado"} for r in records),
        "obrigatorias_pendentes": [r["titulo"] for r in records if r.get("obrigatoria") and r.get("status") not in {"validado", "reutilizado"}],
        "registros": records,
    }
    report = root / "relatorio_aquisicao.json"
    report.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if result["obrigatorias_pendentes"] and strict:
        raise RuntimeError(
            "Aquisição bibliográfica: leitura(s) obrigatória(s) pendente(s): "
            + "; ".join(result["obrigatorias_pendentes"])
            + f". Verifique o relatório {report}. A geração foi bloqueada."
        )
    return result
