"""Pré-triagem genérica MPPG sobre candidatos deduplicados, sem redescoberta.
Reutiliza o motor nativo. Não decide inclusão, não importa triagem e não gera artigo.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import tomllib


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def progress(msg):
    print(msg, flush=True)


def prepare(config_path, input_path, expected):
    cfg = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if cfg.get("pipeline", {}).get("executar_documento") is not False:
        raise ValueError("Use exclusivamente o TOML de pesquisa, sem geração de documento.")
    research = cfg.get("pesquisa", {})
    if not all(str(research.get(k) or "").strip() for k in ("tema", "recorte", "objetivo", "pergunta_pesquisa")):
        raise ValueError("Planejamento científico incompleto.")
    if not cfg.get("busca_prisma", {}).get("criterios_inclusao") or not cfg.get("busca_prisma", {}).get("criterios_exclusao"):
        raise ValueError("Critérios de elegibilidade ausentes.")
    model = str(cfg.get("openai", {}).get("model") or "").strip()
    if not model:
        raise ValueError("Defina [openai].model explicitamente.")
    rows = read_json(input_path)
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        raise ValueError("Esperada lista JSON de candidatos deduplicados.")
    if len(rows) != expected:
        raise ValueError(f"Quantidade divergente: {len(rows)} != {expected}.")
    ids = [str(r.get("id_registro") or "").strip() for r in rows]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("IDs vazios ou duplicados; auditoria necessária.")
    # Não aceita dados que já tenham decisões humanas: esta etapa não as substitui.
    for row in rows:
        for k in ("decisao_titulo_resumo", "decisao_texto_completo", "incluir_final"):
            if str(row.get(k) or "").strip().upper() not in ("", "PENDENTE", "NAO_INICIADO"):
                raise ValueError(f"Decisão existente em {row['id_registro']}; use a fonte deduplicada original.")
    return cfg, model, rows


def run(engine, cfg, model, rows, out, fingerprint, *, batch_size, limit, client):
    """Executa somente avaliações ainda não concluídas; salva a cada lote."""
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "checkpoint_pretriagem.json"
    state = read_json(checkpoint) if checkpoint.exists() else {"fingerprint": fingerprint, "avaliacoes": {}, "lotes": []}
    if state["fingerprint"] != fingerprint:
        raise ValueError("Checkpoint incompatível com fonte, TOML, motor ou tamanho de lote.")
    done = state["avaliacoes"]
    ids = {str(r["id_registro"]) for r in rows}
    if not set(done) <= ids:
        raise ValueError("Checkpoint contém IDs fora da fonte.")
    config = engine._query_config(cfg)
    config.update(ai_screen_enabled=True, ai_screen_model=model, ai_screen_batch_size=batch_size, ai_screen_max_records=len(rows), initial_limit=len(rows), ai_screen_max_abstract_chars=1500)
    remaining = [r.copy() for r in rows if str(r["id_registro"]) not in done][:max(0, limit-len(done))]
    for start in range(0, len(remaining), batch_size):
        batch = remaining[start:start+batch_size]
        progress(f"[MPPG] Avaliados {len(done)}/{len(rows)}; próximo lote: {len(batch)} registro(s).")
        audit = engine._pretriage_with_ai(batch, config, client=client, model=model, progress=progress)
        for row in batch:
            if row.get("status_pre_triagem_ia") == "CONCLUIDA":
                # Copia exclusivamente campos de recomendação produzidos pelo motor.
                done[str(row["id_registro"])] = {k: row.get(k, "") for k in engine.TRIAGE_HEADERS[12:20]}
        # Não persiste mensagens remotas, que podem conter dados sensíveis.
        state["lotes"].append({k: audit.get(k) for k in ("records_available", "records_evaluated", "batches_completed", "batches_failed", "model")})
        atomic_json(checkpoint, state)
        progress(f"[MPPG] Checkpoint: {len(done)}/{len(rows)}.")
        if audit.get("records_evaluated") != len(batch):
            raise RuntimeError("Lote incompleto. Checkpoint preservado; examine a compatibilidade da API/modelo antes de retomar.")
    # A planilha inclui TODOS os candidatos, inclusive os ainda não avaliados no piloto.
    result = []
    for original in rows:
        row = original.copy()
        row.update(done.get(str(row["id_registro"]), {"status_pre_triagem_ia":"NAO_AVALIADA", "recomendacao_ia":"REVISAR_HUMANO"}))
        row.update(decisao_titulo_resumo="PENDENTE", motivo_exclusao_titulo_resumo="", texto_completo_local="", decisao_texto_completo="NAO_INICIADO", motivo_exclusao_texto_completo="", incluir_final="PENDENTE", observacoes="")
        result.append(row)
    result.sort(key=engine._pretriage_sort_key)
    stem = fingerprint["prefix"] + ".pretriagem_reuso." + str(len(done))
    csv_path = out / (stem + ".csv")
    xlsx_path = out / (stem + ".xlsx")
    if csv_path.exists() or xlsx_path.exists():
        raise FileExistsError("Exportação desta quantidade já existe; não será sobrescrita.")
    engine._write_csv(csv_path, result)
    if not engine._write_xlsx(xlsx_path, result):
        raise RuntimeError("CSV preservado; exportador XLSX indisponível.")
    atomic_json(out / (stem + ".auditoria.json"), {"fingerprint": fingerprint, "registros": len(rows), "avaliados":len(done), "pendentes_avaliacao_ia":len(rows)-len(done), "decisao_final":"humana_obrigatoria", "lotes":state["lotes"]})
    progress(f"[OK] {len(done)}/{len(rows)} avaliados. XLSX: {xlsx_path}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--expected", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=6, choices=range(5,31))
    p.add_argument("--limit", type=int, required=True, help="Total acumulado a avaliar; retoma do checkpoint.")
    p.add_argument("--execute", action="store_true", help="Autoriza chamadas à API OpenAI.")
    a = p.parse_args()
    cfg, model, rows = prepare(a.config, a.input, a.expected)
    if not 1 <= a.limit <= len(rows):
        p.error("Limite inválido.")
    from app_bundle.scripts.pipeline import prisma_busca_externa as engine
    prefix = str(cfg.get("paths", {}).get("research_prefix") or "relatorio_prisma")
    if not prefix or Path(prefix).name != prefix or prefix in (".", ".."):
        raise ValueError("Prefixo inválido.")
    if a.out_dir.resolve() == a.input.resolve().parent or a.input.resolve().is_relative_to(a.out_dir.resolve()):
        raise ValueError("Diretório de saída deve ser separado da pesquisa original.")
    fingerprint = {"config_sha256":sha(a.config), "input_sha256":sha(a.input), "engine_sha256":sha(Path(engine.__file__)), "adapter_sha256":sha(Path(__file__)), "model":model, "batch_size":a.batch_size, "prefix":prefix}
    progress(f"Tema: {cfg['pesquisa']['tema']}\nModelo: {model}\nRegistros: {len(rows)}\nLimite acumulado: {a.limit}\nSaída: {a.out_dir}")
    if not a.execute:
        engine._query_config(cfg)
        progress("[OK] Diagnóstico sem chamadas à API; nenhum artefato escrito.")
        return
    from academic_pipeline.default_runtime import make_client
    client, effective = make_client(model)
    if effective != model:
        raise RuntimeError("Modelo efetivo diverge do TOML.")
    run(engine, cfg, model, rows, a.out_dir, fingerprint, batch_size=a.batch_size, limit=a.limit, client=client)


if __name__ == "__main__":
    main()
