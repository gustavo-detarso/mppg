"""M03-A1: contratos de contagens, decisões explícitas e revisão humana.
Todos os testes são offline; não representam validação de um corpus real.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app_bundle.scripts.pipeline import prisma_builder as builder
from app_bundle.scripts.pipeline.prisma_model import PrismaFlow, PrismaMetadata, PrismaReport, StudyRecord
from app_bundle.scripts.pipeline.prisma_validator import validate_prisma_report
from app_bundle.scripts.pipeline.render_prisma_flow import flow_items, render_prisma_flow_svg
from app_bundle.scripts.pipeline.article_workflow import ArticleWorkflow, WorkflowState
from app_bundle.scripts.pipeline.article_workflow.state import STAGES, STATUS_OK, STATUS_STALE


@pytest.mark.parametrize("data", [
    {"identificados": 20, "duplicados_removidos": 0, "apos_deduplicacao": 0},
    {"identificados": 20, "apos_deduplicacao": 20, "triados_titulo_resumo": 0},
    {"triados_titulo_resumo": 20, "excluidos_titulo_resumo": 0, "avaliados_texto_completo": 1},
    {"incluidos": 1, "avaliados_texto_completo": 0},
])
def test_zero_explicito_preservado(data):
    f = PrismaFlow(**data)
    for k, v in data.items():
        assert getattr(f, k) == v
    assert PrismaFlow.model_validate_json(f.model_dump_json()) == f


def test_ausente_nao_e_zero_novos_campos():
    assert PrismaFlow().textos_nao_recuperados is None
    assert PrismaFlow(textos_nao_recuperados=0).textos_nao_recuperados == 0
    f = PrismaFlow(identificados=10, duplicados_removidos=2)
    assert f.apos_deduplicacao == 8
    assert f.triados_titulo_resumo == 0


@pytest.mark.parametrize("field", ["identificados", "incluidos", "textos_nao_recuperados"])
def test_contagem_negativa_rejeitada(field):
    with pytest.raises(ValidationError):
        PrismaFlow(**{field: -1})


def test_report_nao_substitui_zero_por_lista():
    report = PrismaReport(metadata=PrismaMetadata(), flow=PrismaFlow(incluidos=0, identificados=0),
                          included_studies=[StudyRecord(titulo="A", decisao="incluido")])
    assert report.flow.incluidos == 0
    assert report.flow.identificados == 0
    assert any(m.startswith("Total de incluídos") for m in validate_prisma_report(report))


def test_exclusao_generica_nao_vira_exclusao_texto_completo():
    report = PrismaReport(metadata=PrismaMetadata(), excluded_studies=[StudyRecord(titulo="A", decisao="excluido")])
    assert report.flow.excluidos_texto_completo == 0


@pytest.mark.parametrize("raw, expected", [
    ({}, "identificado"),
    ({"status": "selecionado"}, "identificado"),
    ({"status": "não incluído"}, "identificado"),
    ({"status": "incluido_provisorio"}, "identificado"),
    ({"status": "incluido", "incluir_final": "PENDENTE"}, "identificado"),
    ({"incluir_final": "INCLUIR"}, "incluido"),
    ({"decisao": "incluido"}, "incluido"),
    ({"decisao": "elegível"}, "elegivel"),
    ({"decisao": "excluido"}, "excluido"),
    ({"incluir_final": "EXCLUIR", "decisao_titulo_resumo": "EXCLUIR"}, "excluido_triagem"),
    ({"decisao_texto_completo": "EXCLUIR"}, "excluido_texto_completo"),
    ({"incluir_final": "INCLUIR", "decisao_texto_completo": "NAO_RECUPERADO"}, "nao_recuperado"),
])
def test_decisoes_exatas(raw, expected):
    assert builder._record_from_any({"titulo": "A", **raw}).decisao == expected


def test_bucket_nao_e_aprovacao():
    assert StudyRecord(titulo="A").decisao == "identificado"
    records = builder._collect_records_from_json({"selected_all": [{"titulo": "A"}], "included_studies": [{"titulo": "B"}]})
    assert [r.decisao for r in records] == ["identificado", "identificado"]


def build(tmp_path, records=None, *, rel=None, local=False, configure_search=True):
    bib = tmp_path / "test.bib"
    bib.write_text("", encoding="utf-8")
    research = tmp_path / "pesquisa"
    research.mkdir()
    if records is not None:
        (research / "records.json").write_text(json.dumps({"records": records}), encoding="utf-8")
    cfg = {"__config_dir__": str(tmp_path), "relatorio_pesquisa": {**(rel or {})}}
    if configure_search:
        cfg["relatorio_pesquisa"]["pesquisa_dir_existente"] = str(research)
    docs = [builder.SourceDoc(str(tmp_path / "local.pdf"), "pdf", "Local", "texto")] if local else []
    return builder.build_prisma_report(cfg, docs, [], builder.BibBuildResult(bib, []), tmp_path, "t")


def test_builder_sem_inclusao_implicita(tmp_path):
    report = build(tmp_path, [{"titulo": "A", "decisao": "elegivel"}, {"titulo": "B", "status": "triado"}])
    assert report.flow.identificados == 2
    assert report.flow.incluidos == 0
    assert report.included_studies == []
    assert [r.decisao for r in report.all_records] == ["elegivel", "triado"]


def test_builder_busca_vazia_nao_usa_local(tmp_path):
    report = build(tmp_path, local=True)
    assert report.flow.incluidos == 0
    assert not report.included_studies


def test_builder_corpus_local_legado_explicito_preservado(tmp_path):
    report = build(tmp_path, local=True, configure_search=False)
    assert report.flow.incluidos == 1
    assert report.included_studies[0].base == "corpus_local"
    assert any("corpus local" in w for w in report.diagnostics.avisos)


def test_builder_contagem_zero_e_exclusao_etapa(tmp_path):
    report = build(tmp_path, [{"titulo": "A", "decisao": "excluido"}, {"titulo": "B", "decisao": "nao_recuperado"}], rel={"total_triados": 0, "total_avaliados_texto_completo": 0})
    assert report.flow.triados_titulo_resumo == 0
    assert report.flow.avaliados_texto_completo == 0
    assert report.flow.excluidos_texto_completo == 0
    assert report.flow.textos_nao_recuperados == 1


def test_prisma_adaptado_contagens_reconciliadas(tmp_path):
    # Caso sintético baseado nas contagens homologadas; não é reconstrução do corpus.
    flow = PrismaFlow(identificados=517, duplicados_removidos=37, apos_deduplicacao=480,
                      triados_titulo_resumo=480, excluidos_titulo_resumo=0,
                      textos_procurados=32, textos_nao_recuperados=8,
                      avaliados_texto_completo=23, excluidos_texto_completo=0, incluidos=21)
    report = PrismaReport(metadata=PrismaMetadata(), flow=flow,
                          included_studies=[StudyRecord(titulo=f"Estudo {i}", decisao="incluido") for i in range(21)])
    assert not [m for m in validate_prisma_report(report) if not m.startswith("Aviso:")]
    assert ("Textos não recuperados", 8) in flow_items(report.flow)
    out = render_prisma_flow_svg(report, tmp_path / "f.svg")
    assert "Textos não recuperados" in out.read_text()


def test_fluxo_legado_sem_novos_campos():
    assert len(flow_items(PrismaFlow())) == 8
    assert ("Textos não recuperados", 0) in flow_items(PrismaFlow(textos_nao_recuperados=0))


def test_validador_nao_recuperados_inconsistentes():
    report = PrismaReport(metadata=PrismaMetadata(), flow=PrismaFlow(textos_procurados=1, textos_nao_recuperados=2))
    assert any(m.startswith("Textos não recuperados") for m in validate_prisma_report(report))


def test_validador_avaliados_superam_recuperados():
    report = PrismaReport(metadata=PrismaMetadata(), flow=PrismaFlow(textos_procurados=3, textos_nao_recuperados=2, avaliados_texto_completo=2))
    assert any(m.startswith("Textos avaliados") for m in validate_prisma_report(report))


def make_review(tmp_path):
    wf = ArticleWorkflow(tmp_path)
    xlsx = tmp_path / "teste.xlsx"
    xlsx.write_bytes(b"simulacao de bytes do XLSX")
    return wf, xlsx


def test_aprovacao_hash_persistido(tmp_path):
    wf, xlsx = make_review(tmp_path)
    wf.mark_human_review(xlsx)
    actual = json.loads(wf.state.path.read_text())["human_review"]
    assert actual["xlsx_sha256"] == hashlib.sha256(xlsx.read_bytes()).hexdigest()
    assert ArticleWorkflow(tmp_path).validate_revisao_humana(xlsx).ok


def test_alteracao_mesmo_mtime_e_tamanho_bloqueia(tmp_path):
    wf, xlsx = make_review(tmp_path)
    wf.mark_human_review(xlsx)
    st = xlsx.stat()
    xlsx.write_bytes(b"X" * st.st_size)
    os.utime(xlsx, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert wf.validate_revisao_humana().status == STATUS_STALE


def test_outro_arquivo_mesmos_bytes_bloqueia(tmp_path):
    wf, xlsx = make_review(tmp_path)
    wf.mark_human_review(xlsx)
    other = tmp_path / "outro.xlsx"
    other.write_bytes(xlsx.read_bytes())
    assert not wf.validate_revisao_humana(other).ok


def test_aprovacao_legada_sem_hash_exige_confirmacao(tmp_path):
    wf, xlsx = make_review(tmp_path)
    wf.state.data["human_review"] = {"confirmed": True, "xlsx_path": str(xlsx)}
    wf.state.save()
    assert not ArticleWorkflow(tmp_path).validate_revisao_humana().ok
    wf.mark_human_review(xlsx)
    assert wf.validate_revisao_humana().ok


def test_arquivo_removido_bloqueia(tmp_path):
    wf, xlsx = make_review(tmp_path)
    wf.mark_human_review(xlsx)
    xlsx.unlink()
    assert not wf.validate_revisao_humana().ok


@pytest.mark.parametrize("name", ["missing.xlsx", "wrong.csv", "directory.xlsx"])
def test_confirmacao_invalida_nao_registra(tmp_path, name):
    wf = ArticleWorkflow(tmp_path)
    path = tmp_path / name
    if name.endswith("csv"):
        path.write_text("test")
    elif name.startswith("directory"):
        path.mkdir()
    with pytest.raises(ValueError):
        wf.mark_human_review(path)
    assert not wf.state.data["human_review"].get("confirmed")


def test_dependencias_transitivas_invalidam_ok_anterior(tmp_path):
    state = WorkflowState(tmp_path / "state.json")
    for stage, _, _ in STAGES:
        state.mark(stage, STATUS_OK)
    assert state.is_ok("pdf_final")
    state.mark("revisao_humana_xlsx", STATUS_STALE)
    for stage in ("prisma_final", "fulltext", "artigo_org", "pdf_final"):
        assert not state.is_ok(stage)
        assert not state.can_run(stage)[0]


def test_exportadores_preservam_nao_recuperados_e_zero(tmp_path):
    from app_bundle.scripts.pipeline.render_prisma_org import render_prisma_org
    from app_bundle.scripts.pipeline.render_prisma_docx import render_prisma_docx
    from app_bundle.scripts.pipeline.render_prisma_xlsx import render_prisma_xlsx
    from docx import Document
    from openpyxl import load_workbook

    report = PrismaReport(metadata=PrismaMetadata(), flow=PrismaFlow(textos_procurados=32, textos_nao_recuperados=0))
    org = render_prisma_org(report, tmp_path / "r.org")
    assert "| Textos não recuperados | 0 |" in org
    doc = Document(render_prisma_docx(report, tmp_path / "r.docx"))
    pairs = [(row.cells[0].text, row.cells[1].text) for table in doc.tables for row in table.rows if len(row.cells) >= 2]
    assert ("Textos procurados", "32") in pairs
    assert ("Textos não recuperados", "0") in pairs
    xlsx = render_prisma_xlsx(report, tmp_path / "r.xlsx")
    wb = load_workbook(xlsx, read_only=True)
    try:
        assert ("Textos não recuperados", 0) in list(wb["Resumo"].values)
    finally:
        wb.close()


def test_tui_nao_reexporta_arquivo_diferente_do_aprovado(tmp_path, monkeypatch):
    from app_bundle.scripts.pipeline import academic_pipeline_tui as tui
    wf, xlsx = make_review(tmp_path)
    wf.mark_human_review(xlsx)
    other = tmp_path / "outro.xlsx"
    other.write_bytes(xlsx.read_bytes())
    cfg = tmp_path / "config.toml"
    cfg.write_text("")
    calls = []
    messages = []
    fake = SimpleNamespace(require_config=lambda: cfg,
                           _article_workflow_can_run_or_message=lambda *_: True,
                           load_toml=lambda *_: {},
                           cfg_research_output_dir=lambda *_: tmp_path,
                           _article_workflow=lambda **_: wf,
                           run_command=lambda *a, **kw: calls.append((a, kw)))
    monkeypatch.setattr(tui.ui, "input_text", lambda *a, **kw: str(other))
    monkeypatch.setattr(tui.ui, "message", lambda *a, **kw: messages.append(a))
    tui.AcademicPipelineTUI.generate_prisma_final_from_review(fake)
    assert not calls
    assert messages and "diferente" in messages[0][1]


def test_tui_gate_sem_workflow_falha_fechado():
    from app_bundle.scripts.pipeline import academic_pipeline_tui as tui
    fake = SimpleNamespace(_article_workflow=lambda **_: None)
    assert not tui.AcademicPipelineTUI._article_workflow_can_run_or_message(fake, "prisma_final", "Teste")
