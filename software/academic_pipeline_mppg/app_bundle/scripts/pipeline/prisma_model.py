#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Modelo canônico do relatório de pesquisa/PRISMA — academic_pipeline rc10.

O relatório de pesquisa é um artefato autônomo: registra estratégia de busca,
triagem, elegibilidade, incluídos, excluídos, diagnósticos e totais do fluxo.
Ele não substitui o documento acadêmico final; é a trilha metodológica
auditável que pode ser exportada para JSON/ORG/PDF/DOCX/XLSX.
"""
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator, model_validator
import re


class PrismaMetadata(BaseModel):
    titulo: str = "Relatório de Pesquisa PRISMA"
    tema: str = ""
    recorte: str = ""
    objetivo: str = ""
    pergunta_pesquisa: str = ""
    responsavel: str = "Gustavo M. Mendes de Tarso"
    instituicao: str = "Fundação Getúlio Vargas"
    curso: str = "Mestrado Acadêmico em Políticas Públicas e Governo"
    disciplina: str = ""
    professor: str = ""
    cidade: str = "Brasília"
    data_execucao: str = ""
    tipo_relatorio: str = "prisma"


class QueryRecord(BaseModel):
    base: str
    query: str
    resultados_brutos: int = 0
    filtros: dict[str, Any] = Field(default_factory=dict)
    observacoes: str = ""


class SearchStrategy(BaseModel):
    bases: list[str] = Field(default_factory=list)
    idiomas: list[str] = Field(default_factory=list)
    periodo: str = ""
    queries: list[QueryRecord] = Field(default_factory=list)
    notas: str = ""


class ScreeningCriteria(BaseModel):
    inclusao: list[str] = Field(default_factory=list)
    exclusao: list[str] = Field(default_factory=list)


class PrismaFlow(BaseModel):
    identificados: int = Field(default=0, ge=0)
    duplicados_removidos: int = Field(default=0, ge=0)
    apos_deduplicacao: int = Field(default=0, ge=0)
    triados_titulo_resumo: int = Field(default=0, ge=0)
    excluidos_titulo_resumo: int = Field(default=0, ge=0)
    avaliados_texto_completo: int = Field(default=0, ge=0)
    excluidos_texto_completo: int = Field(default=0, ge=0)
    incluidos: int = Field(default=0, ge=0)

    # None = etapa não mensurada; zero = contagem explícita.
    textos_procurados: int | None = Field(default=None, ge=0)
    textos_nao_recuperados: int | None = Field(default=None, ge=0)

    @model_validator(mode="before")
    @classmethod
    def normalize_counts(cls, raw: Any) -> Any:
        if not isinstance(raw, dict):
            return raw
        data = dict(raw)
        # Só a diferença aritmética conhecida pode completar um campo ausente.
        # Não presumir que todos os registros foram triados/avaliados.
        if "apos_deduplicacao" not in data and "identificados" in data and "duplicados_removidos" in data:
            data["apos_deduplicacao"] = max(0, int(data["identificados"]) - int(data["duplicados_removidos"]))
        return data


class StudyRecord(BaseModel):
    bib_key: str = ""
    titulo: str = ""
    autores: list[str] = Field(default_factory=list)
    ano: str = ""
    doi: str = ""
    url: str = ""
    base: str = ""
    fonte: str = ""
    arquivo_local: str = ""
    score_aderencia: float | None = None
    decisao: Literal["incluido", "elegivel", "excluido", "duplicado", "triado", "identificado", "nao_recuperado", "excluido_triagem", "excluido_texto_completo"] = "identificado"
    motivo: str = ""
    justificativa: str = ""
    resumo: str = ""
    metadados: dict[str, Any] = Field(default_factory=dict)

    @field_validator("bib_key")
    @classmethod
    def normalize_key(cls, value: str) -> str:
        return str(value or "").strip().lstrip("@")

    @field_validator("doi")
    @classmethod
    def normalize_doi(cls, value: str) -> str:
        doi = str(value or "").strip()
        doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.I)
        doi = re.sub(r"^doi:\s*", "", doi, flags=re.I)
        return doi.strip().strip(".")


class Diagnostics(BaseModel):
    bases_com_erro: list[str] = Field(default_factory=list)
    avisos: list[str] = Field(default_factory=list)
    fontes_artefatos: list[str] = Field(default_factory=list)
    parametros: dict[str, Any] = Field(default_factory=dict)


class PrismaReport(BaseModel):
    metadata: PrismaMetadata
    search_strategy: SearchStrategy = Field(default_factory=SearchStrategy)
    criteria: ScreeningCriteria = Field(default_factory=ScreeningCriteria)
    flow: PrismaFlow = Field(default_factory=PrismaFlow)
    included_studies: list[StudyRecord] = Field(default_factory=list)
    excluded_studies: list[StudyRecord] = Field(default_factory=list)
    duplicate_studies: list[StudyRecord] = Field(default_factory=list)
    all_records: list[StudyRecord] = Field(default_factory=list)
    diagnostics: Diagnostics = Field(default_factory=Diagnostics)

    @model_validator(mode="before")
    @classmethod
    def normalize_report(cls, raw: Any) -> Any:
        if not isinstance(raw, dict):
            return raw
        data = dict(raw)
        flow = data.get("flow")
        if isinstance(flow, PrismaFlow):
            flow = flow.model_dump(exclude_unset=True)
        if flow is None:
            flow = {}
        if not isinstance(flow, dict):
            return raw
        flow = dict(flow)
        # Listas explícitas constituem dados; não substituir zero informado.
        for key, bucket in (("incluidos", "included_studies"), ("duplicados_removidos", "duplicate_studies")):
            if key not in flow and isinstance(data.get(bucket), list):
                flow[key] = len(data[bucket])
        if "identificados" not in flow and isinstance(data.get("all_records"), list):
            flow["identificados"] = len(data["all_records"])
        data["flow"] = flow
        return data
