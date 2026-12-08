"""Validação conservadora e prévia editorial offline."""
from types import SimpleNamespace
import json
import hashlib
from pathlib import Path

from academic_pipeline import scientific_semantic_audit as audit, scientific_traceability
from app_bundle.scripts.pipeline import scientific_provenance as prov
from app_bundle.scripts.pipeline.document_model import AcademicDocument


def verificar_proveniencia_prisma(w, report, proposal):
    """Bind a CLI-originated PRISMA report to the actual scientific chain.

    Legacy manually supplied canonical PRISMA reports retain the D6 contract.
    A CLI report may not silently discard its origin links.
    """
    from academic_pipeline.scientific_prisma_cli import build_report
    from academic_pipeline.scientific_workflow import safe, sha
    from academic_pipeline.scientific_writing import bibliographic_key
    from app_bundle.scripts.pipeline.prisma_consolidacao_reuso import doi
    params = report.diagnostics.parametros
    markers = {'busca_sha256', 'candidatos_sha256', 'decisoes_sha256', 'entradas_reconciliacao'}
    if not markers.intersection(params):
        # O conteúdo, não o nome do arquivo, determina a origem. O marcador
        # acompanha novas buscas; relatórios iniciais anteriores são detectados
        # pelo hash dos candidatos, inclusive após cópia ou renomeação.
        candidates = json.loads(w.paths['candidatos'].read_text(encoding='utf-8'))
        if any(isinstance(row, dict) and row.get('origem_pesquisa_cientifica') == 'prisma_busca_externa_v1'
               for row in candidates):
            raise ValueError('PRISMA da CLI exige reconciliação com a pesquisa original')
        for path in w.root.rglob('*.json'):
            if not path.is_file() or not path.resolve().is_relative_to(w.root):
                continue
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
            except (OSError, UnicodeError, ValueError):
                continue
            if (isinstance(data, dict) and data.get('tipo') == 'prisma_busca_externa'
                    and data.get('candidatos_sha256') == w.identity['candidatos_sha256']):
                raise ValueError('PRISMA da CLI exige reconciliação com a pesquisa original')
        return
    links = params.get('entradas_reconciliacao')
    if not isinstance(links, dict) or set(links) != {'busca','candidatos','decisoes'}:
        raise ValueError('PRISMA da CLI sem entradas de reconciliação verificáveis')
    paths = [safe(w.root, links[k]) for k in ('busca','candidatos','decisoes')]
    if paths[1] != w.paths['candidatos'] or params.get('candidatos_sha256') != w.identity['candidatos_sha256']:
        raise ValueError('Candidatos PRISMA divergem do plano científico')
    rebuilt, _ = build_report(w.root, paths, params['responsavel'], params['decisoes_sha256'])
    if rebuilt.model_dump() != report.model_dump():
        raise ValueError('Relatório PRISMA não reproduz as decisões e busca vinculadas')
    candidates = json.loads(paths[1].read_text(encoding='utf-8'))
    by_id = {c['id_registro']: c for c in candidates}
    corpus = json.loads(w.require('corpus/corpus_aprovado.json').read_text(encoding='utf-8'))
    # prepare() already reconstructs the approved corpus, checkpoints and trace.
    if proposal['rastreabilidade']['dependencias']['corpus_sha256'] != prov.digest(corpus):
        raise ValueError('Corpus PRISMA diverge da rastreabilidade aprovada')
    included = {item['documento']['id']: item for item in corpus['incluidos'] if item['documento']['origem']=='EXTERNA'}
    excluded = {item['id']:item for item in corpus['excluidos']}
    records = {r['id']: r for h in w.completed_history() for r in h['registros']}
    trace = proposal['rastreabilidade']['paragrafos']
    cited = {}
    for row in trace:
        for source in row['evidencias']:
            doc = source.get('proveniencia_documento', {})
            if doc.get('origem') == 'EXTERNA':
                cited.setdefault(source['fonte_id'], []).append(source)
    if set(cited) != set(included):
        raise ValueError('Estudos externos aprovados e citados divergem')
    norm = lambda value: ' '.join((value or '').casefold().split())
    for study in report.all_records:
        ident = study.metadados.get('id_registro')
        candidate = by_id[ident]
        rec = records.get(ident)
        status = study.decisao
        if status == 'incluido':
            item = included.get(ident)
            if item is None or rec is None or rec['status'] != 'PDF_RECUPERADO_PARA_REVISAO' or study.bib_key != bibliographic_key(ident):
                raise ValueError('Estudo PRISMA não corresponde a documento externo adquirido e aprovado')
            doc = item['documento']; meta = item['metadados_editoriais_confirmados']
            if (norm(doc['titulo']) != norm(candidate['titulo']) or doi(doc.get('doi')) != doi(candidate.get('doi'))
                    or (meta.get('doi') and (not doi(meta['doi']) or doi(meta['doi']) != doi(candidate.get('doi'))))
                    or norm(meta['titulo']) != norm(doc['titulo'])
                    or doc['sha256'] != rec.get('pdf_sha256') or sha(Path(doc['arquivo'])) != doc['sha256']):
                raise ValueError('Identidade bibliográfica ou PDF PRISMA divergente do corpus')
            ev = {e['id_evidencia']:e for e in item['evidencias']}
            for source in cited.get(ident, []):
                evidence = ev.get(source['id'])
                if (not evidence or source['proveniencia_documento'] != doc or source['proveniencia_evidencia'] != evidence
                        or source['metadados_aprovados'] != meta or evidence['sha256'] != doc['sha256']):
                    raise ValueError('Evidência citada não deriva do PDF aprovado para este candidato')
        elif status == 'nao_recuperado':
            if rec is None or rec['status'] != 'NAO_RECUPERADO' or ident in included or ident in excluded:
                raise ValueError('PDF não recuperado não corresponde ao resultado documental')
        elif status == 'excluido_texto_completo':
            if rec is None or rec['status'] != 'PDF_RECUPERADO_PARA_REVISAO' or ident not in excluded or excluded[ident]['sha256'] != rec.get('pdf_sha256'):
                raise ValueError('Exclusão de texto completo sem decisão no corpus')
        elif status == 'excluido_triagem':
            if rec is not None or ident in included or ident in excluded:
                raise ValueError('Exclusão de triagem incompatível com aquisição/corpus')
    if {s.metadados['id_registro'] for s in report.included_studies} != set(included):
        raise ValueError('Incluídos PRISMA divergem do corpus externo aprovado')


def verificar_paginacao(pdf, *, limite_paginas):
    """Mede o PDF efetivo; um excesso bloqueia a entrega editorial.

    O limite deve vir das regras institucionais confirmadas pelo chamador.
    Esta verificação não constitui aprovação visual ou editorial.
    """
    from io import BytesIO
    from pypdf import PdfReader

    if type(limite_paginas) is not int or limite_paginas < 1:
        raise ValueError('Limite institucional de páginas inválido')
    data = Path(pdf).read_bytes()
    try:
        pages = len(PdfReader(BytesIO(data), strict=True).pages)
    except Exception as exc:
        raise ValueError('Não foi possível verificar a paginação do PDF') from exc
    if pages < 1:
        raise ValueError('PDF sem páginas')
    return {'pdf_sha256': hashlib.sha256(data).hexdigest(), 'paginas': pages,
            'limite_paginas': limite_paginas, 'entrega_permitida': pages <= limite_paginas,
            'docx_complementar_necessario': pages > limite_paginas}


def prepare(w, plan, *, revisao_sha256=None, _visited=None):
    """Revalida D4 e a cobertura semântica D5 antes de propor uma decisão."""
    if revisao_sha256 is not None:
        return _prepare_revision(w, plan, revisao_sha256, _visited)
    scientific_traceability.run(w, SimpleNamespace(plano_redacao=plan, executar=False))
    document = json.loads(w.require('redacao/documento.json').read_text(encoding='utf-8'))
    trace = json.loads(w.require('redacao/rastreabilidade.json').read_text(encoding='utf-8'))
    report = json.loads(w.require('auditoria/relatorio.json').read_text(encoding='utf-8'))
    AcademicDocument.model_validate(document)
    packets = [audit.packet(s['id'], document, trace) for s in document['sections']]
    identity = prov.digest({'documento': document, 'rastreabilidade': trace, 'pacotes': packets})
    if report.get('estado') != 'RESOLUCAO_HUMANA_PENDENTE' or report.get('entrada_sha256') != identity:
        raise ValueError('Auditoria ausente ou divergente do documento e rastreabilidade')
    sections = report.get('secoes')
    if not isinstance(sections, list) or len(sections) != len(packets):
        raise ValueError('Auditoria incompleta')
    by_id = {s['secao_id']: s['resposta'] for s in sections}
    if len(by_id) != len(sections) or set(by_id) != {p['secao_id'] for p in packets}:
        raise ValueError('Seções de auditoria divergentes')
    findings = []
    for packet in packets:
        response = audit.validate_response(by_id[packet['secao_id']], packet)
        section = next(s for s in sections if s['secao_id'] == packet['secao_id'])
        inputs = {'pacote': packet, 'prompt': audit.PROMPT, 'schema': audit.schema_for(packet),
                  'modelo': w.budget.policy['modelo'], 'config_sha256': w.identity['config_sha256'],
                  'politica': w.budget.sha}
        key = prov.unit_key('auditoria_semantica', inputs)
        if section.get('checkpoint') != key:
            raise ValueError('Checkpoint da auditoria divergente')
        store = prov.CheckpointStore(w.checkpoint_for('auditar'))
        store.require_saved(key, response, lambda raw: audit._validated_checkpoint(w, key, raw, True, packet))
        for row in response['paragrafos']:
            for finding in row['achados']:
                findings.append({'paragrafo_id': row['paragrafo_id'], 'achado_sha256': prov.digest(finding), 'achado': finding})
    return {'documento': document, 'rastreabilidade': trace,
            'documento_sha256': prov.digest(document), 'rastreabilidade_sha256': prov.digest(trace),
            'auditoria_sha256': prov.digest(report), 'entrada_auditoria_sha256': identity,
            'achados': findings, 'limitacao_auditoria': report.get('limitacao', ''),
            'etapas_ia': _recorded_ai_stages(w)}


def _recorded_ai_stages(w):
    usage = w.budget.status()['por_etapa']
    return sorted(stage for stage, totals in usage.items() if totals.get('chamadas', 0) > 0)


def _prepare_revision(w, plan, revision_id, visited):
    import re
    import copy
    if not isinstance(revision_id, str) or not re.fullmatch(r'[0-9a-f]{64}', revision_id):
        raise ValueError('Identificador de revisão inválido')
    visited = set() if visited is None else set(visited)
    if revision_id in visited:
        raise ValueError('Ciclo na cadeia de revisão')
    visited.add(revision_id)
    base = 'auditoria/revisoes/' + revision_id + '/'
    def read(name):
        return json.loads(w.require(base + name).read_text(encoding='utf-8'))
    proposal, approval, document, trace, report = [read(n) for n in
        ('proposta.json', 'aprovacao.json', 'documento.json', 'rastreabilidade.json', 'relatorio.json')]
    parent = report.get('revisao_anterior_sha256')
    previous = prepare(w, plan, revisao_sha256=parent, _visited=visited)
    previous_report = json.loads(w.require(('auditoria/revisoes/' + parent + '/' if parent else 'auditoria/') + 'relatorio.json').read_text(encoding='utf-8'))
    if report.get('revisao_sha256') != revision_id or report.get('relatorio_anterior_sha256') != prov.digest(previous_report):
        raise ValueError('Cadeia de auditoria divergente')
    reconstructed = audit.apply_revision(previous['documento'], previous['rastreabilidade'], previous_report,
        proposal.get('alteracoes'), approval_sha256=revision_id, responsible=approval.get('responsavel'))
    if reconstructed['proposta'] != proposal or reconstructed['aprovacao'] != approval or reconstructed['documento'] != document or reconstructed['rastreabilidade'] != trace:
        raise ValueError('Revisão aprovada divergente')
    if w.require(base + 'referencias_aprovadas.bib').read_bytes() != w.require('redacao/referencias_aprovadas.bib').read_bytes():
        raise ValueError('Bibliografia revisada divergente')
    packets = [audit.packet(s['id'], document, trace) for s in document['sections']]
    identity = prov.digest({'documento': document, 'rastreabilidade': trace, 'pacotes': packets})
    if report.get('estado') != 'RESOLUCAO_HUMANA_PENDENTE' or report.get('entrada_sha256') != identity:
        raise ValueError('Reauditoria divergente')
    affected = {c['paragrafo_id'] for c in proposal['alteracoes']}
    sections = copy.deepcopy(previous_report['secoes'])
    updates = {}
    checkpoints = {}
    store = prov.CheckpointStore(w.checkpoint_for('auditar'))
    report_sections = {s['secao_id']: s['resposta'] for s in report['secoes']}
    if len(report_sections) != len(packets) or set(report_sections) != {p['secao_id'] for p in packets}:
        raise ValueError('Reauditoria incompleta')
    for packet in packets:
        response = audit.validate_response(report_sections[packet['secao_id']], packet)
        selected = [p for p in packet['paragrafos'] if p['id'] in affected]
        if not selected:
            continue
        item = {'secao_id': packet['secao_id'], 'paragrafos': selected}
        selected_ids = {p['id'] for p in selected}
        partial = {'paragrafos': [r for r in response['paragrafos'] if r['paragrafo_id'] in selected_ids]}
        inputs = {'pacote': item, 'prompt': audit.PROMPT, 'schema': audit.schema_for(item),
                  'modelo': w.budget.policy['modelo'], 'config_sha256': w.identity['config_sha256'], 'politica': w.budget.sha}
        key = prov.unit_key('auditoria_semantica', inputs)
        store.require_saved(key, partial, lambda raw: audit._validated_checkpoint(w, key, raw, True, item))
        checkpoints[packet['secao_id']] = key
        updates.update({r['paragrafo_id']: r for r in partial['paragrafos']})
    for section in sections:
        section['resposta']['paragrafos'] = [updates.get(r['paragrafo_id'], r) for r in section['resposta']['paragrafos']]
    if sections != report['secoes'] or checkpoints != report.get('checkpoints_reauditoria'):
        raise ValueError('Checkpoints ou respostas da reauditoria divergentes')
    findings = [{'paragrafo_id': r['paragrafo_id'], 'achado_sha256': prov.digest(f), 'achado': f}
                for section in sections for r in section['resposta']['paragrafos'] for f in r['achados']]
    return {'documento': document, 'rastreabilidade': trace, 'documento_sha256': prov.digest(document),
            'rastreabilidade_sha256': prov.digest(trace), 'auditoria_sha256': prov.digest(report),
            'entrada_auditoria_sha256': identity, 'achados': findings,
            'limitacao_auditoria': report.get('limitacao', ''), 'revisao_sha256': revision_id,
            'etapas_ia': _recorded_ai_stages(w)}


def validate_decision(proposal, decision, *, approval_sha256, responsible):
    """Valida decisão vinculada; achados exigem revisão e nova auditoria por ora."""
    if not isinstance(responsible, str) or not responsible.strip():
        raise ValueError('Responsável humano obrigatório')
    if not isinstance(decision, dict) or set(decision) != {'proposta_sha256', 'aprovado', 'pendencias'}:
        raise ValueError('Decisão editorial inválida')
    if decision['proposta_sha256'] != prov.digest(proposal) or decision['aprovado'] is not True:
        raise ValueError('Aprovação não vinculada à proposta')
    if not isinstance(decision['pendencias'], list) or any(not isinstance(x, str) or not x.strip() for x in decision['pendencias']):
        raise ValueError('Pendências devem ser documentadas')
    if approval_sha256 != prov.digest(decision):
        raise ValueError('Hash da decisão divergente')
    if proposal['achados']:
        raise ValueError('Achados bloqueantes exigem revisão e nova auditoria')
    return {'proposta_sha256': prov.digest(proposal), 'decisao_sha256': approval_sha256,
            'responsavel': responsible, 'estado': 'VALIDACAO_PARCIAL_SEM_PROMOCAO'}


def manifesto_artefatos(directory, names, *, proposal_sha256, decision_sha256, pagination):
    """Descreve bytes existentes de forma determinística, independente do diretório."""
    directory = Path(directory)
    if not names or len(set(names)) != len(names):
        raise ValueError('Lista de artefatos inválida')
    artifacts = []
    for name in sorted(names):
        if not isinstance(name, str) or Path(name).name != name or name in ('.', '..'):
            raise ValueError('Nome de artefato inválido')
        data = (directory / name).read_bytes()
        artifacts.append({'arquivo': name, 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)})
    return {'versao': 1, 'proposta_sha256': proposal_sha256, 'decisao_sha256': decision_sha256,
            'paginacao': pagination, 'artefatos': artifacts}


def verificar_integridade(directory, manifest):
    """Compara todos os artefatos com o manifesto sem modificá-los."""
    try:
        actual = manifesto_artefatos(directory, [a['arquivo'] for a in manifest['artefatos']],
            proposal_sha256=manifest['proposta_sha256'], decision_sha256=manifest['decisao_sha256'],
            pagination=manifest['paginacao'])
        valid = actual == manifest
    except (OSError, ValueError, KeyError, TypeError):
        valid = False
    return {'integro': valid, 'manifesto_sha256': prov.digest(manifest)}


def renderizar_previa(w, plan, decision, *, approval_sha256, responsible, output_dir, limite_paginas, pdf_engine="lualatex"):
    """Renderiza uma prévia da minuta validada, sem promover ou aprovar entrega."""
    from app_bundle.scripts.pipeline.render_org_latex import render_org_latex
    from app_bundle.scripts.pipeline.latex_compile import run_compile_sequence
    from app_bundle.scripts.pipeline.render_docx import render_docx

    proposal = prepare(w, plan)
    validate_decision(proposal, decision, approval_sha256=approval_sha256, responsible=responsible)
    if type(limite_paginas) is not int or limite_paginas < 1:
        raise ValueError('Limite institucional de páginas inválido')
    bib = w.require('redacao/referencias_aprovadas.bib').read_bytes()
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    bib_path = directory / 'referencias_aprovadas.bib'
    bib_path.write_bytes(bib)
    document = AcademicDocument.model_validate(proposal['documento'])
    org = directory / 'documento.org'
    render_org_latex(document, org, bib_path.name)
    pdf = run_compile_sequence(org, pdf_engine=pdf_engine)
    pagination = verificar_paginacao(pdf, limite_paginas=limite_paginas)
    names = ['referencias_aprovadas.bib', 'documento.org', Path(pdf).name]
    if pagination['docx_complementar_necessario']:
        render_docx(document, directory / 'documento.docx', bib_path=bib_path)
        names.append('documento.docx')
    manifest = manifesto_artefatos(directory, names, proposal_sha256=prov.digest(proposal),
                                    decision_sha256=approval_sha256, pagination=pagination)
    integrity = verificar_integridade(directory, manifest)
    for name, value in [('manifesto.json', manifest), ('integridade.json', integrity)]:
        (directory / name).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    return {'estado': 'PREVIA_SEM_PROMOCAO', 'paginacao': pagination,
            'manifesto': manifest, 'integridade': integrity}


def fechar(w, plan, decision, *, approval_sha256, responsible, output_dir,
           limite_paginas, pdf_engine='lualatex', revisao_sha256=None):
    """Produz candidato editorial offline, condicionado à decisão humana vinculada.

    A decisão deve conter a proposta e as comprovações descritas em MOTOR_CIENTIFICO.
    Não substitui avaliação científica, visual ou jurídica.
    """
    import copy
    from datetime import date
    from app_bundle.scripts.pipeline.render_org_latex import render_org_latex
    from app_bundle.scripts.pipeline.latex_compile import run_compile_sequence
    from app_bundle.scripts.pipeline.render_docx import render_docx
    from app_bundle.scripts.pipeline.prisma_model import PrismaReport
    from app_bundle.scripts.pipeline.prisma_validator import validate_prisma_report, raise_if_prisma_errors

    proposal = prepare(w, plan, revisao_sha256=revisao_sha256)
    required = {'proposta_sha256', 'aprovado', 'pendencias', 'resolucoes',
                'declaracao_ia', 'acessos', 'prisma', 'revisao'}
    if not isinstance(decision, dict) or set(decision) != required:
        raise ValueError('Decisão editorial incompleta')
    if not isinstance(responsible, str) or not responsible.strip() or approval_sha256 != prov.digest(decision):
        raise ValueError('Aprovação humana e hash da decisão obrigatórios')
    if decision['aprovado'] is not True or decision['proposta_sha256'] != prov.digest(proposal):
        raise ValueError('Aprovação não vinculada à proposta')
    if not isinstance(decision['pendencias'], list) or any(not isinstance(x, str) or not x.strip() for x in decision['pendencias']):
        raise ValueError('Pendências inválidas')
    revision = decision['revisao']
    if not isinstance(revision, dict) or set(revision) != {'documento_sha256', 'auditoria_sha256', 'aprovada'} or revision != {
        'documento_sha256': proposal['documento_sha256'], 'auditoria_sha256': proposal['auditoria_sha256'], 'aprovada': True}:
        raise ValueError('Revisão humana não aprovada ou divergente')
    resolutions = decision['resolucoes']
    if not isinstance(resolutions, list):
        raise ValueError('Resoluções inválidas')
    expected = {(f['paragrafo_id'], f['achado_sha256']) for f in proposal['achados']}
    seen = set()
    for item in resolutions:
        if not isinstance(item, dict) or set(item) != {'paragrafo_id', 'achado_sha256', 'justificativa'}:
            raise ValueError('Resolução inválida')
        key = (item['paragrafo_id'], item['achado_sha256'])
        if key not in expected or key in seen or not isinstance(item['justificativa'], str) or not item['justificativa'].strip():
            raise ValueError('Resolução de achado inválida')
        seen.add(key)
    if seen != expected:
        raise ValueError('Achados bloqueantes sem resolução humana')
    # Uma justificativa não transforma uma atribuição não autorizada em fonte válida.
    if any(f['achado']['tipo'] in ('ATRIBUICAO', 'FONTE_NAO_AUTORIZADA') for f in proposal['achados']):
        raise ValueError('Atribuição ou fonte não autorizada requer revisão e reauditoria')
    declaration = decision['declaracao_ia']
    recorded = proposal['etapas_ia']
    if (not isinstance(declaration, dict) or set(declaration) != {'etapas', 'supervisao_humana'}
            or declaration['etapas'] != recorded or declaration['supervisao_humana'] is not True
            or not {'auditar', 'redigir'} <= set(recorded)):
        raise ValueError('Declaração de IA divergente do uso registrado e da revisão humana')
    declaration = ('Foi utilizada inteligência artificial nas etapas registradas: ' + ', '.join(recorded)
                   + '. Houve revisão humana.')
    accesses = decision['acessos']
    if not isinstance(accesses, list):
        raise ValueError('Comprovações de acesso inválidas')
    sources = {}
    for row in proposal['rastreabilidade']['paragrafos']:
        for source in row['evidencias']:
            meta = source.get('metadados_aprovados', source.get('proveniencia', {}).get('fonte', {}))
            if meta.get('url'):
                provenance = source.get('proveniencia', {})
                sources.setdefault(source['fonte_id'], []).append(
                    (meta['url'], meta.get('urldate'), provenance.get('data_acesso')))
    confirmed = set()
    for access in accesses:
        if not isinstance(access, dict) or set(access) != {'fonte_id', 'data', 'comprovante', 'sha256'}:
            raise ValueError('Comprovação de acesso inválida')
        ident = access['fonte_id']
        if ident not in sources or ident in confirmed:
            raise ValueError('Fonte de acesso desconhecida ou repetida')
        try:
            date.fromisoformat(access['data'])
            proof = w.require(access['comprovante']).read_bytes()
            text = proof.decode('utf-8')
        except (ValueError, TypeError, UnicodeError) as exc:
            raise ValueError('Comprovante de acesso inválido') from exc
        if (hashlib.sha256(proof).hexdigest() != access['sha256'] or access['data'] not in text
                or any(url not in text for url, _, _ in sources[ident])):
            raise ValueError('Comprovante não vincula data e endereço')
        if any(recorded and recorded != access['data']
               for _, bibliographic, normative in sources[ident]
               for recorded in (bibliographic, normative)):
            raise ValueError('Data de acesso diverge da proveniência aprovada')
        confirmed.add(ident)
    if confirmed != set(sources):
        raise ValueError('Comprovação de acesso ausente')
    prisma = decision['prisma']
    if not isinstance(prisma, dict) or type(prisma.get('aplicavel')) is not bool:
        raise ValueError('Aplicabilidade PRISMA requer decisão humana')
    if prisma['aplicavel']:
        if set(prisma) != {'aplicavel', 'relatorio', 'sha256', 'estudos_citados'}:
            raise ValueError('Relatório PRISMA obrigatório')
        raw = w.require(prisma['relatorio']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != prisma['sha256']:
            raise ValueError('Hash PRISMA divergente')
        report = PrismaReport.model_validate_json(raw)
        raise_if_prisma_errors(validate_prisma_report(report, strict=True))
        verificar_proveniencia_prisma(w, report, proposal)
        included = [s.bib_key for s in report.included_studies]
        cited_studies = prisma['estudos_citados']
        if (not isinstance(cited_studies, list) or any(not isinstance(k, str) or not k for k in cited_studies)
                or len(set(cited_studies)) != len(cited_studies) or not all(included)
                or len(set(included)) != len(included) or set(included) != set(cited_studies)
                or not set(cited_studies) <= set(proposal['documento']['bibliography']['entries_used'])):
            raise ValueError('Incluídos PRISMA divergem das referências citadas')
    elif set(prisma) != {'aplicavel', 'justificativa'} or not isinstance(prisma['justificativa'], str) or not prisma['justificativa'].strip():
        raise ValueError('Justificativa de não aplicabilidade obrigatória')
    if type(limite_paginas) is not int or limite_paginas < 1:
        raise ValueError('Limite institucional inválido')
    final = copy.deepcopy(proposal['documento'])
    final['diagnostics']['warnings'] = [x for x in final['diagnostics']['warnings'] if not x.startswith('MINUTA_NAO_AUDITADA:')]
    final['diagnostics']['prompts_json'] = ''
    if any(s['id'] == 'declaracao-ia' for s in final['sections']):
        raise ValueError('Identificador de declaração já utilizado')
    final['sections'].append({'id': 'declaracao-ia', 'title': 'Declaração de uso de inteligência artificial',
                              'blocks': [{'type': 'paragraph', 'content': [{'type': 'text', 'text': declaration}]}]})
    document = AcademicDocument.model_validate(final)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    bib = directory / 'referencias_aprovadas.bib'
    bib.write_bytes(w.require('redacao/referencias_aprovadas.bib').read_bytes())
    (directory / 'documento.json').write_text(json.dumps(document.model_dump(mode='json'), ensure_ascii=False, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    (directory / 'decisao.json').write_text(json.dumps({'responsavel': responsible, 'decisao': decision}, ensure_ascii=False, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    org = directory / 'documento.org'
    render_org_latex(document, org, bib.name)
    pdf = run_compile_sequence(org, pdf_engine=pdf_engine)
    pagination = verificar_paginacao(pdf, limite_paginas=limite_paginas)
    names = ['documento.json', 'decisao.json', bib.name, org.name, Path(pdf).name]
    if not pagination['entrega_permitida']:
        render_docx(document, directory / 'documento.docx', bib_path=bib)
        names.append('documento.docx')
    manifest = manifesto_artefatos(directory, names, proposal_sha256=prov.digest(proposal), decision_sha256=approval_sha256, pagination=pagination)
    integrity = verificar_integridade(directory, manifest)
    for name, value in [('manifesto.json', manifest), ('integridade.json', integrity)]:
        (directory / name).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    return {'estado': 'ENTREGA_PERMITIDA' if pagination['entrega_permitida'] and integrity['integro'] else 'ENTREGA_BLOQUEADA',
            'paginacao': pagination, 'manifesto': manifest, 'integridade': integrity}
