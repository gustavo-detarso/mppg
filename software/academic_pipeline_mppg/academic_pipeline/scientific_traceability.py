"""Verificação offline dos vínculos estruturados da minuta científica."""
import hashlib
import json
from academic_pipeline import scientific_writing as writing, scientific_corpus
from app_bundle.scripts.pipeline import scientific_provenance as prov
from app_bundle.scripts.pipeline.document_model import AcademicDocument


def run(w, a):
    plan, metadata, evidence, cfg, plan_hash, norms = writing.prepare(w, a.plano_redacao)
    manifest = json.loads(w.require('redacao/manifesto_minuta.json').read_text())
    document = json.loads(w.require('redacao/documento.json').read_text())
    doc = AcademicDocument.model_validate(document)
    bib = w.require('redacao/referencias_aprovadas.bib').read_text(encoding='utf-8')
    schema = writing.response_schema()
    prompt = writing.PROMPT
    # D3 checkpoints created before the optional declaration remain readable.
    legacy_prompt, legacy_schema = writing.legacy_contract()
    if manifest.get('prompt_sha256') == prov.digest(legacy_prompt) and manifest.get('schema_sha256') == prov.digest(legacy_schema):
        prompt, schema = legacy_prompt, legacy_schema
    expected = {'plano_sha256': plan_hash, 'corpus_sha256': plan['corpus_digest'],
                'normas_sha256': prov.digest(norms), 'config_sha256': prov.digest(cfg),
                'prompt_sha256': prov.digest(prompt), 'schema_sha256': prov.digest(schema),
                'modelo': w.budget.policy['modelo'], 'politica_prosa': writing.PROSE_POLICY,
                'documento_sha256': prov.digest(document),
                'bibliografia_sha256': hashlib.sha256(bib.encode()).hexdigest()}
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError('Dependências ou artefatos da minuta alterados')
    corpus = json.loads(w.require('corpus/corpus_aprovado.json').read_text())
    documents = {item['documento']['id']: item['documento'] for item in corpus['incluidos']}
    bindings = manifest['paragrafos']
    if len(doc.sections) != len(plan['secoes']):
        raise ValueError('Seções divergentes')
    report = []
    used = set()
    offset = 0
    store = prov.CheckpointStore(w.checkpoint_for('redigir'))
    contracts = manifest.get('contratos_secoes')
    if contracts is not None and (not isinstance(contracts, list) or len(contracts) != len(plan['secoes']) or any(c not in ('D3', 'D4') for c in contracts)):
        raise ValueError('Contratos de seções inválidos')
    for section_index, (spec, section) in enumerate(zip(plan['secoes'], doc.sections)):
        section_prompt, section_schema = (legacy_prompt, legacy_schema) if contracts and contracts[section_index] == 'D3' else (prompt, schema)
        if section.id != spec['id'] or section.title != spec['titulo']:
            raise ValueError('Seção divergente do plano')
        entries = bindings[offset:offset + len(section.blocks)]
        if len(entries) != len(section.blocks) or not entries:
            raise ValueError('Vínculos de parágrafos incompletos')
        paragraphs = []
        for index, (binding, block) in enumerate(zip(entries, section.blocks), 1):
            if block.type != 'paragraph' or not block.content or block.content[0].type != 'text':
                raise ValueError('Bloco de minuta inválido')
            text = block.content[0].text
            ids = binding['evidencias']
            nature = {k: binding[k] for k in ('natureza_afirmacao',) if k in binding}
            if binding != {'secao_id': spec['id'], 'ordem': index, 'texto_sha256': prov.digest(text), 'evidencias': ids, **nature}:
                raise ValueError('Identidade ou hash de parágrafo divergente')
            paragraphs.append({'texto': text, 'evidencias': ids, **nature})
        response = {'paragrafos': paragraphs}
        writing.validate_section(response, spec, evidence)
        if writing.section_from_response(response, spec, evidence) != section.model_dump(mode='json'):
            raise ValueError('Citações do parágrafo não resolvidas ou divergentes')
        packet = [evidence[i] for i in spec['evidencias']]
        inputs = {'plano': plan_hash, 'secao': spec, 'evidencias': packet,
                  'corpus': prov.digest(json.loads(w.require('corpus/corpus_aprovado.json').read_text())),
                  'normas': prov.digest(norms), 'prompt': section_prompt, 'modelo': w.budget.policy['modelo'],
                  'config': cfg, 'schema': section_schema, 'politica': w.budget.sha, 'politica_prosa': writing.PROSE_POLICY}
        store.require_saved(prov.unit_key('redacao', inputs), response, lambda x: writing.validate_section(x, spec, evidence))
        for index, p in enumerate(paragraphs, 1):
            sources = []
            for i in p['evidencias']:
                entry = evidence[i]; used.add(i)
                if 'evidencia_normativa' in entry:
                    e = entry['evidencia_normativa']
                    sources.append({'id': i, 'fonte_id': entry['fonte'], 'tipo': 'NORMATIVA',
                                    'recorte': e, 'proveniencia': entry['registro_normativo_aprovado']})
                else:
                    e = entry['evidencia']
                    sources.append({'id': i, 'fonte_id': entry['fonte'], 'tipo': e['categoria'],
                                    'metadados_aprovados': entry['metadados_aprovados'],
                                    'classe': e['classe'], 'pagina_fisica_pdf': e['pagina_pdf'],
                                    'pagina_editorial': e.get('pagina_editorial') or None,
                                    'paginas_editoriais_documento': entry['metadados_aprovados']['paginas_editoriais'],
                                    'proveniencia_documento': documents[entry['fonte']], 'proveniencia_evidencia': e})
            report.append({'id': spec['id'] + ':' + str(index), 'secao_id': spec['id'], 'ordem': index,
                           'texto_sha256': prov.digest(p['texto']), 'evidencias': sources,
                           'citacoes_resolvidas': True, 'natureza_afirmacao_declarada': p.get('natureza_afirmacao', 'NAO_DECLARADA'), 'interpretacao_semantica': 'PENDENTE_D5'})
        offset += len(entries)
    if offset != len(bindings) or manifest['referencias'] != {i: evidence[i] for i in used}:
        raise ValueError('Referências ou vínculos excedentes/divergentes')
    keys = sorted({writing.bibliographic_key(evidence[i]['fonte']) for i in used})
    if doc.bibliography.entries_used != keys or writing.approved_bibliography(evidence, keys) != bib:
        raise ValueError('Bibliografia não resolvida no corpus aprovado')
    result = {'versao': 1, 'natureza': 'MINUTA_NAO_AUDITADA', 'auditoria_semantica': 'PENDENTE_D5',
              'fechamento_editorial': 'BLOQUEADO_D6', 'dependencias': expected, 'paragrafos': report}
    path = w.path('redacao/rastreabilidade.json')
    if path.exists() and json.loads(path.read_text()) != result:
        raise ValueError('Relatório existente divergente')
    if a.executar:
        scientific_corpus.publish(path, result)
    return {'estado': 'RASTREABILIDADE_ESTRUTURAL_VALIDADA', 'auditoria_semantica': 'PENDENTE_D5',
            'paragrafos': len(report), 'relatorio': str(path), 'gravado': a.executar}
