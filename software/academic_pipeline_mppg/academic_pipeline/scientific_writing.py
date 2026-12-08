"""Redação seccional vinculada a decisões científicas explícitas."""
from __future__ import annotations
import json
import re
import tomllib
import unicodedata
from types import SimpleNamespace
from typing import Literal
from academic_pipeline import scientific_corpus, scientific_normative, scientific_budget
from app_bundle.scripts.pipeline import scientific_provenance as prov
from app_bundle.scripts.pipeline.document_model import AcademicDocument, Section, DocumentMetadata
from app_bundle.scripts.pipeline.document_validator import cited_keys_from_document_model
from app_bundle.scripts.pipeline.bibtex_fields import format_field
import hashlib

# Closed lexical contract for model-generated prose, not a citation detector.
# The shared legacy renderer accepts raw TeX; do not expose that channel to D3.
PROSE_POLICY = 'PROSA_LITERAL_D3_V1'
PROSE_PUNCTUATION = frozenset(" .,:;!?\"'‘’“”«»–—-…")
PROMPT = ('Redija somente a seção solicitada usando exclusivamente as evidências fornecidas. '
          'Não invente fontes, citações ou resultados. Responda JSON no esquema solicitado. '
          'Em cada parágrafo forneça texto e IDs de evidências autorizadas em campos separados. '
          'Declare natureza_afirmacao como HIPOTESE, INFERENCIA_AUTOR, ACHADO_EMPIRICO ou NAO_DECLARADA. '
          'Use prosa literal em uma linha por parágrafo: letras, algarismos, espaços, vírgula, ponto, '
          'dois pontos, ponto e vírgula, aspas, apóstrofo, interrogação, exclamação e travessões. '
          'Não use parênteses, colchetes, chaves, barras, comandos LaTeX, Markdown, Org, URLs, DOI '
          'ou marcadores bibliográficos na prosa. Escreva percentuais por extenso e explique siglas '
          'em frases separadas. Citações serão inseridas exclusivamente pelo software. '
          'Respeite o tipo e a meta de palavras.')


def validate_literal_prose(text: str) -> None:
    """A positive alphabet, including Unicode letters/marks/decimal digits, not a denylist.

    Reject every character outside the grammar, including all TeX/Org control
    delimiters. Check compatibility-normalized form as well, without rewriting
    scientific text. Unmarked natural-language attributions remain D5 work.
    """
    if not text.strip() or not any(unicodedata.category(c).startswith('L') for c in text):
        raise ValueError('Prosa literal vazia ou sem conteúdo textual')
    for form in (text, unicodedata.normalize('NFKC', text)):
        if any(c not in PROSE_PUNCTUATION and unicodedata.category(c)[0] not in 'LM' and unicodedata.category(c) != 'Nd' for c in form):
            raise ValueError('Prosa literal D3 contém sintaxe reservada ou controle não permitido')
        # Org line-level structures must not be created by model output.
        if re.match(r'^\s*(?:[-:]|\d+\.\s)', form):
            raise ValueError('Prosa literal D3 contém marcador de bloco')
        compact = ''.join(form.casefold().split())
        if any(marker in compact for marker in ('doi:', 'http:', 'https:', 'www.')):
            raise ValueError('Identificador bibliográfico deve vir do corpus aprovado')


from pydantic import BaseModel, ConfigDict, Field

class ParagraphResponse(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    texto: str
    evidencias: list[str]
    natureza_afirmacao: Literal['HIPOTESE', 'INFERENCIA_AUTOR', 'ACHADO_EMPIRICO', 'NAO_DECLARADA'] = 'NAO_DECLARADA'

class SectionResponse(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    paragrafos: list[ParagraphResponse] = Field(min_length=1)


def response_schema():
    # The API strict schema requires every property; local validation still accepts
    # legacy D3 responses without a declared nature.
    schema = SectionResponse.model_json_schema()
    paragraph = schema['$defs']['ParagraphResponse']
    paragraph['required'] = list(paragraph['properties'])
    paragraph['properties']['natureza_afirmacao'].pop('default', None)
    return schema


def legacy_contract():
    """Contrato D3 original, inclusive o esquema anterior à natureza declarada."""
    prompt = PROMPT.replace('Declare natureza_afirmacao como HIPOTESE, INFERENCIA_AUTOR, ACHADO_EMPIRICO ou NAO_DECLARADA. ', '')
    schema = SectionResponse.model_json_schema()
    del schema['$defs']['ParagraphResponse']['properties']['natureza_afirmacao']
    return prompt, schema


def prepare(w, plan_path):
    from academic_pipeline.scientific_workflow import safe
    w.verify_inputs()
    scientific_corpus.run(w, SimpleNamespace(etapa='corpus'))
    corpus = json.loads(w.require('corpus/corpus_aprovado.json').read_text())
    path = safe(w.root, plan_path)
    if path.is_relative_to(w.out) or path.is_relative_to(w.checkpoint_store()) or path.is_relative_to(w.budget_root):
        raise ValueError('Plano de redação deve ficar fora das saídas e caches')
    raw = path.read_bytes(); plan = scientific_corpus.read_decisions(raw)
    # A seleção humana pode referir-se diretamente às seções do Wizard. A
    # conversão ocorre somente depois de revalidar os corpora nativos.
    norms = None
    if isinstance(plan, dict) and set(plan) == {'metadata', 'evidencias_por_secao', 'usar_normas'}:
        if type(plan['usar_normas']) is not bool: raise ValueError('Seleção normativa inválida')
        cfg = tomllib.loads(w.paths['config'].read_text(encoding='utf-8'))
        if 'planejamento_cientifico' not in cfg: raise ValueError('Planejamento científico ausente')
        if plan['usar_normas']:
            scientific_normative.run(w, SimpleNamespace(etapa='normas'))
            norms = json.loads(w.require('normativo/corpus_normativo_aprovado.json').read_text())
        from academic_pipeline.scientific_wizard import bind_writing_plan
        plan = bind_writing_plan({'estado':'NAO_APROVADO', 'planejamento':cfg['planejamento_cientifico']}, corpus, plan['metadata'], plan['evidencias_por_secao'], usar_normas=plan['usar_normas'], normas=norms)
    if not isinstance(plan, dict) or set(plan) != {'versao','corpus_digest','metadata','secoes','usar_normas'} or plan['versao'] != 1 or plan['corpus_digest'] != prov.digest(corpus) or type(plan['usar_normas']) is not bool:
        raise ValueError('Plano de redação inválido ou não vinculado ao corpus')
    metadata = DocumentMetadata.model_validate(plan['metadata'])
    # Evitar defaults pessoais/institucionais do modelo canônico.
    if set(plan['metadata']) != set(DocumentMetadata.model_fields): raise ValueError('Informe todos os metadados explicitamente')
    evidence = {}
    for item in corpus['incluidos']:
        source = item['documento']['id']
        for e in item['evidencias']:
            if e.get('autorizacao_redacao') != 'AUTORIZADA_PELO_RESPONSAVEL' or e['id_evidencia'] in evidence: raise ValueError('Evidência inválida ou duplicada')
            evidence[e['id_evidencia']] = {'fonte': source, 'metadados_aprovados': item['metadados_editoriais_confirmados'], 'evidencia': e}
    if plan['usar_normas']:
        if norms is None:
            scientific_normative.run(w, SimpleNamespace(etapa='normas'))
            norms = json.loads(w.require('normativo/corpus_normativo_aprovado.json').read_text())
        for item in norms['incluidos']:
            for e in item['recortes']:
                if e['id_evidencia_normativa'] in evidence: raise ValueError('ID de evidência duplicado')
                evidence[e['id_evidencia_normativa']] = {'fonte': item['fonte']['fonte']['id'], 'registro_normativo_aprovado': item['fonte'], 'evidencia_normativa': e}
    source_ids = {entry['fonte'] for entry in evidence.values()}
    if len({bibliographic_key(source) for source in source_ids}) != len(source_ids):
        raise ValueError('Colisão de chaves bibliográficas entre fontes')
    sections = plan['secoes']
    if not isinstance(sections,list) or not sections: raise ValueError('Seções obrigatórias')
    seen = set()
    for s in sections:
        if not isinstance(s,dict) or set(s)!={'id','titulo','tipo','meta_palavras','contexto','evidencias'}: raise ValueError('Seção inválida')
        if not all(isinstance(s[k],str) and s[k].strip() for k in ('id','titulo','tipo','contexto')) or not re.fullmatch(r'[A-Za-z0-9_-]+',s['id']) or s['id'] in seen: raise ValueError('Identidade ou contexto inválido')
        if type(s['meta_palavras']) is not int or not 1 <= s['meta_palavras'] <= 10000: raise ValueError('Meta inválida')
        ids=s['evidencias']
        if not isinstance(ids,list) or not ids or any(not isinstance(i,str) or i not in evidence for i in ids) or len(set(ids)) != len(ids): raise ValueError('Evidências não autorizadas')
        seen.add(s['id'])
    cfg=tomllib.loads(w.paths['config'].read_text())
    return plan, metadata, evidence, cfg, prov.digest(plan), norms


def bibliographic_key(source):
    """Stable citation key; preserve existing safe IDs and the original corpus identity."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError('Identidade bibliográfica vazia')
    if re.fullmatch(r'[A-Za-z0-9_:-]+', source):
        return source
    return 'mppg-src-' + hashlib.sha256(source.encode('utf-8')).hexdigest()


def validate_section(value, spec, evidence):
    response = SectionResponse.model_validate(value)
    blocks = []
    for paragraph in response.paragrafos:
        validate_literal_prose(paragraph.texto)
        ids = paragraph.evidencias
        if not ids or len(ids) != len(set(ids)) or any(i not in spec['evidencias'] or i not in evidence for i in ids):
            raise ValueError('IDs de evidência ausentes, repetidos ou não autorizados')
        # Chaves nativas são derivadas exclusivamente das evidências aprovadas.
        keys = list(dict.fromkeys(bibliographic_key(evidence[i]['fonte']) for i in ids))
        blocks.append({'type': 'paragraph', 'content': [
            {'type': 'text', 'text': paragraph.texto},
            {'type': 'citation', 'keys': keys}]})
    Section.model_validate({'id': spec['id'], 'title': spec['titulo'], 'blocks': blocks})
    return response.model_dump(mode='json', exclude_unset=True)

def section_from_response(value, spec, evidence):
    value = validate_section(value, spec, evidence)
    paragraphs = []
    for paragraph in value['paragrafos']:
        citations = []
        for i in paragraph['evidencias']:
            entry = evidence[i]
            citation = {'type': 'citation', 'keys': [bibliographic_key(entry['fonte'])], 'prefix': ' '}
            if 'evidencia_normativa' in entry:
                locator = entry['evidencia_normativa']['dispositivo']
                # Suffix is visible in native renderers; it is approved data,
                # but must not introduce executable markup into those renderers.
                for form in (locator, unicodedata.normalize('NFKC', locator)):
                    if not form.strip() or any(c not in PROSE_PUNCTUATION | frozenset('§()') and unicodedata.category(c)[0] not in 'LM' and unicodedata.category(c) != 'Nd' for c in form):
                        raise ValueError('Dispositivo normativo contém sintaxe não suportada')
                citation['suffix'] = ' — ' + locator
            else:
                locator = entry['evidencia'].get('pagina_editorial')
                if locator is not None and str(locator).strip():
                    locator = str(locator)
                    for form in (locator, unicodedata.normalize('NFKC', locator)):
                        if any(c not in PROSE_PUNCTUATION and unicodedata.category(c)[0] not in 'LM' and unicodedata.category(c) != 'Nd' for c in form):
                            raise ValueError('Página editorial contém sintaxe não suportada')
                    citation['suffix'] = ' — p. ' + locator
            if citation not in citations:
                citations.append(citation)
        content = [{'type': 'text', 'text': paragraph['texto']}, *citations]
        if 'natureza_afirmacao' in paragraph:
            labels = {'HIPOTESE': 'Hipótese', 'INFERENCIA_AUTOR': 'Inferência do autor',
                      'ACHADO_EMPIRICO': 'Achado empírico', 'NAO_DECLARADA': 'Não declarada'}
            content.append({'type': 'text', 'text': ' [Natureza declarada: ' + labels[paragraph['natureza_afirmacao']] + ']'} )
        paragraphs.append({'type': 'paragraph', 'content': content})
    return Section.model_validate({'id': spec['id'], 'title': spec['titulo'], 'blocks': paragraphs}).model_dump(mode='json')


def approved_bibliography(evidence, keys):
    """Serialize only approved records into the bibliography used by native renderers."""
    records = {}
    for entry in evidence.values():
        key = bibliographic_key(entry['fonte'])
        if key not in keys:
            continue
        if not re.fullmatch(r'[A-Za-z0-9_:-]+', key):
            raise ValueError('Chave bibliográfica inválida')
        if 'metadados_aprovados' in entry:
            m = entry['metadados_aprovados']
            fields = {'title': m['titulo'], 'author': ' and '.join(m['autores']), 'year': m['ano']}
            mapping = {'periodico': 'journaltitle', 'volume': 'volume', 'numero': 'number',
                       'booktitle': 'booktitle', 'editor': 'editor', 'publisher': 'publisher',
                       'location': 'location', 'edition': 'edition', 'doi': 'doi',
                       'isbn': 'isbn', 'issn': 'issn', 'url': 'url', 'urldate': 'urldate'}
            fields.update({dst: m[src] for src, dst in mapping.items() if m.get(src)})
            if m['paginas_editoriais'] not in ('SEM_FOLIO', 'NAO_CONFIRMADA'):
                fields['pages'] = m['paginas_editoriais']
            kind = m['tipo']
        else:
            source = entry['registro_normativo_aprovado']['fonte']
            fields = {'title': source['titulo'], 'author': '{' + source['orgao'] + '}', 'url': source['url']}
            kind = 'misc'
        value = '@' + kind + '{' + key + ',\n  ' + ',\n  '.join(format_field(k, v) for k, v in fields.items()) + '\n}\n'
        if key in records and records[key] != value:
            raise ValueError('ID de fonte com metadados divergentes')
        records[key] = value
    if set(records) != set(keys):
        raise ValueError('Bibliografia aprovada incompleta')
    return '\n'.join(records[k] for k in sorted(records))


def run(w, a):
    plan, metadata, evidence, cfg, plan_hash, norms = prepare(w,a.plano_redacao)
    if not w.budget: raise ValueError('Redação exige política de orçamento')
    model=w.budget.policy['modelo']
    if not a.executar:
        return {'plano_redacao_sha256':plan_hash,'secoes':len(plan['secoes']),'modelo':model,'rede':False,'gravado':False}
    if a.confirmar_sha256 != plan_hash or not a.responsavel or not a.responsavel.strip(): raise ValueError('Confirme o digest do plano e informe responsável')
    if a.autorizar_orcamento_sha256 != w.budget.sha: raise ValueError('Confirme a política orçamentária')
    w.budget.initialize()
    store=prov.CheckpointStore(w.checkpoint_for('redigir'))
    # Both response models declare strict required fields and forbid extras.
    schema=response_schema()
    results=[]
    paragraph_bindings=[]
    contracts=[]
    for spec in plan['secoes']:
        packet=[evidence[i] for i in spec['evidencias']]
        inputs={'plano':plan_hash,'secao':spec,'evidencias':packet,'corpus':prov.digest(json.loads(w.require('corpus/corpus_aprovado.json').read_text())), 'normas':prov.digest(norms), 'prompt':PROMPT,'modelo':model,'config':cfg,'schema':schema,'politica':w.budget.sha,'politica_prosa':PROSE_POLICY}
        key=prov.unit_key('redacao',inputs)
        legacy_prompt, legacy_schema = legacy_contract()
        legacy_inputs = dict(inputs, prompt=legacy_prompt, schema=legacy_schema)
        legacy_key = prov.unit_key('redacao', legacy_inputs)
        # A pending legacy request is just as ambiguous as a pending current one.
        # Inspect both before allowing a new request, even when the other is complete.
        for candidate in (legacy_key, key):
            body = store._load(store._path(candidate), candidate)
            if body is not None and body['status'] == 'pending':
                raise prov.PendingCheckpoint('Execução anterior indeterminada; não repetir automaticamente: ' + candidate)
        if store._load(store._path(legacy_key), legacy_key) is not None:
            key = legacy_key
            contracts.append('D3')
        else:
            contracts.append('D4')
        def compute():
            from academic_pipeline.default_runtime import make_client
            client, effective = make_client(model)
            if effective != model: raise ValueError('Modelo divergente')
            if str(client.base_url).rstrip('/') != 'https://api.openai.com/v1': raise ValueError('Endpoint não coberto pelo orçamento')
            client=scientific_budget.BudgetClient(client,w.budget,'redigir')
            messages=[{'role':'system','content':PROMPT},{'role':'user','content':json.dumps({'secao':spec,'pesquisa':cfg['pesquisa'],'evidencias':packet},ensure_ascii=False)}]
            response=client.chat.completions.create(model=model,messages=messages,response_format={'type':'json_schema','json_schema':{'name':'secao','strict':True,'schema':schema}})
            return json.loads(response.choices[0].message.content)
        section,_=store.get_or_compute(key,lambda x:validate_section(x,spec,evidence),compute)
        results.append(section_from_response(section, spec, evidence))
        for index, paragraph in enumerate(section['paragrafos'], 1):
            paragraph_bindings.append({'secao_id': spec['id'], 'ordem': index,
                'texto_sha256': prov.digest(paragraph['texto']),
                'evidencias': list(paragraph['evidencias']),
                **({'natureza_afirmacao': paragraph['natureza_afirmacao']} if 'natureza_afirmacao' in paragraph else {})})
    if prepare(w,a.plano_redacao) != (plan, metadata, evidence, cfg, plan_hash, norms): raise ValueError('Entradas alteradas durante redação')
    keys = sorted({k for s in results for k in cited_keys_from_document_model(AcademicDocument(metadata=metadata,sections=[s]))})
    bibliography = approved_bibliography(evidence, keys)
    document=AcademicDocument(metadata=metadata,sections=results,bibliography={'bib_path':'referencias_aprovadas.bib','entries_used':keys}, diagnostics={'warnings':['MINUTA_NAO_AUDITADA: rastreabilidade D4, auditoria semântica D5 e fechamento D6 pendentes.']})
    target=w.path('redacao/documento.json')
    document_value = document.model_dump(mode='json')
    manifest = {'versao': 1, 'natureza': 'MINUTA_NAO_AUDITADA',
                'auditoria_semantica': 'PENDENTE_D5', 'rastreabilidade': 'PENDENTE_D4',
                'fechamento_editorial': 'BLOQUEADO_D6', 'documento_sha256': prov.digest(document_value),
                'bibliografia_sha256': hashlib.sha256(bibliography.encode('utf-8')).hexdigest(),
                'plano_sha256': plan_hash, 'corpus_sha256': plan['corpus_digest'],
                'normas_sha256': prov.digest(norms), 'modelo': model,
                'config_sha256': prov.digest(cfg), 'prompt_sha256': prov.digest(PROMPT),
                'schema_sha256': prov.digest(schema), 'politica_prosa': PROSE_POLICY,
                'paragrafos': paragraph_bindings,
                'referencias': {i: evidence[i] for p in paragraph_bindings for i in p['evidencias']}}
    if all(c == 'D3' for c in contracts):
        legacy_prompt, legacy_schema = legacy_contract()
        manifest['prompt_sha256'] = prov.digest(legacy_prompt)
        manifest['schema_sha256'] = prov.digest(legacy_schema)
    elif 'D3' in contracts:
        manifest['contratos_secoes'] = contracts
    manifest_path = w.path('redacao/manifesto_minuta.json')
    bib_path = w.path('redacao/referencias_aprovadas.bib')
    if bib_path.exists() and bib_path.read_text(encoding='utf-8') != bibliography:
        raise ValueError('Bibliografia existente divergente')
    # Verificar ambos antes de gravar para não sobrescrever uma execução diferente.
    for path, value in ((target, document_value), (manifest_path, manifest)):
        if path.exists() and json.loads(path.read_text()) != value:
            raise ValueError('Artefato existente divergente')
    if not bib_path.exists():
        bib_path.parent.mkdir(parents=True, exist_ok=True)
        bib_path.write_text(bibliography, encoding='utf-8')
    scientific_corpus.publish(manifest_path, manifest)
    scientific_corpus.publish(target, document_value)
    return {'documento':str(target),'manifesto':str(manifest_path),'estado':'MINUTA_NAO_AUDITADA','secoes':len(results),'plano_redacao_sha256':plan_hash} 
