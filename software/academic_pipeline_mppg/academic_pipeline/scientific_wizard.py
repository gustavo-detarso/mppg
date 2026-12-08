"""Planejamento científico complementar ao gerador TOML, sem acesso à rede."""
from __future__ import annotations
import json
import re
import tomllib
from pathlib import Path
from academic_pipeline.scientific_workflow import Workflow, safe, separate_inputs_from_output
from academic_pipeline.scientific_budget import load_policy
from app_bundle.scripts.pipeline.academic_pipeline_toml_generator_interativo import _persist_research_values_in_project_model

ROLES = {'teorica', 'empirica', 'metodologica', 'normativa'}


def collect(config_path, ask):
    config_path = Path(config_path).resolve(strict=True)
    root = config_path.parent
    cfg = tomllib.loads(config_path.read_text(encoding='utf-8'))
    research = cfg.get('pesquisa', {})
    def q(label, default=''):
        return ask(label, str(default)).strip() or str(default)
    def required(label, default=''):
        value = q(label, default)
        if not value: raise ValueError(label + ': valor obrigatório')
        return value
    def number(label, default, minimum=0):
        try: value = int(q(label, default))
        except ValueError: raise ValueError(label + ': inteiro inválido') from None
        if value < minimum: raise ValueError(label + ': valor inválido')
        return value
    fields = [('tema','Tema'), ('pergunta_pesquisa','Pergunta de pesquisa'),
              ('objetivo','Objetivos'), ('tipo_estudo','Metodologia'), ('recorte','Recorte científico')]
    intent = {key: required(label, research.get(key, '')) for key, label in fields}
    intent['tipos_fontes'] = [x.strip() for x in required('Tipos de fontes (separados por vírgula)').split(',') if x.strip()]
    intent['buscas'] = [x.strip() for x in required('Buscas (separadas por ponto e vírgula)').split(';') if x.strip()]
    if not intent['tipos_fontes'] or not intent['buscas']: raise ValueError('Tipos de fontes e buscas obrigatórios')
    intent['fontes_obrigatorias'] = []
    for i in range(number('Quantidade de fontes obrigatórias', 0)):
        name = required(f'Fonte obrigatória {i+1}: identificador')
        role = required(f'Fonte obrigatória {i+1}: papel (teorica, empirica, metodologica, normativa)').lower()
        if role not in ROLES: raise ValueError('Papel de fonte inválido: '+role)
        if any(s['id'] == name for s in intent['fontes_obrigatorias']): raise ValueError('Fonte obrigatória duplicada')
        intent['fontes_obrigatorias'].append({'id':name, 'papel':role})
    intent['secoes'] = []
    for i in range(number('Quantidade de seções', 1, 1)):
        title = required(f'Seção {i+1}: título')
        kind = required(f'Seção {i+1}: tipo', 'desenvolvimento')
        target = number(f'Seção {i+1}: meta de palavras', 500, 1)
        if target > 10000: raise ValueError('Meta de palavras excede 10000')
        context = required(f'Seção {i+1}: contexto', intent['objetivo'])
        intent['secoes'].append({'id': f's{i+1}', 'titulo':title, 'tipo':kind, 'meta_palavras':target, 'contexto':context, 'evidencias':[]})
    intent['criterios_inclusao'] = [x.strip() for x in required('Critérios de inclusão (separados por ponto e vírgula)').split(';') if x.strip()]
    intent['criterios_exclusao'] = [x.strip() for x in required('Critérios de exclusão (separados por ponto e vírgula)').split(';') if x.strip()]
    if not intent['criterios_inclusao'] or not intent['criterios_exclusao']: raise ValueError('Critérios de elegibilidade obrigatórios')
    intent['normas'] = q('Normas opcionais')
    execution = required('Identificador da execução', 'pesquisa')
    candidates = required('Candidatos JSON, caminho relativo', 'candidatos.json')
    manifest = required('Manifesto JSON, caminho relativo', 'manifesto.json')
    sources = required('Diretório de fontes, caminho relativo', 'fontes')
    policy = required('Política de orçamento JSON, caminho relativo', 'orcamento.json')
    count = number('Número de registros', 1, 1)
    block = required('Identificador do bloco', 'busca_1')
    quota = number('Quota do bloco', 1, 1)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', execution) or not re.fullmatch(r'[A-Za-z0-9_-]+', block): raise ValueError('Identificador inválido')
    if block not in {f'busca_{i}' for i in range(1, len(intent['buscas']) + 1)}:
        raise ValueError('Bloco de quota não corresponde a uma busca planejada')
    paths = [safe(root, n) for n in (candidates, manifest, sources, policy)]
    if paths[3].exists():
        budget, _ = load_policy(paths[3])
        if budget['modelo'] != cfg.get('openai', {}).get('model'): raise ValueError('Modelo do orçamento diverge do TOML')
    outputs = [root/'plano_cientifico.json', root/'planejamento_cientifico.json', root/'config_cientifica.toml']
    workflow_out = safe(root, 'cientifico/' + execution)
    separate_inputs_from_output(workflow_out, outputs[0], outputs[2], *paths)
    from app_bundle.scripts.pipeline.scientific_provenance import separate_store
    separate_store(safe(root, 'cientifico/.orcamento'), workflow_out, outputs[0], outputs[2], *paths)
    if any(p == out or out.is_relative_to(p) or p.is_relative_to(out) for p in [config_path, *paths] for out in outputs):
        raise ValueError('colisão entre entrada e artefato gerado')
    if len(set(paths)) != len(paths): raise ValueError('colisão entre entradas')
    for path in (paths[0], paths[1], paths[3]):
        if path.exists() and not path.is_file(): raise ValueError('Entrada deve ser arquivo: ' + str(path))
    if paths[2].exists() and not paths[2].is_dir(): raise ValueError('Fontes devem ser diretório')
    if any(p.exists() or p.is_symlink() for p in outputs): raise ValueError('Plano de destino já existe')
    # Atualizar os campos reconhecidos pelo runtime sem alterar os perfis editoriais.
    _persist_research_values_in_project_model(config_path, intent, tuple(k for k, _ in fields))
    text = config_path.read_text(encoding='utf-8')
    # Substituir apenas as estratégias, preservando as demais opções PRISMA.
    text = re.sub(r'(?ms)^\s*\[\[busca_prisma\.estrategias\]\][^\n]*\n.*?(?=^\s*\[{1,2}[^\n]+\]{1,2}\s*(?:#.*)?$|\Z)', '\n', text)
    strategies = ''.join('\n[[busca_prisma.estrategias]]\nid = '+json.dumps(f'busca_{i}')+'\nrotulo = '+json.dumps(query, ensure_ascii=False)+'\nconsultas = '+json.dumps([query], ensure_ascii=False)+'\n' for i, query in enumerate(intent['buscas'], 1))
    if not re.search(r'(?m)^\s*\[busca_prisma\]\s*$', text):
        text += '\n[busca_prisma]\n'
    # Critérios pertencem à tabela consumida pela pré-triagem.
    def update_criteria(match):
        body = match.group(0)
        for key in ('criterios_inclusao', 'criterios_exclusao'):
            body = re.sub(r'(?ms)^[ \t]*'+key+r'[ \t]*=[ \t]*\[.*?\][ \t]*(?:#.*)?$', '', body)
        return body.rstrip()+'\n'+''.join(k+' = '+json.dumps(intent[k], ensure_ascii=False)+'\n' for k in ('criterios_inclusao','criterios_exclusao'))+'\n'
    text = re.sub(r'(?ms)^\[busca_prisma\][^\n]*\n.*?(?=^\[|\Z)', update_criteria, text, count=1)
    text = text.rstrip() + '\n' + strategies
    # A cópia de pesquisa conserva somente as tabelas usadas pelos adaptadores.
    sections = re.split(r'(?m)(?=^[ \t]*\[{1,2}[^\n]+\]{1,2}[ \t]*(?:#.*)?$)', text)
    selected = []
    for section in sections:
        match = re.match(r'[ \t]*\[{1,2}([^\]]+)\]{1,2}', section)
        if match and match.group(1).split('.')[0] in {'pesquisa','busca_prisma','openai'}:
            selected.append(section)
    prefix = cfg.get('paths', {}).get('research_prefix') or 'relatorio_prisma'
    scientific = '[pipeline]\nexecutar_documento = false\n[paths]\nresearch_prefix = '+json.dumps(prefix, ensure_ascii=False)+'\n\n'+''.join(selected)
    if not any(re.match(r'\s*\[busca_prisma\]', s) for s in selected): scientific += '\n[busca_prisma]\n'
    scientific += '\n[planejamento_cientifico]\n'
    planning_start = scientific.index('[planejamento_cientifico]')
    scientific += 'tipos_fontes = '+json.dumps(intent['tipos_fontes'], ensure_ascii=False)+'\n'
    scientific += 'buscas = '+json.dumps(intent['buscas'], ensure_ascii=False)+'\n'
    scientific += 'normas = '+json.dumps(intent['normas'], ensure_ascii=False)+'\n'
    if not intent['fontes_obrigatorias']:
        scientific += 'fontes_obrigatorias = []\n'
    for source in intent['fontes_obrigatorias']:
        scientific += '\n[[planejamento_cientifico.fontes_obrigatorias]]\n' + ''.join(k+' = '+json.dumps(v, ensure_ascii=False)+'\n' for k,v in source.items())
    for section in intent['secoes']:
        scientific += '\n[[planejamento_cientifico.secoes]]\n' + ''.join(k+' = '+(str(v) if isinstance(v,int) else json.dumps(v,ensure_ascii=False))+'\n' for k,v in section.items())
    tomllib.loads(scientific)
    # Executa a mesma validação offline usada pela etapa de pré-triagem.
    import tempfile
    from app_bundle.scripts.pipeline.prisma_pretriagem_reuso import prepare
    with tempfile.TemporaryDirectory() as directory:
        diagnostic = Path(directory) / 'config.toml'
        diagnostic.write_text(scientific, encoding='utf-8')
        if paths[0].exists():
            prepare(diagnostic, paths[0], count)
    if paths[1].exists() and paths[2].is_dir():
        from app_bundle.scripts.pipeline.prisma_consolidacao_reuso import local_sources
        available = {item['id'] for item in local_sources(paths[1], paths[2])}
        missing = {item['id'] for item in intent['fontes_obrigatorias'] if item['papel'] != 'normativa'} - available
        if missing: raise ValueError('Fontes obrigatórias ausentes no manifesto: '+', '.join(sorted(missing)))
    if 'planejamento_cientifico' in tomllib.loads(text): raise ValueError('Planejamento científico já existe no TOML')
    config_path.write_text(text.rstrip()+'\n\n'+scientific[planning_start:], encoding='utf-8')
    outputs[2].write_text(scientific, encoding='utf-8')
    plan = dict(versao=1, execucao=execution, config=outputs[2].name, candidatos=candidates, manifesto=manifest, fontes=sources, registros=count, quotas={block:quota}, orcamento=policy)
    outputs[0].write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    ready = all(p.is_file() for p in (paths[0], paths[1], paths[3])) and paths[2].is_dir()
    if ready:
        Workflow(root, outputs[0].name)
    diagnostics = {'pretriagem': 'PRONTA' if paths[0].is_file() else 'PENDENTE: candidatos',
                   'consolidacao': 'PRONTA' if paths[1].is_file() and paths[2].is_dir() else 'PENDENTE: manifesto e fontes',
                   'orcamento': 'PRONTA' if paths[3].is_file() else 'PENDENTE: política de orçamento',
                   'redacao': 'PENDENTE: corpus aprovado e seleção de evidências'}
    outputs[1].write_text(json.dumps({'versao':1,'planejamento':intent,'estado':'NAO_APROVADO','diagnostico':diagnostics},ensure_ascii=False,indent=2),encoding='utf-8')
    return outputs[0]


def bind_writing_plan(planning, corpus, metadata, evidence_by_section, *, usar_normas=False, normas=None):
    """Constrói proposta de redação a partir de corpus já aprovado e seleção explícita.

    Não aprova corpus nem evidências; a validação integral continua em
    scientific_writing.prepare, antes de qualquer redação.
    """
    from academic_pipeline.scientific_corpus import digest
    if planning.get('estado') != 'NAO_APROVADO' or corpus.get('natureza') != 'CORPUS_ACADEMICO_APROVADO_PELO_RESPONSAVEL':
        raise ValueError('Planejamento ou corpus incompatível')
    intent = planning['planejamento']
    included = {item['documento']['id']: item for item in corpus['incluidos']}
    for source in (s for s in intent.get('fontes_obrigatorias', []) if s['papel'] != 'normativa'):
        if source['id'] not in included or source['papel'] not in ROLES:
            raise ValueError('Fonte obrigatória não incluída no corpus')
    sections = intent['secoes']
    if set(evidence_by_section) != {s['id'] for s in sections}:
        raise ValueError('Selecione evidências para cada seção')
    allowed = {e['id_evidencia'] for item in included.values() for e in item['evidencias'] if e.get('autorizacao_redacao') == 'AUTORIZADA_PELO_RESPONSAVEL'}
    if usar_normas:
        if not isinstance(normas, dict) or normas.get('natureza') != 'CORPUS_NORMATIVO_APROVADO_PELO_RESPONSAVEL':
            raise ValueError('Corpus normativo não aprovado')
        norm_items = normas['incluidos']
        norm_ids = {item['fonte']['fonte']['id'] for item in norm_items}
        if any(s['id'] not in norm_ids for s in intent.get('fontes_obrigatorias', []) if s['papel'] == 'normativa'):
            raise ValueError('Fonte normativa obrigatória não incluída')
        allowed.update(e['id_evidencia_normativa'] for item in norm_items for e in item['recortes'])
    elif any(s['papel'] == 'normativa' for s in intent.get('fontes_obrigatorias', [])):
        raise ValueError('Fonte normativa obrigatória exige corpus normativo')
    result = []
    for section in sections:
        ids = evidence_by_section[section['id']]
        if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)) or not set(ids) <= allowed:
            raise ValueError('Evidências ausentes ou não autorizadas')
        result.append({**section, 'evidencias': ids})
    return {'versao': 1, 'corpus_digest': digest(corpus), 'metadata': metadata, 'secoes': result, 'usar_normas': usar_normas}


def corpus_review_guidance(planning, proposal):
    """Anota o modelo nativo de decisões sem escolher inclusão ou evidências."""
    from academic_pipeline.scientific_corpus import template
    intent = planning['planejamento']
    if planning.get('estado') != 'NAO_APROVADO':
        raise ValueError('Planejamento incompatível')
    decisions = template(proposal)
    required = {source['id']: source['papel'] for source in intent.get('fontes_obrigatorias', []) if source['papel'] != 'normativa'}
    ids = {row['id'] for row in decisions['decisoes']}
    if not set(required) <= ids:
        raise ValueError('Fonte obrigatória ausente da proposta de corpus')
    guidance = [{'id': row['id'], 'papel_planejado': required.get(row['id']),
                 'tipos_fontes_planejados': intent['tipos_fontes']}
                for row in decisions['decisoes']]
    return {'modelo_decisoes': decisions, 'orientacoes': guidance,
            'secoes_planejadas': intent['secoes'], 'estado': 'NAO_APROVADO'}
