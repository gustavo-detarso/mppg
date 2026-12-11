"""R13-F.1.3: read-only bridge for the frozen R09 single-researcher protocol.
No screening decisions, network, promotion, or native strict-RSL handoff.
"""
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from .adapter import prepare_document, summary, av
from .revisao_semantica import require

METHOD='REVISAO_SISTEMATIZADA_PESQUISADOR_UNICO'
STATE='METODO_HOMOLOGADO_CRITERIOS_OPERACIONAIS_PROPOSTOS_COBERTURA_PENDENTE'
HUMAN_FIELDS=('decisao_humana','criterio','justificativa','data_decisao','observacoes_humanas')
HUMAN_HEADER=('id_registro','ano','titulo','autores','periodico','doi','url','url_pdf_aberto','resumo','fontes','consultas_busca','indicador_recorte_metadado',*HUMAN_FIELDS)
AI_HEADER=('id_registro','recomendacao_ia','escore_aderencia_ia','confianca_ia','bloco_tematico_ia','criterio_inclusao_ia','criterio_exclusao_ia','justificativa_ia')
LABELS={'PROVAVEL_EXCLUSAO','INCERTO_METADADOS','REVISAR_HUMANO','PRIORIDADE_ALTA'}


def sha(raw): return hashlib.sha256(raw).hexdigest()


def file_inside(root, rel):
    root=Path(root).resolve(strict=True); rel=Path(rel)
    require(not rel.is_absolute() and '..' not in rel.parts and bool(rel.parts),'Caminho inválido')
    p=root
    for part in rel.parts:
        p=p/part; require(not p.is_symlink(),'Symlink não autorizado')
    require(p.is_file() and p.resolve().is_relative_to(root),'Arquivo ausente ou fora do projeto')
    return p


def pinned(root, rel, expected):
    p=file_inside(root,rel); raw=p.read_bytes(); require(sha(raw)==expected,'SHA256 divergente: '+str(rel)); return raw


def json_object(raw):
    def pairs(items):
        obj={}
        for k,v in items:
            require(k not in obj,'Chave JSON duplicada'); obj[k]=v
        return obj
    obj=json.loads(raw,object_pairs_hook=pairs); require(type(obj) is dict,'Objeto JSON esperado'); return obj


def parse_csv(raw, header):
    text=raw.decode('utf-8-sig'); line=text.splitlines()[0] if text else ''
    delim=next((d for d in (',',';','\t') if tuple(next(csv.reader([line],delimiter=d)))==header),None)
    require(delim is not None,'Cabeçalho CSV divergente')
    reader=csv.DictReader(io.StringIO(text,newline=''),delimiter=delim,strict=True); rows={}
    for r in reader:
        require(set(r)==set(header) and all(type(x) is str for x in r.values()),'Linha CSV inválida')
        ident=r['id_registro']; require(bool(ident) and ident==ident.strip() and ident not in rows,'ID ausente ou duplicado'); rows[ident]=r
    return rows


def inspect_snapshot(project, r09_rel, pins):
    """Pins come from the operator's prior audit, not from the files being checked.
    Frozen starting snapshot only; later human decisions need a separate versioned import.
    """
    root=Path(project).resolve(strict=True); r09=Path(r09_rel)
    require(set(pins)=={'protocolo','decisao','triagem','apoio'},'Pins incompletos')
    protocol=json_object(pinned(root,r09/'protocolo_r09.json',pins['protocolo']))
    prior=protocol['substitui_metodologicamente']
    require(prior['preservar_original'] is True and prior['sha256']==pins['decisao'],'Vínculo metodológico inválido')
    old=json_object(pinned(root,prior['arquivo'],pins['decisao']))
    require(old['metodo_aprovado']=='RSL_METODOS_MISTOS_JBI','Decisão anterior inesperada')
    require(protocol['metodo']==METHOD and protocol['estado']==STATE,'Método ou estado divergente')
    dec=protocol['decisoes']; fin=protocol['financeiro']; integ=protocol['integracao']
    require(type(dec['revisores_humanos']) is int and dec['revisores_humanos']==1 and dec['ia_substitui_revisor'] is False,'Governança humana divergente')
    require(fin['pago_bloqueado'] is True and type(fin['novas_chamadas_autorizadas']) is int and fin['novas_chamadas_autorizadas']==0,'Bloqueio financeiro divergente')
    require(integ['motor_rsl_estrito_preservado'] is True,'RSL estrita não preservada')
    source=protocol['origem']; require(source['historico_exploratorio'] is True and source['data_inicio_exploracao_anterior_ao_protocolo'] is True,'Origem exploratória divergente')
    pinned(root,source['pretriagem'],source['pretriagem_sha256'])
    humans=parse_csv(pinned(root,r09/'triagem_humana.csv',pins['triagem']),HUMAN_HEADER)
    ai=parse_csv(pinned(root,r09/'apoio_ia_r07.csv',pins['apoio']),AI_HEADER)
    require(humans.keys()==ai.keys() and len(humans)==source['candidatos']==old['candidatos_preservados'],'IDs ou quantidade divergentes')
    require(all(not r[k].strip() for r in humans.values() for k in HUMAN_FIELDS),'Snapshot humano não está vazio; importar em versão própria')
    require(all(r['recomendacao_ia'] in LABELS for r in ai.values()),'Recomendação exploratória inválida')
    bundles=[]; docs=set(); hashes=set(); sources=[]
    for s in protocol['fontes_contextuais']:
        ident=s['id']; h=s['sha256']; require(ident not in docs and h not in hashes,'Fonte contextual duplicada'); docs.add(ident); hashes.add(h)
        require(ident and Path(ident).name==ident and ident not in ('.','..'),'ID de fonte inválido')
        path=file_inside(root,'fontes/'+ident+'.pdf'); require(av.sha(path)==h,'PDF contextual divergente')
        pages=av.extract(path); require(av.sha(path)==h,'PDF alterado na extração')
        b=prepare_document({'id':ident,'sha256':h,'paginas':pages}); bundles.append(b); sources.append(summary(b))
    require(bool(bundles),'Fontes contextuais ausentes')
    # Revalidate pins after extraction; callers should use a quiescent local project.
    for rel, expected in [(r09/'protocolo_r09.json',pins['protocolo']),(prior['arquivo'],pins['decisao']),(r09/'triagem_humana.csv',pins['triagem']),(r09/'apoio_ia_r07.csv',pins['apoio']),(source['pretriagem'],source['pretriagem_sha256'])]: pinned(root,rel,expected)
    return bundles, {'versao':'r13f-1.3','metodo':METHOD,'estado_protocolo':STATE,'registros':len(humans),'ids_conciliados':len(ai),'decisoes_humanas':0,'recomendacoes_exploratorias':dict(sorted(Counter(r['recomendacao_ia'] for r in ai.values()).items())),'com_resumo':sum(bool(r['resumo'].strip()) for r in humans.values()),'com_link_pdf':sum(bool(r['url_pdf_aberto'].strip()) for r in humans.values()),'fontes_contextuais':sources,'evidencias_aprovadas':0,'handoff_rsl_estrita':False,'pago_bloqueado':True,'chamadas_api':0,'bloqueios':['CRITERIOS_OPERACIONAIS_PENDENTES','COBERTURA_PENDENTE','TRIAGEM_HUMANA_PENDENTE','VALIDACAO_TEXTO_COMPLETO_PENDENTE','AUTORIZACAO_FINANCEIRA_PENDENTE']}
