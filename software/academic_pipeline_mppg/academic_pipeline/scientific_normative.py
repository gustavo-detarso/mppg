"""Corpus normativo separado do PRISMA acadêmico. Nenhuma inferência de vigência."""
from __future__ import annotations
from datetime import date, datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import tempfile
import unicodedata
from app_bundle.scripts.pipeline import safe_bibliographic_http as http
from academic_pipeline.scientific_corpus import read_decisions

STAGES=('adquirir-normas','aprovar-normas','normas')
MARK='[MPPG_TEXTO_RISCADO]'
END='[/MPPG_TEXTO_RISCADO]'
LIMIT=http.HTML_LIMIT

def sha(b): return hashlib.sha256(b).hexdigest()
def norm(s): return ' '.join(''.join(c for c in unicodedata.normalize('NFKD',s) if not unicodedata.combining(c)).casefold().split())
def text(v): return isinstance(v,str) and bool(v.strip()) and len(v)<=4000

def day(v):
    if not isinstance(v,str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}',v): raise ValueError('Data ISO obrigatória')
    d=date.fromisoformat(v)
    if d>datetime.now(timezone.utc).date(): raise ValueError('Data futura recusada')
    return d

def url(v):
    ep=http.endpoint(v)
    if ep.scheme!='https' or ep.secret_query or '?' in ep.target or '#' in v: raise ValueError('URL normativa HTTPS sem credenciais, consulta ou fragmento exigida')
    return ep.url

def manifest(raw):
    m=read_decisions(raw)
    if not isinstance(m,dict) or set(m)!={'versao','fontes'} or type(m['versao']) is not int or m['versao']!=1 or not isinstance(m['fontes'],list) or not 1<=len(m['fontes'])<=100: raise ValueError('Manifesto normativo inválido')
    ids=set(); urls=set()
    for r in m['fontes']:
        required={'id','titulo','orgao','jurisdicao','identidade','url','obrigatoria'}
        if not isinstance(r,dict) or not required<=set(r) or set(r)-required-{'local'}: raise ValueError('Campos normativos inválidos')
        if not isinstance(r['id'],str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',r['id']) or r['id'] in ids: raise ValueError('ID normativo inválido ou duplicado')
        if not all(text(r[k]) for k in ('titulo','orgao','jurisdicao','identidade')) or len(norm(r['identidade']))<12 or type(r['obrigatoria']) is not bool: raise ValueError('Identidade normativa insuficiente')
        u=url(r['url'])
        if u in urls: raise ValueError('URL normativa duplicada')
        ids.add(r['id']); urls.add(u)
        if 'local' in r:
            l=r['local']
            if not isinstance(l,dict) or set(l)!={'arquivo','sha256','data_acesso'} or not text(l['arquivo']) or not isinstance(l['sha256'],str) or not re.fullmatch('[a-f0-9]{64}',l['sha256']): raise ValueError('Origem local inválida')
            day(l['data_acesso'])
    return m

class LegalHTML(HTMLParser):
    VOID=set('area base br col embed hr img input link meta param source track wbr'.split())
    BLOCK=set('p div article main section h1 h2 h3 h4 h5 h6 li tr td blockquote br hr'.split())
    SKIP=set('head script style nav footer aside noscript svg form template'.split())
    def __init__(self):
        super().__init__(convert_charrefs=True); self.stack=[]; self.parts=[]; self.has_body=False; self.struck=0
    def handle_starttag(self,tag,attrs):
        if tag=='body': self.has_body=True; self.parts=[]
        if tag in self.BLOCK: self.parts.append('\n')
        if tag in self.VOID: return
        style=(dict(attrs).get('style') or '').lower()
        strike=tag in {'s','strike','del'} or 'line-through' in style
        hidden=tag in self.SKIP or 'hidden' in dict(attrs) or bool(re.search(r'display\s*:\s*none|visibility\s*:\s*hidden',style))
        self.stack.append((tag,strike,hidden))
    def handle_startendtag(self,tag,attrs):
        self.handle_starttag(tag,attrs)
        if tag not in self.VOID: self.handle_endtag(tag)
    def handle_endtag(self,tag):
        for i in range(len(self.stack)-1,-1,-1):
            if self.stack[i][0]==tag:
                del self.stack[i:];break
        if tag in self.BLOCK: self.parts.append('\n')
    def handle_data(self,data):
        if any(x[2] for x in self.stack): return
        if MARK in data or END in data: raise ValueError('Marcador reservado no HTML')
        if any(x[1] for x in self.stack) and data.strip():
            self.parts.extend([MARK,' '.join(data.split()),END]);self.struck+=1
        else: self.parts.append(data)


def extract(raw, identity, charset=None):
    if not raw or len(raw)>LIMIT or b'\x00' in raw: raise ValueError('HTML vazio, inválido ou acima do limite')
    meta=re.search(rb'charset\s*=\s*["\']?\s*([a-zA-Z0-9_-]+)',raw[:16384],re.I)
    declared=meta.group(1).decode('ascii') if meta else None
    encs=['utf-8-sig'] if raw.startswith(b'\xef\xbb\xbf') else [charset,declared,'utf-8','cp1252']
    for enc in encs:
        if not enc: continue
        if enc.lower().replace('_','-') in {'iso-8859-1','latin-1','latin1','iso8859-1'}: enc='cp1252'
        try: decoded=raw.decode(enc,errors='strict')
        except (UnicodeError,LookupError): continue
        if '\ufffd' not in decoded: break
    else: raise ValueError('Codificação não confirmada')
    if not re.search(r'<(?:html|body|main|article)\b',decoded,re.I): raise ValueError('Resposta não é HTML documental')
    p=LegalHTML();p.feed(decoded);p.close()
    lines=[' '.join(l.split()) for l in ''.join(p.parts).splitlines()]; lines=[l for l in lines if l]
    result='\n'.join(lines)
    header=norm(result[:6000])
    if len(result)<100 or norm(identity) not in header or any(x in header for x in ('verify you are human','attention required cloudflare','acesso negado','enable javascript and cookies')): raise ValueError('Identidade normativa não confirmada ou página de bloqueio')
    if result.count(MARK)!=result.count(END): raise ValueError('Marcação de texto riscado inconsistente')
    return result,{'codificacao':enc,'fragmentos_riscados':p.struck,'vigencia':'PENDENTE_REVISAO_HUMANA'}


def acquire(w,m,raw,root):
    from academic_pipeline.scientific_workflow import safe
    rows=[]; hashes=set()
    for src in m['fontes']:
        ident=src['id']; r={'fonte':src,'status':'NAO_RECUPERADA'}; data=None; charset=None
        try:
            if 'local' in src:
                l=src['local']; p=safe(w.root,l['arquivo'])
                if p.is_relative_to(w.out) or p.stat().st_size>LIMIT: raise ValueError('Origem local inválida')
                data=p.read_bytes()
                if sha(data)!=l['sha256']: raise ValueError('Hash local divergente')
                r.update(data_acesso=l['data_acesso'],origem='HTML_LOCAL_DECLARADO')
            else:
                data,h,final=http.get(url(src['url']),headers={'Accept':'text/html,application/xhtml+xml'},max_bytes=LIMIT,max_redirects=0)
                if url(final)!=url(src['url']): raise ValueError('URL final divergente')
                if h.get_content_type() not in {'text/html','application/xhtml+xml'}: raise ValueError('Tipo de conteúdo não HTML')
                charset=h.get_content_charset();r.update(data_acesso=datetime.now(timezone.utc).date().isoformat(),origem='HTTPS_DIRETO')
            if sha(data) in hashes: raise ValueError('HTML duplicado')
            content,info=extract(data,src['identidade'],charset)
            hashes.add(sha(data)); b=content.encode('utf-8'); (root/f'{ident}.txt').write_bytes(b)
            r.update(status='RECUPERADA',texto_sha256=sha(b),charset_http=charset,**info)
        except (ValueError,OSError,TypeError) as e:
            r.update(status='QUARENTENA' if data is not None else 'NAO_RECUPERADA',erro=type(e).__name__+': '+str(e))
        if data is not None:
            (root/f'{ident}.html').write_bytes(data);r['original_sha256']=sha(data)
        rows.append(r)
    return {'versao':1,'natureza':'PROPOSTA_NORMATIVA_NAO_APROVADA','plano_sha256':w.identity['plano_sha256'],'manifesto_sha256':sha(raw),'fontes':rows,'integrar_prisma_artigos':False}


def validate_proposal(w):
    raw=w.require('normativo/manifesto.json').read_bytes(); m=manifest(raw)
    pbytes=w.require('normativo/proposta.json').read_bytes();p=read_decisions(pbytes)
    if p['plano_sha256']!=w.identity['plano_sha256'] or p['manifesto_sha256']!=sha(raw) or p.get('integrar_prisma_artigos') is not False or [r['fonte'] for r in p['fontes']]!=m['fontes']: raise ValueError('Proposta normativa divergente')
    texts={}
    for r in p['fontes']:
        i=r['fonte']['id']
        if 'original_sha256' in r:
            b=w.require(f'normativo/{i}.html').read_bytes()
            if sha(b)!=r['original_sha256']: raise ValueError('Original normativo alterado')
            if r['status']=='RECUPERADA' and 'local' in r['fonte'] and sha(b)!=r['fonte']['local']['sha256']: raise ValueError('Original local diverge do manifesto')
        if r['status']=='RECUPERADA':
            if 'original_sha256' not in r: raise ValueError('Original ausente')
            day(r['data_acesso'])
            if 'local' in r['fonte'] and r['data_acesso']!=r['fonte']['local']['data_acesso']: raise ValueError('Data de acesso local divergente')
            t,info=extract(b,r['fonte']['identidade'],r['charset_http']);rawtext=w.require(f'normativo/{i}.txt').read_bytes()
            if rawtext!=t.encode() or sha(rawtext)!=r['texto_sha256'] or any(r.get(k)!=v for k,v in info.items()): raise ValueError('Extração normativa alterada')
            texts[i]=t
        elif r['status'] not in {'QUARENTENA','NAO_RECUPERADA'}: raise ValueError('Estado normativo inválido')
    return p,sha(pbytes),texts


def template(p,p_sha):
    return {'versao':1,'proposta_sha256':p_sha,'decisoes':[{'id':r['fonte']['id'],'decisao':'PENDENTE','justificativa':'','recortes':[]} for r in p['fontes']]}


def finalize(p,p_sha,texts,raw,responsible):
    d=read_decisions(raw)
    if not text(responsible) or not isinstance(d,dict) or set(d)!={'versao','proposta_sha256','decisoes'} or type(d['versao']) is not int or d['versao']!=1 or d['proposta_sha256']!=p_sha: raise ValueError('Decisões normativas não vinculadas')
    rows={r['fonte']['id']:r for r in p['fontes']};seen=set();included=[];excluded=[]
    if not isinstance(d['decisoes'],list) or len(d['decisoes'])!=len(rows): raise ValueError('Decisão explícita para todas as fontes')
    for r in d['decisoes']:
        if not isinstance(r,dict) or set(r)!={'id','decisao','justificativa','recortes'} or r['id'] not in rows or r['id'] in seen or not text(r['justificativa']): raise ValueError('Decisão normativa inválida')
        i=r['id']; seen.add(i);src=rows[i]
        if r['decisao']=='EXCLUIR':
            if src['fonte']['obrigatoria'] or r['recortes']!=[]: raise ValueError('Exclusão normativa inválida')
            excluded.append(r);continue
        if r['decisao']!='INCLUIR' or i not in texts or not isinstance(r['recortes'],list) or not r['recortes']: raise ValueError('Fonte normativa não aprovada ou sem recortes')
        rec=[];ranges=set(); lines=texts[i].splitlines()
        for n,x in enumerate(r['recortes'],1):
            if not isinstance(x,dict) or set(x)!={'linha_inicio','linha_fim','literal','dispositivo','situacao','data_referencia','fundamento'} or not all(text(x[k]) for k in ('dispositivo','fundamento')): raise ValueError('Recorte normativo incompleto')
            a,b=x['linha_inicio'],x['linha_fim']; day(x['data_referencia'])
            if type(a) is not int or type(b) is not int or not 1<=a<=b<=len(lines) or (a,b) in ranges: raise ValueError('Intervalo normativo inválido')
            literal='\n'.join(lines[a-1:b]); ranges.add((a,b))
            if literal!=x['literal'] or len(literal)>16000: raise ValueError('Recorte não literal ou excessivo')
            if x['situacao'] not in {'VIGENTE_DECLARADO','HISTORICO_DECLARADO'}: raise ValueError('Situação normativa deve ser confirmada explicitamente')
            if (MARK in literal or END in literal) and x['situacao']!='HISTORICO_DECLARADO': raise ValueError('Texto riscado não pode ser aprovado como vigente')
            rec.append(dict(x,id_evidencia_normativa=f'{i}:{n:03d}',autorizacao_redacao='DECLARADA_PELO_RESPONSAVEL'))
        included.append({'fonte':src,'justificativa':r['justificativa'],'recortes':rec})
    if not included: raise ValueError('Corpus normativo vazio')
    return {'versao':1,'natureza':'CORPUS_NORMATIVO_APROVADO_PELO_RESPONSAVEL','plano_sha256':p['plano_sha256'],'proposta_sha256':p_sha,'decisoes_sha256':sha(raw),'decisoes_json':raw.decode(),'responsavel':responsible,'incluidos':included,'excluidos':excluded,'integrar_prisma_artigos':False,'limitacao':'Identidade e vigência declaradas pelo responsável; não constitui certificação jurídica. Marcas HTML não capturam todas as revogações.'}


def publish(path,value):
    data=(json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode()
    if path.exists():
        if path.read_bytes()!=data: raise ValueError('Artefato normativo existente divergente')
        return
    fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f: f.write(data);f.flush();os.fsync(f.fileno())
        os.link(tmp,path)
    finally: os.unlink(tmp)


def run(w,a):
    from academic_pipeline.scientific_workflow import safe
    w.verify_inputs()
    if a.etapa=='adquirir-normas':
        if not a.manifesto_normativo: raise ValueError('Informe --manifesto-normativo')
        f=safe(w.root,a.manifesto_normativo)
        if f.is_relative_to(w.out): raise ValueError('Manifesto deve ficar fora da saída')
        raw=f.read_bytes();m=manifest(raw);h=sha(raw)
        if not a.executar: return {'manifesto_sha256':h,'fontes':len(m['fontes']),'gravado':False,'rede':False}
        if a.confirmar_sha256!=h or not text(a.responsavel): raise ValueError('Confirme hash do manifesto e responsável')
        dest=w.path('normativo')
        if dest.exists(): raise ValueError('Corpus normativo já existente; preserve e use nova execução')
        tmp=Path(tempfile.mkdtemp(prefix='.normativo-',dir=w.out))
        try:
            p=acquire(w,m,raw,tmp);p['responsavel_aquisicao']=a.responsavel
            (tmp/'manifesto.json').write_bytes(raw);publish(tmp/'proposta.json',p);publish(tmp/'modelo_decisoes.json',template(p,sha((tmp/'proposta.json').read_bytes())))
            w.verify_inputs()
            if dest.exists(): raise ValueError('Saída normativa concorrente')
            tmp.rename(dest)
        finally:
            if tmp.exists(): shutil.rmtree(tmp)
        return {'proposta':str(dest/'proposta.json'),'proposta_sha256':sha((dest/'proposta.json').read_bytes()),'recuperadas':sum(r['status']=='RECUPERADA' for r in p['fontes']),'total':len(p['fontes']),'vigencia':'PENDENTE'}
    p,h,texts=validate_proposal(w)
    if a.etapa=='normas':
        saved=read_decisions(w.require('normativo/corpus_normativo_aprovado.json').read_bytes())
        if finalize(p,h,texts,saved['decisoes_json'].encode(),saved['responsavel'])!=saved: raise ValueError('Corpus normativo aprovado divergente')
        return {'status':'CORPUS_NORMATIVO_VALIDADO','fontes':len(saved['incluidos']),'recortes':sum(len(r['recortes']) for r in saved['incluidos']),'arquivo':str(w.path('normativo/corpus_normativo_aprovado.json'))}
    if not a.decisoes: raise ValueError('Informe decisões normativas')
    dp=safe(w.root,a.decisoes)
    if dp.is_relative_to(w.out): raise ValueError('Decisões devem ficar fora da saída')
    raw=dp.read_bytes()
    if not a.executar: return {'proposta_sha256':h,'decisoes_sha256':sha(raw),'gravado':False}
    if a.confirmar_sha256!=h or a.decisoes_sha256!=sha(raw): raise ValueError('Hashes de aprovação normativa divergentes')
    result=finalize(p,h,texts,raw,a.responsavel);publish(w.path('normativo/corpus_normativo_aprovado.json'),result)
    return {'status':'CORPUS_NORMATIVO_APROVADO','fontes':len(result['incluidos']),'recortes':sum(len(r['recortes']) for r in result['incluidos'])}
