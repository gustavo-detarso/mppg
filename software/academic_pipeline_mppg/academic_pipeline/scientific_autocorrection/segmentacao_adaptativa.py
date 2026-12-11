"""R13-C.1: contrato experimental, sem rede, sem aprovação semântica."""
import re, json, hashlib
from collections import Counter
VERSION = "r13c-1"
ABBR = re.compile(r'(?:\b(?:art|arts|fig|figs|tab|tabs|p|pp|n|no|vol|ed|dr|dra|prof|etc|e\.g|i\.e|al|jan|fev|mar|abr|jun|jul|ago|set|out|nov|dez)|\b[A-Z])\.$', re.I)
END = re.compile(r'[.!?…]+["”’»)\]]*(?=\s|$)')
REF = re.compile(r'(?:\d+\s*\.?\s*)?Referências(?: bibliográficas)?',re.I)

def norm(t): return ' '.join(t.split())
def digest(v): return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def lines(raw):
    out=[]; pos=0; blank=False
    for l in raw.splitlines():
        t=norm(l)
        if not t: blank=True; continue
        out.append((pos,pos+len(t),t,blank))
        pos+=len(t)+1; blank=False
    if ' '.join(x[2] for x in out)!=norm(raw): raise ValueError("Normalização divergente")
    return out
def margin_key(t):
    return re.sub(r'^\d+\s*(?=•)|(?<=•)\s*\d+$|^\d+$','<P>',t).strip().casefold()
def ending(t): return bool(END.search(t) and any(m.end()==len(t) for m in END.finditer(t)) and not ABBR.search(t))
def split_run(text,start,end,target):
    # Agrupa frases até o alvo preferencial; nunca corta uma frase por tamanho.
    cuts=[m.end()+start for m in END.finditer(text[start:end]) if not ABBR.search(text[start:m.end()+start])]
    if not cuts or cuts[-1]!=end: cuts.append(end)
    left=start
    for c in cuts:
        if c-left>=target or c==end:
            while left<c and text[left].isspace(): left+=1
            if left<c: yield left,c
            left=c
def segment(pages,pdf_sha256,target=500,operational=12000):
    if type(target)!=int or type(operational)!=int or not 0<target<=operational: raise ValueError("Limites inválidos")
    if not re.fullmatch(r'[0-9a-f]{64}',pdf_sha256): raise ValueError("Hash inválido")
    ids=[p['pagina_pdf'] for p in pages]
    if any(type(i)!=int or i<1 for i in ids) or ids!=sorted(set(ids)): raise ValueError("Páginas fora de ordem ou duplicadas")
    texts={p['pagina_pdf']:norm(p['texto']) for p in pages}
    ls={p['pagina_pdf']:lines(p['texto']) for p in pages}
    edges={i:set(v[:2]+v[-2:]) for i,v in ls.items()}
    freq=Counter(k for v in edges.values() for k in {margin_key(t) for _,_,t,_ in v})
    refs=[(i,a) for i,v in ls.items() for a,b,t,_ in v if REF.fullmatch(t)]
    ref=min(refs) if refs else None
    front={}
    if ids:
        first=ids[0]
        sums=[a for a,b,t,_ in ls[first] if re.match(r'^SUMÁRIO\s*:',t,re.I)]
        abstracts=[a for a,b,t,_ in ls[first] if re.match(r'^RESUMO\s*:',t,re.I)]
        if sums and abstracts and min(sums)<min(abstracts):
            front[first]=min(abstracts)
    editorial={p['pagina_pdf']:p.get('pagina_editorial') for p in pages}
    def span(i,a,b):
        return dict(pagina_pdf=i,pagina_editorial=editorial[i],inicio_normalizado=a,fim_normalizado=b)
    def literal(s): return texts[s['pagina_pdf']][s['inicio_normalizado']:s['fim_normalizado']]
    def unit(spans,flags):
        t=' '.join(map(literal,spans))
        if not ending(t): flags.add('FECHAMENTO_INCERTO')
        if len(t)>operational: flags.add('EXCEDE_JANELA_OPERACIONAL')
        if len(t)<25: flags.add('CURTO_REVISAR')
        if len(spans)>1: flags.add('CONTINUIDADE_MULTIPAGINA_REVISAR')
        return dict(id_unidade='u-'+digest([VERSION,pdf_sha256,spans,t]),origem=spans,texto=t,
                    alertas=sorted(flags),status='CANDIDATA_REVISAO_SEMANTICA',aprovada=False)
    excluded=[]; units=[]; bypage={}
    for i in ids:
        run=None; local=[]
        def flush():
            nonlocal run
            if run:
                for a,b in split_run(texts[i],*run,target): local.append(unit([span(i,a,b)],set()))
            run=None
        for a,b,t,blank in ls[i]:
            flags=[]
            if (a,b,t,blank) in edges[i] and freq[margin_key(t)]>=2 and (len(t)>=8 or t.isdigit()): flags.append('MARGEM_RECORRENTE')
            if ref and (i,a)>=ref: flags.append('ZONA_REFERENCIAS_OU_POSTERIOR')
            if i in front and a<front[i]: flags.append('PRE_TEXTUAL_COM_SUMARIO_EXPLICITO')
            if any(ord(c)<32 or c=='\ufffd' for c in t): flags.append('EXTRACAO_CORROMPIDA')
            if flags:
                flush(); excluded.append(dict(origem=span(i,a,b),texto=t,motivos=flags)); continue
            if blank: flush()
            run=(a,b) if run is None else (run[0],b)
        flush(); bypage[i]=local
    # Liga apenas bordas adjacentes sem barreira não marginal; ligação é hipótese.
    for i,j in zip(ids,ids[1:]):
        if j!=i+1 or not bypage[i] or not bypage[j]: continue
        left,right=bypage[i][-1],bypage[j][0]
        if ending(left['texto']): continue
        le=left['origem'][-1]['fim_normalizado']; rs=right['origem'][0]['inicio_normalizado']
        barriers=[x for x in excluded if ((x['origem']['pagina_pdf']==i and x['origem']['inicio_normalizado']>=le) or (x['origem']['pagina_pdf']==j and x['origem']['fim_normalizado']<=rs)) and set(x['motivos'])!={'MARGEM_RECORRENTE'}]
        if barriers: continue
        merged=unit(left['origem']+right['origem'],set())
        bypage[i].pop(); bypage[j][0]=merged
    units=[u for i in ids for u in bypage[i]]
    result=dict(versao=VERSION,pdf_sha256_declarado=pdf_sha256,hash_paginas=digest(pages),unidades=units,excluidos_da_selecao=excluded,
                status='CANDIDATO_NAO_HOMOLOGADO',chamadas_api=0)
    verify(pages,result)
    return result
def verify(pages,result):
    if result['hash_paginas']!=digest(pages): raise ValueError("Páginas alteradas")
    texts={p['pagina_pdf']:norm(p['texto']) for p in pages}; intervals={i:[] for i in texts}
    ed={p['pagina_pdf']:p.get('pagina_editorial') for p in pages}
    def check(s):
        i,a,b=s['pagina_pdf'],s['inicio_normalizado'],s['fim_normalizado']
        if i not in texts or type(a)!=int or type(b)!=int or not 0<=a<b<=len(texts[i]) or s['pagina_editorial']!=ed[i]: raise ValueError("Intervalo inválido")
        intervals[i].append((a,b)); return texts[i][a:b]
    seen=set()
    for u in result['unidades']:
        spans=u['origem']
        if not spans or any(s['pagina_pdf']!=t['pagina_pdf']+1 for t,s in zip(spans,spans[1:])): raise ValueError("Continuidade de páginas inválida")
        t=' '.join(check(s) for s in spans)
        expected='u-'+digest([VERSION,result['pdf_sha256_declarado'],spans,t])
        if t!=u['texto'] or u['id_unidade']!=expected or expected in seen or u['aprovada'] is not False or u['status']!='CANDIDATA_REVISAO_SEMANTICA': raise ValueError("Unidade adulterada")
        seen.add(expected)
    for x in result['excluidos_da_selecao']:
        if check(x['origem'])!=x['texto'] or not x['motivos']: raise ValueError("Exclusão adulterada")
    for i,t in texts.items():
        pos=0
        for a,b in sorted(intervals[i]):
            if a<pos or t[pos:a].strip(): raise ValueError("Sobreposição ou perda textual")
            pos=b
        if t[pos:].strip(): raise ValueError("Perda textual final")
    return True
