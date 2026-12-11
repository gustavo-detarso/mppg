"""R13-D: memória experimental local. Nenhuma autorização semântica ou de reuso automático."""
import json, sqlite3, re
from contextlib import closing
from pathlib import Path
from .revisao_semantica import apply, verify_state, digest, require, VERSION as EXECUTOR
VERSION='r13d-1'
SCOPES={'GLOBAL','GENERO','PROJETO'}
def encode(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def scope_check(scope):
    require(type(scope)==dict and set(scope)=={'tipo','nome'} and scope['tipo'] in SCOPES and isinstance(scope['nome'],str) and 0<len(scope['nome'].strip())<=200,'Escopo inválido')
def features(state,op):
    us={u['id_unidade']:u for u in state['unidades']}; selected=[us[i] for i in op['ids']]
    # Assinatura local, sem texto literal no índice; semântica não inferida por hash.
    lex={digest(w) for u in selected for w in re.findall(r'\w+',u['texto'].casefold()) if len(w)>=3}
    shape={f'n:{len(selected)}',f'multipagina:{any(len(u["origem"])>1 for u in selected)}',f'categoria:{op.get("categoria", "-")}',f'longo:{any(len(u["texto"])>500 for u in selected)}'}
    return {'lex':sorted(lex),'shape':sorted(shape)}
def similarity(a,b):
    def j(x,y):
        x,y=set(x),set(y); return len(x&y)/len(x|y) if x|y else 0.0
    return round(.8*j(a['lex'],b['lex'])+.2*j(a['shape'],b['shape']),6)
class Memory:
    def __init__(self,path):
        self.path=Path(path); self.path.parent.mkdir(parents=True,exist_ok=True)
        with closing(self.connect()) as c, c:
            c.execute('CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY,v TEXT NOT NULL)')
            c.execute('INSERT OR IGNORE INTO meta VALUES (?,?)',('version',VERSION))
            require(c.execute('SELECT v FROM meta WHERE k=?',('version',)).fetchone()[0]==VERSION,'Versão de banco incompatível')
            c.execute('CREATE TABLE IF NOT EXISTS batches (id TEXT PRIMARY KEY, payload TEXT NOT NULL)')
            c.execute('CREATE TABLE IF NOT EXISTS reversals (id TEXT PRIMARY KEY, payload TEXT NOT NULL)')
    def connect(self): return sqlite3.connect(self.path,timeout=15)
    def record(self,pages,base,state,plan,scope,origin='SIMULACAO_OFFLINE'):
        scope_check(scope); require(bool(plan.get('operacoes')),'Plano vazio')
        result,journal=apply(pages,base,state,plan,origin=origin)
        payload={'versao':VERSION,'executor':EXECUTOR,'escopo':scope,'origem':origin,'antes':state,'depois':result,'plano':plan,'eventos':journal,'assinaturas':[features(state,o) for o in plan['operacoes']], 'reuso_automatico':False,'status':'PENDENTE_VALIDACAO_SEMANTICA'}
        ident=digest(payload)
        with closing(self.connect()) as c,c:
            cur=c.execute('INSERT OR IGNORE INTO batches VALUES (?,?)',(ident,encode(payload)))
            require(c.execute('SELECT payload FROM batches WHERE id=?',(ident,)).fetchone()[0]==encode(payload),'Registro conflitante')
        return ident,result,bool(cur.rowcount)
    def records(self):
        with closing(self.connect()) as c:
            rows=c.execute('SELECT id,payload FROM batches ORDER BY id').fetchall()
        for ident,raw in rows:
            p=json.loads(raw); require(digest(p)==ident and p['versao']==VERSION and p['executor']==EXECUTOR and p['reuso_automatico'] is False and p['status']=='PENDENTE_VALIDACAO_SEMANTICA','Registro inconsistente')
            yield ident,p
    def get(self,ident):
        for i,p in self.records():
            if i==ident: return p
        raise ValueError('Registro inexistente')
    def find(self,pages,base,state,op,scope,threshold=.35):
        scope_check(scope); require(type(threshold) in (float,int) and 0<=threshold<=1,'Limiar inválido')
        # Validate the query operation itself; never trust a signature supplied externally.
        query={'versao':EXECUTOR,'hash_estado':digest(state),'operacoes':[op]}
        apply(pages,base,state,query)
        f=features(state,op); matches=[]
        for ident,p in self.records():
            if p['escopo']!=scope: continue
            for ix,(old,oldf) in enumerate(zip(p['plano']['operacoes'],p['assinaturas'])):
                if old['acao']!=op['acao']: continue
                exact=(digest(state)==digest(p['antes']) and {k:v for k,v in old.items() if k!='justificativa'}=={k:v for k,v in op.items() if k!='justificativa'})
                score=similarity(f,oldf)
                if exact or score>=threshold:
                    matches.append({'id_lote':ident,'indice_operacao':ix,'tipo':'IDENTICO' if exact else 'SEMELHANTE','score':1.0 if exact else score,'acao':old['acao'],'origem':p['origem'],'reuso_automatico':False,'status':p['status']})
        return sorted(matches,key=lambda x:(x['tipo']!='IDENTICO',-x['score'],x['id_lote'],x['indice_operacao']))
    def replay(self,ident,pages,base,state,scope):
        """Reprodução diagnóstica explícita, nunca autorização de reuso."""
        p=self.get(ident); require(p['escopo']==scope and p['antes']==state,'Contexto ou escopo divergente')
        r,j=apply(pages,base,state,p['plano'],origin=p['origem'])
        require(r==p['depois'] and j==p['eventos'],'Reprodução divergente')
        require(p['assinaturas']==[features(state,o) for o in p['plano']['operacoes']],'Assinaturas divergentes')
        return r
    def reverse(self,ident,pages,base,current,scope):
        p=self.get(ident); require(current==p['depois'],'Estado atual divergente; reversão bloqueada')
        require(self.replay(ident,pages,base,p['antes'],scope)==current,'Reprodução divergente')
        verify_state(pages,base,p['antes'])
        event={'versao':VERSION,'id_lote':ident,'escopo':scope,'hash_antes':digest(current),'hash_depois':digest(p['antes']),'tipo':'RESTAURACAO_SNAPSHOT_LOCAL','aprovacao_semantica':False}
        with closing(self.connect()) as c,c:
            c.execute('INSERT OR IGNORE INTO reversals VALUES (?,?)',(digest(event),encode(event)))
        return p['antes']
    def export(self,path):
        """Exportação determinística, sem texto integral dos snapshots."""
        with closing(self.connect()) as c:
            reversals=c.execute('SELECT id,payload FROM reversals ORDER BY id').fetchall()
        lines=[]
        for ident,p in self.records():
            for i,e in enumerate(p['eventos']):
                lines.append(encode({'id_lote':ident,'indice':i,'escopo':p['escopo'],'registro':e,'status':p['status'],'reuso_automatico':False}))
        for ident,raw in reversals:
            e=json.loads(raw); require(digest(e)==ident,'Reversão inconsistente'); lines.append(encode({'id_reversao':ident,'registro':e}))
        with Path(path).open('x',encoding='utf-8') as f: f.write(''.join(line+'\n' for line in lines))
        return len(lines)
