import copy,json
from email.message import Message
from unittest.mock import patch
import pytest
from academic_pipeline import scientific_normative as n,scientific_workflow as w
from test_m03c1_scientific_workflow import project,args,wf
HTML='''<html><head><meta charset="windows-1252"><title>Exemplo</title></head><body><h1>Lei de exemplo número 123 de 2020</h1><p>Art. 1º A administração pública deverá observar os princípios previstos nesta norma de exemplo.</p><p><s>Art. 2º Dispositivo anterior\ncom texto riscado.</s></p><p>Art. 3º Esta lei estabelece outras regras sobre procedimentos administrativos.</p><script>SEGREDO</script></body></html>'''.encode('cp1252')
SRC={'id':'lei1','titulo':'Lei exemplo','orgao':'Autoridade de exemplo','jurisdicao':'Exemplo','identidade':'Lei de exemplo número 123 de 2020','url':'https://example.org/lei.html','obrigatoria':True}
def dump(p,d): p.write_text(json.dumps(d,ensure_ascii=False),encoding='utf-8');return p
def inputs(project,local=True):
    src=copy.deepcopy(SRC)
    if local:
        (project/'lei.html').write_bytes(HTML);src['local']={'arquivo':'lei.html','sha256':n.sha(HTML),'data_acesso':'2020-01-01'}
    return dump(project/'normas.json',{'versao':1,'fontes':[src]})
def acquire(project):
    p=inputs(project); assert w.main(args(project,'adquirir-normas','--manifesto-normativo',p.name,'--executar','--confirmar-sha256',w.sha(p),'--responsavel','Autor'))==0
    return wf(project)
def decisions(x):
    p,h,t=n.validate_proposal(x);d=n.template(p,h);lines=t['lei1'].splitlines();i=next(i for i,l in enumerate(lines,1) if l.startswith('Art. 1'))
    d['decisoes'][0].update(decisao='INCLUIR',justificativa='Identidade conferida',recortes=[{'linha_inicio':i,'linha_fim':i,'literal':lines[i-1],'dispositivo':'art. 1º','situacao':'VIGENTE_DECLARADO','data_referencia':'2020-01-01','fundamento':'Conferência humana documental'}]);return p,h,t,d
def test_extract():
    t,info=n.extract(HTML,SRC['identidade']); assert 'administração pública' in t and n.MARK in t and 'SEGREDO' not in t and info['codificacao']=='windows-1252' and info['vigencia'].startswith('PENDENTE')
    assert all(n.END in l for l in t.splitlines() if n.MARK in l)
@pytest.mark.parametrize('raw,ident',[(b'not html',SRC['identidade']),(HTML,'Lei completamente diferente'),(HTML+b'\x00',SRC['identidade']), (HTML.replace(b'<body>',b'<body>verify you are human'),SRC['identidade'])])
def test_reject_extraction(raw,ident):
    with pytest.raises(ValueError):n.extract(raw,ident)
@pytest.mark.parametrize('u',['http://example.org/a','https://127.0.0.1/x','https://example.org/a?token=x','https://example.org/a#x','https://a:b@example.org/a'])
def test_url(u):
    with pytest.raises(ValueError):n.url(u)
def test_dry(project):
    p=inputs(project); assert w.main(args(project,'adquirir-normas','--manifesto-normativo',p.name))==0;assert not (project/'cientifico').exists()
def test_full(project):
    x=acquire(project);p,h,t,d=decisions(x);f=dump(project/'decisoes_normas.json',d)
    assert w.main(args(project,'aprovar-normas','--decisoes',f.name,'--executar','--confirmar-sha256',h,'--decisoes-sha256',w.sha(f),'--responsavel','Autor'))==0
    assert w.main(args(project,'normas'))==0
    out=json.loads(x.path('normativo/corpus_normativo_aprovado.json').read_text());assert not out['integrar_prisma_artigos'];assert out['incluidos'][0]['recortes'][0]['id_evidencia_normativa']=='lei1:001'
    assert x.path('normativo/lei1.html').read_bytes()==HTML
    assert w.main(args(project,'adquirir-normas','--manifesto-normativo','normas.json','--executar','--confirmar-sha256',w.sha(project/'normas.json'),'--responsavel','Autor'))==2
@pytest.mark.parametrize('field',['original','texto'])
def test_tamper(project,field):
    x=acquire(project); p=x.path('normativo/lei1.'+('html' if field=='original' else 'txt'));p.write_bytes(p.read_bytes()+b'!')
    with pytest.raises(ValueError):n.validate_proposal(x)
@pytest.mark.parametrize('kind',['pending','wrong_quote','wrong_hash','required','future','struck','range','duplicate'])
def test_invalid_decisions(project,kind):
    x=acquire(project);p,h,t,d=decisions(x);r=d['decisoes'][0];e=r['recortes'][0]
    if kind=='pending':r['decisao']='PENDENTE'
    elif kind=='wrong_quote':e['literal']+='alterado'
    elif kind=='wrong_hash':d['proposta_sha256']='x'
    elif kind=='required':r.update(decisao='EXCLUIR',recortes=[])
    elif kind=='future':e['data_referencia']='9999-01-01'
    elif kind=='struck':
        i=next(i for i,l in enumerate(t['lei1'].splitlines(),1) if n.MARK in l);e.update(linha_inicio=i,linha_fim=i,literal=t['lei1'].splitlines()[i-1])
    elif kind=='range':e['linha_inicio']=0
    elif kind=='duplicate':r['recortes'].append(copy.deepcopy(e))
    with pytest.raises(ValueError):n.finalize(p,h,t,json.dumps(d).encode(),'Autor')
def test_remote(project):
    p=inputs(project,False);h=Message();h['Content-Type']='text/html; charset=windows-1252'
    with patch.object(n.http,'get',return_value=(HTML,h,SRC['url'])) as get:
        assert w.main(args(project,'adquirir-normas','--manifesto-normativo',p.name,'--executar','--confirmar-sha256',w.sha(p),'--responsavel','Autor'))==0
        assert get.call_args.kwargs['max_redirects']==0
    x=wf(project);assert n.validate_proposal(x)[0]['fontes'][0]['status']=='RECUPERADA'
def test_quarantine(project):
    p=inputs(project,False);h=Message();h['Content-Type']='text/html'
    with patch.object(n.http,'get',return_value=(b'<html>login</html>',h,SRC['url'])):
        assert w.main(args(project,'adquirir-normas','--manifesto-normativo',p.name,'--executar','--confirmar-sha256',w.sha(p),'--responsavel','Autor'))==0
    x=wf(project);assert n.validate_proposal(x)[0]['fontes'][0]['status']=='QUARENTENA';assert x.path('normativo/lei1.html').read_bytes()==b'<html>login</html>'
def test_wrong_authorization(project):
    p=inputs(project,False)
    with patch.object(n.http,'get',side_effect=AssertionError('rede proibida')):
        assert w.main(args(project,'adquirir-normas','--manifesto-normativo',p.name,'--executar','--confirmar-sha256','bad','--responsavel','Autor'))==2
    assert not wf(project).path('normativo').exists()
