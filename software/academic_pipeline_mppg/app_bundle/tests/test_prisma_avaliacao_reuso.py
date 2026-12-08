import unittest, json, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from app_bundle.scripts.pipeline import prisma_avaliacao_reuso as m
class TestAvaliacao(unittest.TestCase):
    def test_chunks_preserve(self):
        pages=[{'pagina_pdf':1,'texto':'a'*50001},{'pagina_pdf':2,'texto':'b'*23}]
        groups=list(m.chunks(pages)); self.assertEqual(''.join(x['texto'] for g in groups for x in g),'a'*50001+'b'*23); self.assertTrue(all(sum(len(x['texto']) for x in g)<=24000 for g in groups))
    def test_valid_evidence(self):
        p=[{'pagina_pdf':2,'texto':'A tributação  patrimonial apresenta resultados.'}]; e={'pagina_pdf':2,'trecho':'A tributação patrimonial apresenta resultados.','categoria':'RESULTADO','interpretacao':'Relato dos autores.'}; self.assertEqual(m.validate({'observacao':'','evidencias':[e]},p)['evidencias'][0],e)
    def test_wrong_page(self):
        p=[{'pagina_pdf':2,'texto':'A tributação patrimonial apresenta resultados.'}]; e={'pagina_pdf':3,'trecho':p[0]['texto'],'categoria':'RESULTADO','interpretacao':'x'}
        with self.assertRaises(ValueError): m.validate({'observacao':'','evidencias':[e]},p)
    def test_fabricated(self):
        with self.assertRaises(ValueError): m.validate({'observacao':'','evidencias':[{'pagina_pdf':2,'trecho':'Esta passagem não consta do documento original.','categoria':'RESULTADO','interpretacao':'x'}]},[{'pagina_pdf':2,'texto':'texto'}])
    def test_empty(self): self.assertEqual(m.validate({'observacao':'Sem evidência','evidencias':[]},[])['evidencias'],[])
class TestAncoras(unittest.TestCase):
    def setUp(self):
        self.group=[{'pagina_pdf':4,'texto':'A tributação  patrimonial é discutida neste estudo. '*35},{'pagina_pdf':5,'texto':'Uma segunda página com evidência verificável.'},{'pagina_pdf':6,'texto':'curto'}]
        self.seg=m.anchors(self.group)
        self.cfg={'pesquisa':{},'busca_prisma':{}}; self.doc={'titulo':'Teste'}
    def selection(self,key):
        return {'observacao':'','evidencias':[{'id_trecho':key,'categoria':'ARGUMENTO','interpretacao':'Discussão dos autores.'}]}
    def client(self,*payloads):
        create=Mock(side_effect=[SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(p)))]) for p in payloads])
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    def test_anchors_deterministic_and_literal(self):
        self.assertEqual(self.seg,m.anchors(self.group))
        self.assertEqual(len({s['id_trecho'] for s in self.seg}),len(self.seg))
        for s in self.seg:
            self.assertLessEqual(len(s['texto']),500)
            self.assertTrue(any(p['pagina_pdf']==s['pagina_pdf'] and s['texto'] in m.norm(p['texto']) for p in self.group))
        for p in self.group:
            parts=[s['texto'] for s in self.seg if s['pagina_pdf']==p['pagina_pdf']]
            self.assertEqual(''.join(' '.join(parts).split()),''.join(p['texto'].split()))
    def test_long_word_and_boundary(self):
        s=m.anchors([{'pagina_pdf':1,'texto':'a'*1001}]); self.assertEqual(''.join(x['texto'] for x in s),'a'*1001)
        self.assertTrue(all(len(x['texto'])<=500 for x in s))
    def test_resolution_supplies_original_page_and_text(self):
        seg=next(s for s in self.seg if s['pagina_pdf']==5)
        result=m.resolve_selection(self.selection(seg['id_trecho']),self.group,self.seg)['evidencias'][0]
        self.assertEqual(result['pagina_pdf'],5); self.assertEqual(result['trecho'],seg['texto'])
    def test_unknown_short_duplicate_or_injected_quote_rejected(self):
        short=next(s for s in self.seg if not s['selecionavel'])
        for key in ['inexistente',short['id_trecho']]:
            with self.assertRaises(ValueError): m.resolve_selection(self.selection(key),self.group,self.seg)
        p=self.selection(self.seg[0]['id_trecho']); p['evidencias']*=2
        with self.assertRaises(ValueError): m.resolve_selection(p,self.group,self.seg)
        p=self.selection(self.seg[0]['id_trecho']); p['evidencias'][0]['trecho']='inventado'
        with self.assertRaises(ValueError): m.resolve_selection(p,self.group,self.seg)
    def test_retry_preserves_rejection(self):
        client=self.client(self.selection('inexistente'),self.selection(self.seg[0]['id_trecho']))
        with tempfile.TemporaryDirectory() as tmp:
            result=m.request(client,'fake',self.cfg,self.doc,self.group,Path(tmp))
            self.assertEqual(len(result['evidencias']),1); self.assertEqual(client.chat.completions.create.call_count,2)
            files=list(Path(tmp).glob('rejeitada_*.json')); self.assertEqual(len(files),1); self.assertIn('inexistente',m.read(files[0])['resposta'])
    def test_invalid_twice_stops(self):
        client=self.client(self.selection('inexistente'),self.selection('inexistente'))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError): m.request(client,'fake',self.cfg,self.doc,self.group,Path(tmp))
            self.assertEqual(client.chat.completions.create.call_count,2); self.assertEqual(len(list(Path(tmp).glob('*.json'))),2)
    def test_empty_selection_allowed(self):
        self.assertEqual(m.resolve_selection({'observacao':'','evidencias':[]},self.group,self.seg)['evidencias'],[])
if __name__=='__main__': unittest.main()
