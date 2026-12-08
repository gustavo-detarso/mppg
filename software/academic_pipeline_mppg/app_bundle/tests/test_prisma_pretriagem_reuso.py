"""Regressão sintética sem rede; usa o motor nativo da instalação."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from app_bundle.scripts.pipeline import prisma_busca_externa as engine
from app_bundle.scripts.pipeline import prisma_pretriagem_reuso as replay

class FakeClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.calls = []
    def create(self, **kwargs):
        prompt = kwargs['messages'][1]['content']
        assert 'Tributação patrimonial' in prompt
        assert 'Perícia Médica' not in prompt
        assert kwargs['model'] == 'modelo-teste'
        records = json.loads(prompt.split('Registros para pré-triagem:\n',1)[1])['registros']
        self.calls.extend(r['id_registro'] for r in records)
        response = {'registros': [{'id_registro':r['id_registro'], 'escore_aderencia_ia':90,'confianca_ia':85,'recomendacao_ia':'PRIORIDADE_ALTA','bloco_tematico_ia':'ITCMD','justificativa_ia':'Pertinente'} for r in records]}
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(response)))])

class TestReplay(unittest.TestCase):
    def test_pilot_resume_and_no_final_decisions(self):
        cfg = {'pesquisa':{'tema':'Tributação patrimonial','recorte':'ITCMD','objetivo':'Avaliar','pergunta_pesquisa':'Como?'},'busca_prisma':{'criterios_inclusao':['Tributação'],'criterios_exclusao':['Outros temas']}}
        rows = [{'id_registro':str(i),'titulo':f'ITCMD {i}','resumo':'Tributação patrimonial','fontes':['crossref']} for i in range(7)]
        before = json.dumps(rows)
        fp = {'prefix':'teste'}
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            client = FakeClient()
            pilot = replay.run(engine,cfg,'modelo-teste',rows,out,fp,batch_size=5,limit=5,client=client)
            self.assertEqual(len(pilot),7)
            self.assertEqual(len(client.calls),5)
            final = replay.run(engine,cfg,'modelo-teste',rows,out,fp,batch_size=5,limit=7,client=client)
            self.assertEqual(len(client.calls),7)
            self.assertEqual(len(set(client.calls)),7)
            self.assertTrue(all(r['incluir_final']=='PENDENTE' and r['decisao_texto_completo']=='NAO_INICIADO' for r in final))
            self.assertEqual(json.dumps(rows),before)
            self.assertTrue((out/'teste.pretriagem_reuso.5.xlsx').exists())
            self.assertTrue((out/'teste.pretriagem_reuso.7.xlsx').exists())
            with self.assertRaises(ValueError):
                replay.run(engine,cfg,'modelo-teste',rows,out,{'prefix':'outro'},batch_size=5,limit=7,client=client)
    def test_failed_batch_preserves_checkpoint_and_stops(self):
        cfg = {'pesquisa':{'tema':'Tributação patrimonial'},'busca_prisma':{}}
        rows = [{'id_registro':str(i),'titulo':'ITCMD','resumo':'Tributação'} for i in range(7)]
        class BadClient:
            def __init__(self): self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
            def create(self, **kwargs): raise RuntimeError('simulated')
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            with self.assertRaises(RuntimeError):
                replay.run(engine,cfg,'modelo-teste',rows,out,{'prefix':'teste'},batch_size=5,limit=7,client=BadClient())
            state = replay.read_json(out/'checkpoint_pretriagem.json')
            self.assertEqual(len(state['avaliacoes']),0)
            self.assertEqual(len(state['lotes']),1)
            self.assertFalse(list(out.glob('*.xlsx')))

if __name__=='__main__': unittest.main()
