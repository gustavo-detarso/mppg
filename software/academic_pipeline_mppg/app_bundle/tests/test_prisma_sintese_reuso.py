import unittest
import json, tempfile
from pathlib import Path
from types import SimpleNamespace
from app_bundle.scripts.pipeline import prisma_sintese_reuso as s

class TestSintese(unittest.TestCase):
    def setUp(self):
        self.p={'documento':{'origem':'EXTERNA'},'evidencias':[{'id_evidencia':'E1'},{'id_evidencia':'E2'}]}
        self.r=dict(recomendacao='RECOMENDAR_INCLUSAO',justificativa='pertinente',metodo='bibliográfico',
                    contribuicao='tema',limitacoes='sem dados originais',eixos=['tema'],
                    classificacoes=[dict(id_evidencia='E1',classe='DOUTRINARIA_NORMATIVA'),
                                    dict(id_evidencia='E2',classe='REFERENCIA_BIBLIOGRAFICA')],fundamentos=['E1'])
    def test_valid(self): self.assertEqual(s.validate(self.r,self.p),self.r)
    def test_missing(self):
        self.r['classificacoes'].pop()
        with self.assertRaises(ValueError): s.validate(self.r,self.p)
    def test_reference(self):
        self.r['fundamentos']=['E2']
        with self.assertRaises(ValueError): s.validate(self.r,self.p)
    def test_unknown(self):
        self.r['fundamentos']=['E3']
        with self.assertRaises(ValueError): s.validate(self.r,self.p)
    def test_final_decision_forbidden(self):
        self.r['incluir_final']='INCLUIR'
        with self.assertRaises(ValueError): s.validate(self.r,self.p)
    def test_mandatory(self):
        self.p['documento']['origem']='OBRIGATORIA_LOCAL'
        with self.assertRaises(ValueError): s.validate(self.r,self.p)
        self.r['recomendacao']='MANTER_OBRIGATORIA'
        self.assertEqual(s.validate(self.r,self.p),self.r)

    def test_hipotese_permitida(self):
        self.r['classificacoes'][0]['classe']='HIPOTESE'
        self.assertEqual(s.validate(self.r,self.p),self.r)

    def test_schema_externa(self):
        prop=s.response_schema(self.p)['json_schema']['schema']['properties']
        self.assertEqual(set(prop['recomendacao']['enum']),s.DECISIONS)
        self.assertNotIn('MANTER_OBRIGATORIA',prop['recomendacao']['enum'])
        self.assertIn('HIPOTESE',prop['classificacoes']['items']['properties']['classe']['enum'])
        self.assertEqual(prop['fundamentos']['items']['enum'],['E1','E2'])

    def test_schema_obrigatoria(self):
        self.p['documento']['origem']='OBRIGATORIA_LOCAL'
        prop=s.response_schema(self.p)['json_schema']['schema']['properties']
        self.assertEqual(prop['recomendacao']['enum'],['MANTER_OBRIGATORIA'])

    def test_classificacao_repetida(self):
        self.r['classificacoes'].append(self.r['classificacoes'][0])
        with self.assertRaisesRegex(ValueError,'repetido'): s.validate(self.r,self.p)

    def test_recovery_and_hash(self):
        self.p['documento']['id']='d1'
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            fp={'ponte':'nova','evidencias':'abc'}
            s.av.write(folder/'fingerprint.json',dict(fp,ponte=s.PONTE_V10_SHA256))
            path=folder/'recusada_1.json'
            self.r['classificacoes'][0]['classe']='HIPOTESE'
            s.av.write(path,{'erro':'Classificação inválida','resposta':json.dumps(self.r)})
            result,audit=s.recover_pilot(path,s.av.sha(path),fp,self.p)
            self.assertEqual(result,self.r)
            self.assertEqual(audit['decisao_final'],'PENDENTE')
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                s.recover_pilot(path,'bad',fp,self.p)
            with self.assertRaisesRegex(ValueError,'Fingerprint'):
                s.recover_pilot(path,s.av.sha(path),dict(fp,evidencias='alterado'),self.p)

    def test_request_schema_retry(self):
        self.p['documento'].update(id='d1',sha256='hash')
        bad=dict(self.r,recomendacao='MANTER_OBRIGATORIA')
        replies=iter([bad,self.r]); calls=[]
        def create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(next(replies))))])
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with tempfile.TemporaryDirectory() as tmp:
            result=s.request(client,'fake',{'pesquisa':{},'busca_prisma':{}},self.p,Path(tmp))
            self.assertEqual(result,self.r)
            self.assertEqual(len(calls),2)
            self.assertEqual(calls[0]['response_format']['type'],'json_schema')
            self.assertIn('Recomendação incompatível',calls[1]['messages'][-1]['content'])
            rejects=list(Path(tmp).glob('recusada_*.json'))
            self.assertEqual(len(rejects),1)
            self.assertEqual(s.av.read(rejects[0])['id_documento'],'d1')
