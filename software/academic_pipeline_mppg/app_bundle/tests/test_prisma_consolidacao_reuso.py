import csv, json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from app_bundle.scripts.pipeline import prisma_consolidacao_reuso as m

class Consolidacao(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory(); self.addCleanup(self.t.cleanup); self.p=Path(self.t.name)
        self.cfg={'busca_prisma':{'estrategias':[{'id':'b01','rotulo':'Tributação'}]}}
    def row(self,id,title,doi='',rec='PRIORIDADE_ALTA'):
        return {**dict.fromkeys(m.META+m.AI,''),**m.HUMAN,'id_registro':id,'titulo':title,'doi':doi,'recomendacao_ia':rec,'status_pre_triagem_ia':'CONCLUIDA','escore_aderencia_ia':'90','bloco_tematico_ia':'Tributacao','ano':'2024'}
    def test_flags_and_local(self):
        rows=[self.row('a','O estudo de tributação de heranças','10.1234/a'),self.row('b','Estudo de tributação de heranças = Study of inheritance taxes'),self.row('c','Outro','10.1234/a')]
        local=[{'id':'local','titulo':'Estudo de tributação de heranças','doi':'10.1234/a'}]
        out,pairs=m.candidates(rows,local,self.cfg); out=m.unique(out)
        self.assertEqual(len(out),3); self.assertEqual(out['a']['doi_local_confirmado'],'local'); self.assertEqual(out['b']['possiveis_fontes_locais'],'local'); self.assertEqual(out['b']['bloco_id'],'b01'); self.assertEqual(out['b']['incluir_final'],'PENDENTE'); self.assertEqual(len(pairs),2)
    def plan(self):
        raw=[self.row('a','Estudo A','10.1234/a'),self.row('b','Estudo B','10.1234/b')]; result,_=m.candidates(raw,[],self.cfg)
        p=self.p/'plan.json'; m.write(p,{'registros':result,'candidatos_originais':raw,'fontes_locais':[]})
        for row in result:
            row.update(autorizar_aquisicao='ADQUIRIR' if row['id_registro']=='a' else 'PENDENTE',motivo_decisao_aquisicao='Pertinente',responsavel_decisao='Revisor')
        return p,result
    def test_authorization_preserves_final(self):
        p,rows=self.plan(); review=self.p/'review.csv'; m.csv_write(review,rows,m.REVIEW_FIELDS)
        out=self.p/'out.json'; m.authorize(SimpleNamespace(plano=p,revisao=review,out=out)); q=m.read(out)
        self.assertEqual(len(q['fila_aquisicao']),1); self.assertEqual(q['fila_aquisicao'][0]['incluir_final'],'PENDENTE'); self.assertFalse(q['download_executado'])
        with self.assertRaises(FileExistsError): m.authorize(SimpleNamespace(plano=p,revisao=review,out=out))
    def test_tampered_review_rejected(self):
        p,rows=self.plan(); rows[0]['titulo']='Alterado'; review=self.p/'review.csv'; m.csv_write(review,rows,m.REVIEW_FIELDS)
        with self.assertRaises(ValueError): m.authorize(SimpleNamespace(plano=p,revisao=review,out=self.p/'out.json'))
    def test_missing_responsible_rejected(self):
        p,rows=self.plan(); rows[0]['responsavel_decisao']=''; review=self.p/'review.csv'; m.csv_write(review,rows,m.REVIEW_FIELDS)
        with self.assertRaises(ValueError): m.authorize(SimpleNamespace(plano=p,revisao=review,out=self.p/'out.json'))
    def test_local_hash_required(self):
        pdf=self.p/'source.pdf'; pdf.write_bytes(b'synthetic fixture'); manifest=self.p/'manifest.json'; m.write(manifest,[{'id':'local','titulo':'Estudo','sha256':m.sha(pdf)}]); self.assertEqual(len(m.local_sources(manifest,self.p)[0]['arquivos_verificados']),1); pdf.write_bytes(b'changed')
        with self.assertRaises(ValueError): m.local_sources(manifest,self.p)
    def test_duplicate_authorization_rejected(self):
        raw=[self.row('a','Estudo A','10.1234/a'),self.row('b','Estudo A','10.1234/b')]; rows,_=m.candidates(raw,[],self.cfg); p=self.p/'plan.json'; m.write(p,{'registros':rows,'candidatos_originais':raw,'fontes_locais':[]})
        for r in rows: r.update(autorizar_aquisicao='ADQUIRIR',motivo_decisao_aquisicao='Pertinente',responsavel_decisao='Revisor')
        review=self.p/'review.csv'; m.csv_write(review,rows,m.REVIEW_FIELDS)
        with self.assertRaises(ValueError): m.authorize(SimpleNamespace(plano=p,revisao=review,out=self.p/'out.json'))
    def test_fingerprint_and_metadata(self):
        config=self.p/'cfg.toml'; config.write_text('[openai]\nmodel="test"\n'); source=self.p/'source.json'; triage=self.p/'triage.csv'; audit=self.p/'audit.json'; cp=self.p/'cp.json'; engine=self.p/'engine.py'; adapter=self.p/'adapter.py'; engine.write_text('engine'); adapter.write_text('adapter')
        r=self.row('a','Estudo A'); m.write(source,[r]); m.csv_write(triage,[r],m.META+m.AI+list(m.HUMAN))
        fp={'config_sha256':m.sha(config),'input_sha256':m.sha(source),'engine_sha256':m.sha(engine),'adapter_sha256':m.sha(adapter),'model':'test'}; batches=[{'records_evaluated':1,'batches_failed':0,'model':'test'}]
        m.write(audit,{'fingerprint':fp,'registros':1,'avaliados':1,'pendentes_avaliacao_ia':0,'decisao_final':'humana_obrigatoria','lotes':batches}); m.write(cp,{'fingerprint':fp,'avaliacoes':{'a':{k:r[k] for k in m.AI}},'lotes':batches})
        self.assertEqual(len(m.validate(config,source,triage,audit,cp,engine,adapter)[1]),1)
        source.write_text('[]')
        with self.assertRaises(ValueError): m.validate(config,source,triage,audit,cp,engine,adapter)
if __name__=='__main__': unittest.main()
