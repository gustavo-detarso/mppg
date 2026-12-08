import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from app_bundle.scripts.pipeline import prisma_aquisicao_reuso as aq
from app_bundle.scripts.pipeline import prisma_consolidacao_reuso as cons

def row(id,score=90,**kw):
    r={k:'' for k in cons.REVIEW_FIELDS}
    r.update(id_registro=id,titulo='Estudo científico '+id,recomendacao_ia='PRIORIDADE_ALTA',
      bloco_id='b1',escore_aderencia_ia=str(score),resumo='Resumo',autorizar_aquisicao='PENDENTE',**cons.HUMAN)
    r['url_pdf_aberto']='https://example.org/'+id+'.pdf'
    r.update(kw); return r

class TestAquisicao(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.rows=[row('a',99,possiveis_fontes_locais='local'),row('b',98,possiveis_duplicatas='c'),row('c',97,possiveis_duplicatas='b'),row('d',96),row('e',95)]
        self.raw=[dict(r,tipo_publicacao='article') for r in self.rows]
        self.raw[-1]['tipo_publicacao']='component'
        self.plan={'registros':self.rows,'candidatos_originais':self.raw,'fontes_locais':[],'auditoria':{'registros':5}}
        self.p=self.root/'plan.json'; cons.write(self.p,self.plan)
        self.r=self.root/'review.csv'
        cons.csv_write(self.r,[{k:cons.safe_cell(r.get(k,'')) for k in cons.REVIEW_FIELDS} for r in self.rows],cons.REVIEW_FIELDS)
    def test_proposal_preserves_states_and_dedupe(self):
        selected=aq.propose(self.plan,{'b1':5})
        self.assertEqual([r['id_registro'] for r in selected],['b','d'])
        self.assertTrue(all(r['incluir_final']=='PENDENTE' for r in self.rows))
    def test_approval_and_queue(self):
        out=self.root/'proposal'
        aq.prepare(SimpleNamespace(plano=self.p,revisao=self.r,quota=['b1=5'],execute=True,out=out))
        p=out/'proposta.json'; final=self.root/'approval'
        a=SimpleNamespace(plano=self.p,revisao=self.r,proposta=p,confirmar_sha256=cons.sha(p),responsavel='Revisor',id=['d'],out=final)
        aq.approve(a)
        q=aq.validate_queue(self.p,final/'revisao_autorizada.csv',final/'fila_aquisicao.json')
        self.assertEqual([r['id_registro'] for r in q],['d'])
        self.assertEqual(q[0]['incluir_final'],'PENDENTE')
    def test_wrong_hash(self):
        out=self.root/'proposal'
        aq.prepare(SimpleNamespace(plano=self.p,revisao=self.r,quota=['b1=2'],execute=True,out=out))
        with self.assertRaises(ValueError):
            aq.approve(SimpleNamespace(plano=self.p,revisao=self.r,proposta=out/'proposta.json',confirmar_sha256='errado',responsavel='Revisor',id=None,out=self.root/'invalid'))
        self.assertFalse((self.root/'invalid').exists())
    def test_diagnostic_no_output(self):
        aq.prepare(SimpleNamespace(plano=self.p,revisao=self.r,quota=['b1=2'],execute=False,out=self.root/'none'))
        self.assertFalse((self.root/'none').exists())
    def test_download_direct_and_pending(self):
        item={'id_registro':'d','candidato':dict(self.raw[3],url_pdf_aberto='https://example.org/paper.pdf'),'responsavel':'Revisor'}
        audit={'paginas':3,'caracteres_texto':2000,'sha256':'x','titulo_literal_primeiras_paginas':True,'cobertura_termos_titulo':1.0,'doi_mencionado_primeiras_paginas':False,'ocr_possivelmente_necessario':False}
        with patch.object(aq.motor,'download_pdf',return_value=(True,'ok')) as dl, patch.object(aq,'inspect_pdf',return_value=audit),patch.object(aq.motor,'collect_all_pdf_candidates') as collect:
            result=aq.acquire_one(item,1,self.root/'download')
        self.assertEqual(result['status'],'PDF_RECUPERADO_PARA_REVISAO')
        self.assertEqual(result['incluir_final'],'PENDENTE')
        collect.assert_not_called(); dl.assert_called_once()
    def test_wrong_pdf_preserved_no_fallback(self):
        item={'id_registro':'d','candidato':dict(self.raw[3],doi='10.1234/d'),'responsavel':'Revisor'}
        audit={'paginas':2,'caracteres_texto':2000,'sha256':'x','titulo_literal_primeiras_paginas':False,'cobertura_termos_titulo':.1,'doi_mencionado_primeiras_paginas':False,'ocr_possivelmente_necessario':False}
        with patch.object(aq.motor,'download_pdf',return_value=(True,'ok')) as dl,patch.object(aq,'inspect_pdf',return_value=audit),patch.object(aq.motor,'collect_all_pdf_candidates') as collect:
            result=aq.acquire_one(item,1,self.root/'download')
        dl.assert_called_once(); collect.assert_not_called()
        self.assertEqual(result['status'],'PDF_PENDENTE_REVISAO_MANUAL')
        self.assertEqual(result['incluir_final'],'PENDENTE')
        self.assertEqual(result['tentativas'][0]['estado'],'PDF_IDENTIDADE_OU_TEXTO_PENDENTE')
    def test_link_filter(self):
        for url in ('https://example.org/a.pdf','https://example.org/article/download/1/2','https://example.org/doi/pdf/10.1/2','https://example.org/a.PDF?x=1'):
            self.assertTrue(aq.pdf_link(url),url)
        for url in ('','https://doi.org/10.1/a','https://hdl.handle.net/123/a','https://example.org/article/view/1','ftp://example.org/a.pdf','https://user:secret@example.org/a.pdf','https://example.org/a b.pdf'):
            self.assertFalse(aq.pdf_link(url),url)
    def test_filter_before_quota_and_audit(self):
        self.rows[1]['url_pdf_aberto']=''; self.raw[1]['url_pdf_aberto']=''
        self.rows[3]['url_pdf_aberto']='https://doi.org/10.1234/d'; self.raw[3]['url_pdf_aberto']=self.rows[3]['url_pdf_aberto']
        selected=aq.propose(self.plan,{'b1':2})
        self.assertEqual([r['id_registro'] for r in selected],['c'])
        audit=aq.documentary_audit(self.plan)
        self.assertEqual(len(audit),5)
        self.assertIn('SEM_LINK_PDF',audit[1]['motivos_impedimento_documental'])
        self.assertIn('TIPO_NAO_ARTIGO_OU_NAO_CONFIRMADO',audit[4]['motivos_impedimento_documental'])
        self.assertTrue(all(r['incluir_final']=='PENDENTE' for r in audit))
    def test_old_proposal_rejected(self):
        out=self.root/'prop'
        aq.prepare(SimpleNamespace(plano=self.p,revisao=self.r,quota=['b1=5'],execute=True,out=out))
        p=out/'proposta.json'; d=cons.read(p); del d['politica_documental']; p.unlink(); cons.write(p,d)
        with self.assertRaises(ValueError):
            aq.approve(SimpleNamespace(plano=self.p,revisao=self.r,proposta=p,confirmar_sha256=cons.sha(p),responsavel='Revisor',id=None,out=self.root/'old'))
    def test_queue_bypass_rejected(self):
        self.rows[3]['url_pdf_aberto']=''; self.raw[3]['url_pdf_aberto']=''
        self.p.unlink(); cons.write(self.p,self.plan)
        rows=[dict(r) for r in self.rows]
        rows[3].update(autorizar_aquisicao='ADQUIRIR',motivo_decisao_aquisicao='Teste',responsavel_decisao='Revisor')
        review=self.root/'review_bypass.csv'; cons.csv_write(review,rows,cons.REVIEW_FIELDS)
        q=self.root/'queue_bypass.json'; cons.authorize(SimpleNamespace(plano=self.p,revisao=review,out=q))
        with self.assertRaisesRegex(ValueError,'sem link PDF'):
            aq.validate_queue(self.p,review,q)
    def test_direct_no_pdf_no_network(self):
        item={'id_registro':'d','candidato':dict(self.raw[3],url_pdf_aberto=''),'responsavel':'Revisor'}
        with patch.object(aq.motor,'download_pdf') as dl,patch.object(aq.motor,'collect_all_pdf_candidates') as collect:
            with self.assertRaises(ValueError): aq.acquire_one(item,1,self.root/'blocked')
        dl.assert_not_called(); collect.assert_not_called(); self.assertFalse((self.root/'blocked').exists())
    def test_failed_download_no_fallback(self):
        item={'id_registro':'d','candidato':self.raw[3],'responsavel':'Revisor'}
        with patch.object(aq.motor,'download_pdf',return_value=(False,'resposta não parece PDF')) as dl,patch.object(aq.motor,'collect_all_pdf_candidates') as collect:
            result=aq.acquire_one(item,1,self.root/'failed')
        dl.assert_called_once(); collect.assert_not_called()
        self.assertEqual(result['status'],'NAO_RECUPERADO'); self.assertEqual(result['incluir_final'],'PENDENTE')
    def test_review_tamper(self):
        rows=cons.csv_read(self.r); rows[0]['titulo']='alterado'
        bad=self.root/'bad.csv'; cons.csv_write(bad,rows,cons.REVIEW_FIELDS)
        with self.assertRaises(ValueError): aq.validate_review(bad,cons.unique(self.rows))
