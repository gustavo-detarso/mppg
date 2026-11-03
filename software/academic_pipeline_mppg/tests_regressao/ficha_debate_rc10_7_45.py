import ast, json, re, shutil, sys, tempfile, types, unittest, zipfile, unicodedata
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path.cwd().resolve()
sys.path.insert(0, str(ROOT))

# Minimal stubs for modules intentionally absent from the user-provided 14-file package.
utils = types.ModuleType('app_bundle.scripts.pipeline.utils')
utils.shorten_text = lambda s, n=0: str(s)[:n] if n else str(s)
utils.resolve_path = lambda v, base: ((Path(base) if base else Path.cwd())/str(v)) if v else None
utils.slugify = lambda x: re.sub(r'[^a-z0-9]+','_',str(x).lower())
utils.normalize_title_loose = lambda s: re.sub(r'\s+',' ',''.join(c for c in unicodedata.normalize('NFKD',str(s).lower()) if not unicodedata.combining(c)))
utils.write_text = lambda p,s: Path(p).write_text(s)
utils.write_json = lambda p,v: Path(p).write_text(json.dumps(v))
utils.latex_escape = lambda s: str(s)
utils.normalize_snippet_placeholders = lambda x: x
sys.modules[utils.__name__] = utils
cit=types.ModuleType('app_bundle.scripts.pipeline.citation_renderer')
cit.extract_cited_keys_from_model_inline=lambda *a: []
cit.extract_latex_cited_keys=lambda *a: []
cit.render_latex_inlines=lambda *a: ''
sys.modules[cit.__name__] = cit
prom=types.ModuleType('app_bundle.scripts.pipeline.prompt_manager')
class PB:
 text = ''
 def report(self): return {'test':True}
prom.load_prompt_bundle=lambda *args,**kwargs: PB()
sys.modules[prom.__name__] = prom
for name,kwargs in [
 ('bibliography_manager', {'split_bib_entries':lambda s:[], 'bib_entry_key':lambda s:None}),
 ('diagnostics',{'now_iso':lambda:'test','PIPELINE_VERSION':'test'}),
 ('institution_profiles',{'find_app_bundle':lambda *a: None}),
 ('institution_layouts',{'resolve_layout_spec':lambda *a,**kw:None}),
]:
 m=types.ModuleType('app_bundle.scripts.pipeline.'+name)
 for k,v in kwargs.items():setattr(m,k,v)
 sys.modules[m.__name__]=m

from app_bundle.scripts.pipeline import document_model as dm
from app_bundle.scripts.pipeline import document_builder as builder
from app_bundle.scripts.pipeline import quality_report as qr
from app_bundle.scripts.pipeline import institution_compliance as ic
from app_bundle.scripts.pipeline import corpus_manager as corpus
from app_bundle.scripts.pipeline import render_docx as rd
from academic_pipeline import bibliographic_source_acquisition as acquire
from academic_pipeline import document_orchestration as orch

CFG={'documento':{'layout':'fgv_ficha_debate','tipo_documento':'atividade'},'atividade':{'pagina_unica':True}}

def doc(items=None):
 if items is None:
  base='Este é um argumento acadêmico substantivo sobre a tributação de mercadorias e a neutralidade no mercado nacional e internacional.'
  items=[base*3]*5
 return dm.AcademicDocument.model_validate({
  'metadata':{'tipo_documento':'atividade','titulo':'Tema de debate'},
  'sections':[{'title':'Ficha de debate','blocks':[{'type':'numbered_list','items':items}]}],
  'bibliography':{'entries_used':['foo2020'],'bib_path':'foo.bib','style':'abnt'},
 })

class TestPatch(unittest.TestCase):
 def test_debate_contract_15_segments_and_citation_detected(self):
  d=doc(['texto de ciência e pesquisa']*15)
  self.assertTrue(builder._debate_violations(d))
  d=doc(['texto de ciência e pesquisa']*4+['<citation>'])
  self.assertTrue(builder._debate_violations(d))

 def test_debate_good_model(self):
  base='Este é um argumento acadêmico substantivo sobre a tributação de mercadorias e a neutralidade no mercado nacional e internacional.'
  d=doc([base*3]*5)
  self.assertEqual(builder._debate_violations(d),[])

 def test_debate_retry_bounded(self):
  valid=doc()
  invalid=doc(['texto']*15)
  cli=Mock()
  cli.responses.parse.side_effect=[types.SimpleNamespace(output_parsed=invalid),types.SimpleNamespace(output_parsed=valid)]
  got=builder.build_document_model(cli,'model',CFG,[],[],[],Path('a.bib'))
  self.assertEqual(len(got.sections[0].blocks[0].items),5)
  self.assertEqual(cli.responses.parse.call_count,2)
  self.assertTrue(json.loads(got.diagnostics.prompts_json)['debate_repair'])

 def test_bad_retry_fails_safely(self):
  bad=doc(['erro']*15)
  cli=Mock()
  cli.responses.parse.return_value=types.SimpleNamespace(output_parsed=bad)
  with self.assertRaises(RuntimeError):
   builder.build_document_model(cli,'model',CFG,[],[],[],Path('a.bib'))
  self.assertEqual(cli.responses.parse.call_count,2)

 def test_prompt_debate_and_default_other_layout(self):
  s=builder.build_prompt(CFG,[],[],[],Path('a.bib'))
  self.assertIn('EXATAMENTE CINCO',s)
  self.assertIn('não exige seção de referências',s)
  orig=builder.build_prompt({'documento':{'layout':'atividade_fgv'}},[],[],[],Path('a.bib'))
  self.assertIn('Use citações como objetos',orig)
  self.assertNotIn('EXATAMENTE CINCO',orig)

 def test_quality_specific_exemptions(self):
  d=doc()
  res=qr.build_quality_report(d,cfg=CFG)
  self.assertNotIn('conclusão',' '.join(res['warnings']))
  self.assertEqual(res['bibliography_entries_not_cited'],[])
  self.assertIn('dispensadas',qr.render_quality_markdown(res))
  base=qr.build_quality_report(d,cfg={'documento':{'layout':'atividade_fgv'}})
  self.assertTrue(any('conclusão' in x for x in base['warnings']))

 def test_compliance_ficha_no_refs_and_visual_box(self):
  org='''#+LATEX_HEADER: \\addbibresource{foo.bib}\n#+begin_export latex\n\\begin{tcolorbox}[colback=blue,colframe=blue,title={Ficha Técnica},boxrule=.4pt]\n\\end{tcolorbox}\n#+end_export\n* Ficha de debate\n1. Teste\n'''
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'f.org';p.write_text(org)
   items=[];ic._check_org(CFG,{},p,items)
   status={x.id:x.status for x in items}
   self.assertEqual(status['org.references'],'pass')
   self.assertEqual(status['activity.ficha_tecnica'],'pass')
   items=[];ic._check_org({'documento':{'layout':'atividade_fgv','tipo_documento':'atividade'}},{},p,items)
   self.assertEqual({x.id:x.status for x in items}['org.references'],'fail')

 def test_docx_no_bibliography_and_no_pagebreak(self):
  d=doc()
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'f.docx'
   rd.render_docx(d,p,cfg=CFG)
   from docx import Document
   got=Document(p)
   txt=' '.join(x.text for x in got.paragraphs)
   self.assertNotIn('REFERÊNCIAS',txt)
   self.assertNotIn('RESUMO',txt)
   self.assertFalse(any('w:type="page"' in para._p.xml for para in got.paragraphs))
   p2=Path(tmp)/'a.docx'
   rd.render_docx(d,p2,cfg={'documento':{'layout':'atividade_fgv'}})
   self.assertIn('REFERÊNCIAS',' '.join(p.text for p in Document(p2).paragraphs))

 def test_wizard_zip_generated_correctly(self):
  source=(ROOT/'app_bundle/scripts/pipeline/academic_pipeline_toml_generator_interativo.py').read_text()
  mod=ast.parse(source)
  fun=next(n for n in mod.body if isinstance(n,ast.FunctionDef) and n.name=='maybe_copy_to_project')
  code=compile(ast.Module(body=[fun],type_ignores=[]),'wizard_subset.py','exec')
  scope={'Path':Path,'shutil':shutil}
  exec(code,scope)
  with tempfile.TemporaryDirectory() as td:
   src=Path(td)/'plano.txt';src.write_text('Orientações originais\n')
   dst=Path(td)/'orientacoes.zip'
   result=scope['maybe_copy_to_project'](str(src),dst)
   self.assertEqual(Path(result),dst)
   with zipfile.ZipFile(dst) as z:self.assertEqual(z.read('plano.txt'),src.read_bytes())
   self.assertEqual(src.read_text(),'Orientações originais\n')

 def test_orientation_invalid_zip_explains(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);(root/'orientacoes.zip').write_text('texto puro')
   with self.assertRaisesRegex(RuntimeError,'não é um ZIP'):
    corpus.collect_orientation_docs({'__config_dir__':str(root),'orientacoes':{'paths':['orientacoes.zip']}},root/'work')

 def test_ocr_missing_binary_is_reported(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'x.pdf';p.write_bytes(b'%PDF-test')
   with patch.object(acquire.shutil,'which',return_value=None):
    path,reason,_=acquire._try_ocr_pdf(p,'title',1000,Path(td),'abc')
   self.assertIsNone(path);self.assertIn('indisponivel',reason)

 def test_ocr_success_preserves_original_and_reports_custody(self):
  from pypdf import PdfWriter
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);original=root/'original.pdf';pdf=PdfWriter();pdf.add_blank_page(width=595,height=842)
   with original.open('wb') as f:pdf.write(f)
   sha_before=acquire._hash_file(original)
   def fake_subprocess(argv,**kwargs):
    Path(argv[-1]).write_bytes(original.read_bytes())
    return types.SimpleNamespace(returncode=0,stderr='')
   with patch.object(acquire.shutil,'which',return_value='/usr/bin/ocrmypdf'),patch.object(acquire.subprocess,'run',side_effect=fake_subprocess),patch.object(acquire,'_validated_pdf',return_value=(True,'ok')):
    result,reason,custody=acquire._try_ocr_pdf(original,'título',1000,root,'hashid')
   self.assertTrue(result.exists())
   self.assertEqual(reason,'ocr_pdf_substantivo_e_titulo_conferidos')
   self.assertTrue(Path(custody).exists())
   self.assertEqual(acquire._hash_file(original),sha_before)
   self.assertEqual(acquire._hash_file(Path(custody)),sha_before)
   result.unlink()

 def test_ocr_failure_removes_temporary_files(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);original=root/'original.pdf';original.write_bytes(b'%PDF-not-real')
   with patch.object(acquire.shutil,'which',return_value='/usr/bin/ocrmypdf'),patch.object(acquire.subprocess,'run',return_value=types.SimpleNamespace(returncode=6,stderr='failed')):
    result,reason,_=acquire._try_ocr_pdf(original,'título',1000,root,'hashid')
   self.assertIsNone(result)
   self.assertIn('ocr_falhou',reason)
   self.assertEqual(list(root.glob('.ocr_*.pdf')),[])

 def test_pdf_compliance_pagecount_1_vs_2(self):
  from pypdf import PdfWriter
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'f.pdf';writer=PdfWriter();writer.add_blank_page(width=595,height=842)
   with p.open('wb') as f:writer.write(f)
   items=[];ic.run_institution_compliance(CFG,pdf_path=p)
   report=ic.run_institution_compliance(CFG,pdf_path=p)
   self.assertEqual({x['id']:x['status'] for x in report['items']}['pdf.single_page'],'pass')
   writer.add_blank_page(width=595,height=842)
   with p.open('wb') as f:writer.write(f)
   report=ic.run_institution_compliance(CFG,pdf_path=p)
   self.assertEqual({x['id']:x['status'] for x in report['items']}['pdf.single_page'],'fail')

 def test_staged_runtime_pdf_overflow_fails(self):
  from pypdf import PdfWriter
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'f.pdf';wr=PdfWriter()
   for i in range(2):wr.add_blank_page(width=595,height=842)
   with p.open('wb') as f:wr.write(f)
   rt={'doc_cfg':{'layout':'fgv_ficha_debate','exportar_pdf':True},'latex_cfg':{},'config_dir':Path(td),'resolve_path':lambda *args:None,'stage':lambda *args:None,'org_path':Path(td)/'f.org','run_compile_sequence':lambda *args,**kwargs:p}
   with self.assertRaisesRegex(RuntimeError,'gerou 2 páginas'):
    orch.run_document_stage_006(None,rt)

if __name__=='__main__':unittest.main(verbosity=2)
