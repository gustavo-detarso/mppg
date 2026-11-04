# Plano de gates — integração B+ com proteção da F3.1

| Gate | Objetivo | Estado após esta entrega documental |
|---|---|---|
| G0 — baseline | Identificar commit, PM canônico e estado da árvore | Informado/checado; verificar novamente na instalação |
| G1 — documentação | Consolidar B+ 001/002 sem tocar autoridades | Pacote pronto; materialização local depende da execução explícita |
| G2 — adjudicação científica | Confrontar PM, protocolo e minuta atual | Divergência registrada; autoridade definitiva pendente |
| G3 — contrato funcional | Fechar modelo de dados, segurança, anuência e testes | Especificação inicial preparada; integração não executada |
| G4 — materialização de runtime | Implementar em namespace canônico | Não autorizada por este pacote |
| G5 — validação de produto | Regressões, artefato representativo e aceite humano | Pendente |
| G6 — Git | Staging → commit → publicação, separadamente autorizados | Não executado |
| G7 — migração histórica | F3.1 concluída, auditoria, importação em cópia e reconciliação | Pendente |

## Condições de bloqueio

Autoridade científica não identificada, inferência de PCC, merge ambíguo sem anuência, ausência de autenticador, migração que reescreve histórico, conflito de arquivos locais, inferência de fluxos PRISMA, falta de aceite de produto e autorização Git agregada.

## Ordem recomendada

1. Materializar **somente** a governança documental em diretório novo e localizado, sem staging, commit e push.
2. Conferir a documentação consolidada e registrar a aprovação documental de produto se o pesquisador assim decidir.
3. Reconciliar o protocolo científico usando a **minuta local atual**, não a versão do commit quando houver diferenças.
4. Definir uma frente funcional B+ autônoma; implementar protótipo integrado sem migrar a triagem ativa.
5. Completar a triagem F3.1, preservar histórico e preparar o migrador transacional.

**Controle conhecido da dissertação:** F3.1 — passo 2/3; duas etapas formais abertas: F3.1 e F3.6.
