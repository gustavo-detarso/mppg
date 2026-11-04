# Governança do Modelo B+ — Software MPPG / Dissertação

**Natureza:** documentação da nova frente, em estado **MATERIALIZADO_NAO_STAGED** somente após a instalação local do pacote; não é homologação de produto, ciência ou alterações Git.  
**Autoridade canônica do software:** `governance/MPPG_PROMPT_MASTER_CANONICO.md` (v3.0).  
**Autoridade científica:** protocolo de revisão da dissertação, após reconciliação da sua versão efetivamente vigente.  
**Baseline lido:** `bb0999185b4f8155db7ff02acce5f68f0ef4e7a8`, em 2026-11-04.

## Índice documental

| Arquivo | Papel | Situação |
|---|---|---|
| `ADITIVO_ARQUITETURA.md` | Enquadramento B+ e obrigações prospectivas | Candidato a homologação e registro em roadmap |
| `ESPECIFICACAO_TECNICA.md` | Entidades, invariantes, integração e requisitos de segurança | Contrato técnico de desenho, não runtime |
| `CONTRATO_ANUENCIA.md` | Autoridade exclusiva do pesquisador sobre decisões científicas de IA | Requisito aprovado pelo pesquisador; implementação de produção pendente |
| `PLANO_GATES.md` | Sequência de desenvolvimento, testes, aceitação e Git | Plano prospectivo |
| `RELATORIO_CONFRONTO.md` | Evidências do confronto com documentos canônicos | Diagnóstico de fonte fixa |
| `NOTA_RECONCILIACAO_CIENTIFICA.md` | Diferenças entre PCC e perguntas dos documentos consultados | Pendência científica, sem retificação automática |
| `front_authority.json` | Ledger de frente e gates aplicáveis | Snapshot inicial; não marca aceite ou fechamento |
| `registro_fontes.json` | Inventário e proveniência | Metadados para auditoria |
| `historico/` | Cópias byte a byte dos oito textos/documentos de governança de 001 e 002 | Prova documental, sem efeito normativo independente |

## Ordem de precedência

1. Prompt Master canônico de governança do software, v3, no diretório `governance/`.
2. Contratos da frente B+ compatíveis com a autoridade anterior.
3. Protocolo científico vigente homologado pelo pesquisador, para decisões de pesquisa (não confundido com o PM de software).
4. Evidências locais e decisões humanas, preservadas em suas versões e épocas.
5. Propostas, protótipos e arquivos históricos.

Nenhum dos documentos desta pasta substitui a autoridade superior. Todos são adicionados sem alterar `MPPG_PROMPT_MASTER_CANONICO.md`, seu `.sha256`, a minuta, o protocolo de revisão, o banco de dados nem a triagem F3.1.

## Situação e próximas autorizações

- O pesquisador escolheu o **Modelo B+** e exigiu **anuência humana para toda decisão científica da IA**.
- A prova de conceito do pacote 001 teve 17/17 testes concluídos no Debian conforme log enviado.
- Esta integração documental **não implementa** autenticação de usuários nem associações temáticas automáticas.
- A inserção destes documentos no diretório local, caso realizada, é **materialização não staged**; `git add`, commit e push exigem autorização específica e separada.
- A existência destes arquivos não resolve o conflito de versões da pergunta/PCC científica; ver `NOTA_RECONCILIACAO_CIENTIFICA.md`.

Controle da dissertação no último relato: **F3.1 — passo 2/3**; etapas formais abertas da Fase 3: **F3.1 e F3.6** (duas). Esse controle não foi reaberto ou renumerado pelo B+.
