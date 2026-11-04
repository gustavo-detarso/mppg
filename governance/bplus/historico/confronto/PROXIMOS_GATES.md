# Plano de transição seguro — B+

## Gate 0: estado já provado

- Testes do protótipo isolado: 17 de 17 aprovados no Debian conforme log fornecido pelo pesquisador.
- Integridade do bundle 001: `sha256sum -c SHA256SUMS` aprovado conforme log.
- PM canônico de **software**: `governance/MPPG_PROMPT_MASTER_CANONICO.md`, v3.0, identificado e lido por snapshot GitHub no commit informado.
- Protocolo de revisão da **dissertação**: localizado, com caráter preliminar declarado no próprio texto.

## Gate 1: auditoria local read-only (sem interrupção da triagem)

- Verificar que o repositório local continua no commit esperado e está íntegro; conferir `git status` e comparabilidade com `origin/master` sem fetch mutável.
- Conferir SHA-256 do PM com seu arquivo sidecar.
- Inspecionar documentação de fase e protocolo da dissertação; localizar a autoridade científica efetivamente vigente e as emendas/homologações posteriores ao documento preliminar.
- Confrontar os critérios da triagem v36.x com os documentos por versão, sem reclassificar registros.

## Gate 2: congelamento dos contratos

- `FRONT_AUTHORITY_LEDGER`, `CLOSURE_APPLICABILITY_MATRIX`, `ARTIFACT_ROLE_MAP`, `TEST_UNIVERSE_CONTRACT`.
- Contratos técnico, de produto, de segurança e de aceitação humana; suíte negativa contra aprovação automática.
- Definição das fronteiras do primeiro release: cadastro de pilares/revisões/campanhas e anuência; sem migração real.

## Gate 3: somente após autorização específica

- Materializar a integração sob namespace canônico do Academic Pipeline em arquivos **não staged**.
- Executar testes de regressão do software e da triagem, produzir demonstração com dados sintéticos, obter aceitação do pesquisador.
- Solicitar separadamente autorização para staging, commit e push.

## Gate 4: após triagem v36.14

- Auditoria dos 200 registros (156 resumos íntegros e 44 pendências documentais no baseline conhecido), conferência de decisões e hashes.
- Migrador não destrutivo, plano de rollback, confronto de contagens e evidência de equivalência; anuência humana em classificações temáticas.
- Dossiês por campanhas e relatórios por revisão, sempre com bases reais e documentadas.

**Critérios bloqueadores:** mudança de PCC sem emenda científica, classificação atribuída automaticamente, deduplicação ambígua resolvida sem anuência, perda/edição de histórico, contagem PRISMA inferida, protocolo não identificado ou produto sem aceite quando exigido.
