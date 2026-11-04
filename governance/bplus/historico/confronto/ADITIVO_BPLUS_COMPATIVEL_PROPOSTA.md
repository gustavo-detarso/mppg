# Aditivo prospectivo à governança do software — Modelo B+

**Código documental:** ADITIVO-BPLUS-002 (proposta isolada; o número não integra nomes operacionais).  
**Estado:** `PROPOSTA_NAO_INCORPORADA`.  
**Referência de autoridade:** `governance/MPPG_PROMPT_MASTER_CANONICO.md` (v3.0), commit `bb0999185b4f8155db7ff02acce5f68f0ef4e7a8`.

## Natureza e precedência

Constituir nova frente **funcional + documental** do Academic Pipeline MPPG, submetida integralmente ao PM v3 do software, sem reabrir refatoração encerrada, sem substituição do protocolo de revisão científica e sem alteração da triagem PCC em operação.

## Capacidade-alvo

1. **Projeto científico integrador:** objetivos e vínculo aos produtos científicos.
2. **Pilar temático:** identidade, tipo (analítico/revisão autônoma/síntese), definição e classificação criadas ou ratificadas pelo pesquisador; taxonomia versionada.
3. **Revisão:** pergunta, PCC, protocolo próprio, critérios e histórico temporal. Pilar não implica revisão automaticamente.
4. **Campanha de busca:** plataforma, consulta exata, filtros, data, arquivo de importação, contagens e vínculo aos projetos/revisões.
5. **Ocorrência, publicação e estudo:** identidades distintas; permitir muitas ocorrências da mesma publicação e publicações distintas do mesmo estudo, com validação de coincidências ambíguas.
6. **Associação artigo–pilar:** N:M; propostas de IA não geram vínculos até anuência humana.
7. **Resultados:** dossiês por campanha, PRISMA-ScR por revisão realmente executada e matriz integradora sem dupla contagem.
8. **Publicações acadêmicas:** vincular artigos e dissertação às revisões e conjuntos de evidências, sem declarar independência metodológica fictícia.

## Contrato de anuência humana científica

- Qualquer recomendação científica de IA é `PROPOSTA`; não é decisão.
- O pesquisador deve `APROVAR`, `EDITAR` ou `REJEITAR` expressamente, registrando identidade, versão de protocolo, evidência, timestamp, justificativa pertinente e hash do evento.
- Falha de consentimento, ausência de evidência adequada, divergência de versão/protocolo ou erro de identidade impede promoção.
- Uma decisão contextual de uma revisão não é promovida automaticamente para outra.
- A IA não altera critérios PCC, pilares oficiais, conclusões, inclusão/exclusão, síntese ou texto acadêmico final sem anuência humana.
- Operações técnicas automáticas não substituem confirmação de decisões científicas nem autorizações de escrita/Git.

## Contrato técnico da nova frente, a congelar antes de implementação

- `FRONT_CLASS=mixed` (funcional/documental; persistência somente na futura implantação).
- `FRONT_BASELINE_HEAD`: confirmar estado local e remoto convergente, sem assumir que commit do log seja atual para sempre.
- `GLOBAL_STRUCTURAL_REAUDIT_REQUIRED`: decidir por matriz de aplicabilidade, não por suposição.
- `USER_ACCEPTANCE_REQUIRED=true`; `PRODUCT_ARTIFACT_REQUIRED=true`.
- Modelo de dados operacional com **nomes canônicos estáveis**, sem sufixos de versão; sandbox 001 não é código vivo.
- Segurança: autenticação real antes de usar a anuência em produção; texto de justificativas e identificadores protegidos.
- Migração: idempotência, provas de proveniência e hash, comparação dos estados vigentes por revisão; jamais reescrever histórico v32.
- **Separação de gates:** somente leitura → autorização de materialização não staged → validação e apresentação do produto → aceite humano → autorização de staging → autorização de commit → autorização de publicação → auditoria de fechamento.

## Integração ao Plano Mestre

Aditivo deve ser **referenciado** no registro de frentes/roadmap do software; não anexar todo este texto ao fim do PM normativo como regra rival. Qualquer alteração do arquivo canônico exige diff mínimo, teste de coerência com §§ 3, 5–6, 31, 40–41 e 71, e todas as autorizações específicas.

O protocolo científico da dissertação requer exame independente e emenda científica prospectiva se a taxonomia/pilares alterar perguntas, elegibilidade ou método. Até então, o atual PCC e as decisões humanas permanecem registrados como executados, não reinterpretados retrospectivamente.
