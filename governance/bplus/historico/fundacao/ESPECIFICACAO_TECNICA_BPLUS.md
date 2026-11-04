# ESPECIFICAÇÃO TÉCNICA INICIAL — MPPG MODELO B+

**Estado:** protótipo isolado para arquitetura e testes; **não integrado à aplicação**.

## 1. Entidades de domínio

| Entidade | Chaves/relações | Invariantes |
|---|---|---|
| Projeto | project_id | Possui 0..N pilares, revisões, campanhas e produtos |
| Pilar | pillar_id, project_id | Tipo analítico/autônomo/síntese; taxonomia definida por pesquisador |
| Revisão | review_id, project_id, pillar_id opcional | Pergunta e SHA-256 do protocolo específico; classificação científica pertence à revisão |
| Campanha | campaign_id, project_id | Plataforma, equação, data, filtros, origem; pode sustentar mais de uma revisão documentada |
| Registro de busca | occurrence_id, campaign_id | Uma ocorrência recuperada; preserva ID bruto/arquivo/hash; pode apontar para uma publicação |
| Publicação | publication_id, DOI/PMID etc | Uma fonte bibliográfica identificada; pode ocorrer em várias campanhas |
| Estudo | study_id | Entidade futura para agrupar publicações diferentes sobre o mesmo estudo (não implementada neste primeiro protótipo) |
| Proposta IA | proposal_id, review_id, subject_id | Conteúdo, evidência, modelo e protocolo vinculados; não é decisão humana |
| Anuência | approval_id, proposal_id | Identidade humana, SIM, ação, justificativa e hash do evento |
| Associação temática | publication_id, pillar_id, approval_id | Múltiplos pilares por publicação; apenas após anuência explícita |
| Produto científico | product_id, project_id | Entidade futura: artigo/dissertação/relatório com linhagem de evidências (não implementada no protótipo) |

**Limites intencionais da prova de conceito:** o protótipo implementa projeto, pilar, revisão, campanha, publicação, ocorrência, proposta, anuência e associação. O conceito de *estudo*, mecanismos de identidade e produtos/publicações científicas requerem detalhamento antes de implantação real; não devem ser confundidos com tabelas existentes.

## 2. Máquina de estados de uma proposta

`PROPOSTA_IA` → `APROVADA_HUMANA` / `EDITADA_HUMANA` / `REJEITADA_HUMANA`

- Ausência de aprovação significa **sem decisão humana**.
- `APROVAR` só permite o conteúdo idêntico à proposta; diferença exige `EDITAR` com justificativa.
- `REJEITAR` não cria classificação temática, inclusão, exclusão ou vínculo.
- SHA de evidência/protocolo divergente bloqueia homologação, exige nova proposta vinculada ao contexto atualizado.
- Uma proposta só admite uma adjudicação; reavaliação demanda nova proposta/evento, preservando histórico.
- A proposta de atribuição temática gera vínculo efetivo exclusivamente **na mesma transação** em que a anuência é registrada.

## 3. Contagens e PRISMA-ScR

- `ocorrências`: recuperações por campanha/base, com repetição intencional de uma publicação.
- `publicações`: itens bibliográficos distintos verificados (não presumir igualdade = mesmo estudo).
- `estudos`: unidades científicas identificadas quando aplicável, potencialmente cobertas por várias publicações.
- `decisões`: eventos de seleção associados a uma revisão e protocolo, nunca totalizados entre revisões sem delimitar o denominador.
- Relatório PRISMA-ScR pertence à **revisão efetivamente executada**; relatórios por campanha compõem sua documentação, sem artificialmente caracterizar revisões autônomas.
- Não calcular contagens PRISMA a partir de números inferidos ou de exemplos sintéticos; exigir registros de importação, deduplicação e seleção auditáveis.

## 4. Integração com F3.1 v36.14 — contrato de migração futuro

Fonte principal das decisões humanas: `RESULTADOS_TRIAGEM/decisoes_humanas_v32.jsonl` no ambiente do usuário. Propostas assistidas separadas: `RESULTADOS_TRIAGEM/propostas_ia_v36.jsonl`. O código de v35/v36 apresenta chaves `indice_amostra`, `papel_revisor`, `decisao`, `pcc_populacao`, `pcc_conceito`, `pcc_contexto`, `justificativa`, `evidencia_url_ou_arquivo`, `arquivo_base_sha256` e datas. Nem todas as versões históricas possuem todos os campos. Uma migração real exigirá detecção de esquema, teste de idempotência e confrontação de hashes, sem registrar essas decisões antigas como se tivessem sido feitas dentro do B+.

**Já implementado na prova de conceito:** `preview-legado` lê JSONL e informa contagens agregadas e SHA do arquivo, sem gravar e sem divulgar nomes/justificativas.

**Ainda não implementado:** importador transacional, reconciliação de identidades, autenticação de usuários, PRISMA, geração de artigos, interface gráfica, controle de acesso e integração com MPPG principal.

## 5. Segurança, integridade e limitações

- O SQLite de demonstração exige caminho explícito e confirmação de criação; **recusa reutilizar caminho existente** na CLI.
- Eventos de propostas e anuências possuem triggers append-only e as anuências formam uma cadeia SHA-256 verificável. Isso detecta adulteração acidental ou alteração não autorizada no fluxo normal; não é proteção contra administrador com acesso à base.
- **Identidade humana neste protótipo é declarada pelo chamador, não autenticada.** O requisito de anuência obrigatória exige integração futura com autenticação/controle de permissões; este protótipo **não deve ser usado como autoridade científica de produção**.
- Os testes usam objetos sintéticos; não foram realizados sobre o ambiente Debian do usuário.
- Nenhuma chamada de rede, de IA ou modificação das versões v32–v36 faz parte deste pacote.

## 6. Aceite técnico mínimo para integração futura

1. Implementação sob namespace canônico do Academic Pipeline, sem duplicar serviços do projeto.
2. Migração idempotente: toda entrada rastreável à origem com hash, contagens e mapa de chaves.
3. Testes de aprovação, edição e rejeição; teste negativo para identidade não autorizada e confirmação ausente.
4. Modelo de estudo/publicação/ocorrência com casos de múltiplos relatórios do mesmo estudo.
5. Contagens por campanha e por revisão com critérios e protocolos preservados.
6. Teste de regressão da triagem: fila, propostas, decisões existentes e exportações inalteradas.
7. Homologação do pesquisador antes de promover alterações operacionais.
