# Aditivo arquitetural prospectivo — Modelo B+

**Identificação:** MPPG-BPLUS-ARQUITETURA  
**Situação:** escopo conceitual escolhido pelo pesquisador; **documento candidato à incorporação formal na governança**, sem mudança automática do Prompt Master ou do protocolo científico.  
**Data:** 2026-11-04.  
**Frente:** nova capacidade funcional e documental, independente da triagem atual.

## Finalidade

O MPPG deverá suportar projetos científicos integradores constituídos por pilares definidos pelo pesquisador, revisões autônomas quando justificadas, múltiplas campanhas de busca, acervo compartilhado com proveniência e produtos científicos (dissertação e artigos). Cada pilar poderá ser **analítico**, de **revisão autônoma** ou de **síntese**; a designação de pilar não cria automaticamente uma revisão independente, novo PCC ou relatório PRISMA-ScR.

## Regras constitutivas

1. **Pesquisador como autoridade:** a IA emite proposta auditável, nunca decisão científica final. Toda inclusão, exclusão, associação a pilar, interpretação, classificação, elegibilidade, resolução de duplicidade ambígua, extração interpretativa e conclusão depende de ato expresso do pesquisador.
2. **Taxonomia humana:** pilares e alterações de seus nomes, escopos e objetivos são definidos ou aprovados pelo pesquisador, com versionamento. A IA não cria pilares oficiais autonomamente.
3. **Objetos distintos:** projeto, pilar, revisão, campanha, ocorrência, publicação, estudo e produto científico têm identidades diferentes.
4. **Contextualização:** decisões de elegibilidade estão vinculadas à revisão, à versão do protocolo e à evidência; reutilização entre revisões exige ato humano explícito documentado.
5. **Histórico append-only:** retificações não sobrescrevem nem apagam decisões anteriores; hash, autoria, data e fonte são mantidos.
6. **Busca e deduplicação:** conservar equações, bases, datas, filtros, exportações e múltiplas ocorrências de uma publicação; colisões ambíguas dependem de adjudicação humana.
7. **Relatórios metodológicos:** cada campanha gera seu dossiê; PRISMA-ScR corresponde à revisão efetivamente executada, sem dupla contagem e sem considerar um pilar uma revisão apenas porque foi nomeado.
8. **Produção científica:** cada artigo requer pergunta/contribuição própria e transparência sobre a reutilização das evidências; não atribuir a um artigo independente um procedimento de busca/seleção que não ocorreu.
9. **Segurança e privacidade:** o módulo definitivo exige autenticação real, permissões, proteção de dados e auditoria; a prova de conceito isolada não basta como sistema de homologação científica.
10. **Compatibilidade:** primeira triagem v36.14 e seus JSONL permanecem inalterados; não recalcular decisões, não inventar novas datas, fontes ou estratégias retrospectivas.

## Entregáveis futuros

| ID | Produto | Critério de aceite |
|---|---|---|
| BPLUS-01 | Projetos e pilares | Cadastro/versionamento humano, múltiplas associações |
| BPLUS-02 | Revisões e protocolos | Pergunta, PCC, critérios, hash e autoridade do protocolo |
| BPLUS-03 | Campanhas | Proveniência e importação rastreáveis |
| BPLUS-04 | Acervo | Separação de ocorrências, publicações e estudos; duplicatas incertas adjudicadas |
| BPLUS-05 | Anuência científica central | Não há decisão sem agente humano autenticado e confirmação explícita |
| BPLUS-06 | Classificação temática | Propostas sem promoção automática |
| BPLUS-07 | Relatórios por revisão | Contagens reais, PRISMA-ScR só quando aplicável |
| BPLUS-08 | Síntese e produtos | Linhagem das evidências e aprovação de sínteses |
| BPLUS-09 | Migração do piloto | Idempotência, preservação de hash e equivalência de decisões |

## Relação com a Fase 3

A F3.1 continua em execução; a F3.6 continua formalmente aberta. F3.2 a F3.5 não são reabertas apenas por esta nova capacidade. A frente B+ deve ser registrada prospectivamente no planejamento de evolução do software sob a autoridade do Prompt Master v3; sua existência não constitui, por si, uma nova etapa formal da dissertação.

## Vigência e limites

A escolha conceitual de B+ foi expressa pelo pesquisador, mas **não** equivale a aceitar produto integrado, alterar o protocolo de pesquisa, autorizar staging/commit/push ou aprovar classificações temáticas futuras. A aplicação de PCC por pilar ou a criação de revisões autônomas dependerá de protocolo científico correspondente e de avaliação das implicações para a dissertação.
