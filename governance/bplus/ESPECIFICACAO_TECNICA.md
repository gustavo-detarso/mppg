# Especificação técnica — plataforma científica B+

**Status:** contrato de desenho; a implementação operacional do Academic Pipeline permanece futura. A prova de conceito 001 não é código vivo do sistema principal.

## Entidades e invariantes

| Entidade | Relações | Requisito |
|---|---|---|
| Projeto | projeto → pilares, revisões e produtos | Contexto integrador e autoridade científica |
| Pilar | projeto → 0..N pilares | Analítico, autônomo ou síntese; definido pelo pesquisador |
| Revisão | projeto/pilar opcional → revisão | Questão, PCC, protocolo/versionamento e decisões locais |
| Campanha | projeto → campanhas ↔ revisões | Pesquisa efetivamente executada, com origem e filtros |
| Ocorrência bibliográfica | campanha → ocorrências | Importação individual, identificador, arquivo e hash |
| Publicação | ocorrências → publicação | DOI/PMID etc. verificados, pode aparecer em várias campanhas |
| Estudo | estudo → 1..N publicações | Reconciliação de múltiplos relatórios; não confundir publicação e estudo |
| Proposta assistida | objeto + revisão + protocolo + evidência | Nunca promove vínculo ou decisão sozinha |
| Anuência | proposta → evento humano | Autenticação/justificativa/hash e mudança de estado na mesma transação |
| Associação temática | pilar ↔ publicação/estudo | N:M, somente após anuência |
| Produto científico | projeto/revisões/estudos → artigo/dissertação | Linhagem e originalidade; revisão independente quando real |

## Fluxo científico

1. Pesquisador cria e aprova taxonomia de pilares e, quando aplicável, protocolos de revisões independentes.
2. Campanhas são registradas com equações, bases, datas, arquivos brutos e resultados; a importação preserva ocorrências originais.
3. Deduplicação confirma identidades; casos ambíguos são pendências, não merges automáticos.
4. IA propõe classificações PCC e por pilar com evidências textuais; o pesquisador adjudica.
5. As decisões científicas são versionadas por revisão/protocolo, sem transferência automática.
6. Produzir matrizes e dossiês por campanha; PRISMA-ScR por revisão efetivamente conduzida; síntese integradora com contagens únicas quando aplicável.

## Migração futura da triagem inicial

- Arquivos históricos informados: `RESULTADOS_TRIAGEM/decisoes_humanas_v32.jsonl` e `RESULTADOS_TRIAGEM/propostas_ia_v36.jsonl`, no ambiente de resgate da F3.1.
- **Não executar migração antes de auditoria read-only completa, teste de idempotência, detecção de esquema real, prova de equivalência de decisões vigentes e anuência para escrita.**
- Preservar 200 registros do piloto (156 com resumo SHA256 íntegro e 44 com pendências documentais conforme último inventário); esses números não são contagem atualizada.
- Preservar índices/identificadores, decisões humanas, fontes e hashes sem inventar estratégias de busca, datas ou duas revisões inexistentes.
- Importador deverá operar sobre cópia e retornar relatório de reconciliação antes de qualquer promoção.

## Gates mínimos de aceite

- Testes negativos de aprovação automática, autoria não autenticada, replay e evidência/protocolo divergentes.
- Testes positivos de aprovação, edição, rejeição, múltiplos pilares e revisões com protocolo diverso.
- Testes de deduplicação ambígua, importação idempotente, separação ocorrência/publicação/estudo e contagens por revisão.
- Regressão da navegação, bloqueio de decisões pendentes e integridade dos JSONL v32/v36.
- Segurança de segredos, privacidade e trilhas de auditoria.
- Artefato representativo, aceitação do pesquisador e separação dos gates Git.

## Limitações atuais

Não estão integrados ao software principal autenticação de aprovadores, gestão de estudos e produtos, migração real, fluxos PRISMA-ScR multiprojeto, interface e produção de artigos. Os 17 testes informados pertencem somente ao protótipo isolado do pacote 001.
