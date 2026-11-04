# PROPOSTA DE ADITIVO AO PLANO MESTRE — MPPG / DISSERTAÇÃO

**Identificação documental:** ADITIVO-PM-BPLUS-001  
**Data de elaboração:** 2026-11-04  
**Natureza:** aditivo complementar proposto; **não incorporado ao PM canônico**  
**Decisão de referência:** adoção do Modelo B+ pelo pesquisador; anuência humana obrigatória a toda decisão científica assistida por IA.  
**Precedência:** o PM vigente, o protocolo científico aprovado e as decisões humanas já registradas mantêm sua autoridade. Em divergência, interromper a promoção, localizar a autoridade canônica e registrar a resolução.  
**Estado de integração:** **PENDENTE_DE_CONFRONTO_COM_PM_CANONICO_LOCAL**.

## 1. Objetivo do aditivo

Estender o Academic Pipeline MPPG para um **Projeto Científico Integrador** constituído por pilares temáticos definidos pelo pesquisador, campanhas de buscas rastreáveis, revisões autônomas quando metodologicamente justificadas e produtos científicos independentes, incluindo artigos e a dissertação integradora.

Essa alteração é de **arquitetura prospectiva**. Não altera retroativamente a pergunta PCC, os critérios, as buscas ou os procedimentos efetivamente aplicados ao corpus atual. Toda emenda do protocolo de pesquisa exige registro temporal, justificativa, alcance e tratamento explícito dos registros já processados.

## 2. Princípios normativos

1. **Autoridade científica humana:** a IA só pode emitir propostas; nenhum efeito científico conclusivo ou classificação definitiva ocorre sem anuência explícita do pesquisador competente.
2. **Separação de objetos:** projeto ≠ pilar ≠ revisão ≠ campanha de busca ≠ registro recuperado ≠ publicação ≠ estudo ≠ produto científico.
3. **Pilares definidos pelo pesquisador:** o software não inventa pilares oficiais; a IA pode sugerir rótulos como propostas não ratificadas.
4. **Três tipos de pilar:** analítico, revisão autônoma e síntese; um pilar analítico não recebe automaticamente PRISMA-ScR próprio.
5. **Rastreabilidade de resultados:** todos os registros de buscas mantêm fonte, estratégia, data, filtros, arquivo bruto e hash quando disponíveis; uma publicação pode ocorrer em várias campanhas.
6. **Decisão contextualizada:** a elegibilidade vale para a revisão e para uma versão do protocolo. Sua transposição para outra revisão requer nova decisão ou ato expresso de reaproveitamento segundo os critérios vigentes.
7. **Irreversibilidade lógica do histórico:** retificações são novos eventos, não sobreposições silenciosas.
8. **Separação operacional:** o código da triagem v36.14 e os JSONL vigentes não são alterados pela implantação experimental B+.
9. **Interoperabilidade e privacidade:** relatórios públicos não expõem nomes, textos livres ou URLs sensíveis sem verificação.
10. **Transparência de publicação:** a reutilização de fontes entre artigos exige identificar sobreposição, escopos distintos e contribuição científica original; não produzir múltiplos PRISMA-ScR sem revisões realmente independentes.

## 3. Escopo e entregáveis prospectivos

| ID | Entregável | Critério mínimo de aceite |
|---|---|---|
| BPLUS-01 | Gerenciador de projetos e pilares | Criação humana versionada; pilares N:M com publicações; exclusão lógica auditável |
| BPLUS-02 | Revisões e protocolos versionados | Pergunta, PCC, critérios, versão/hash e status de aprovação vinculados à revisão |
| BPLUS-03 | Campanhas multibusca | Estratégias, fontes, datas e importações com proveniência; vínculo N:M com revisões |
| BPLUS-04 | Acervo e deduplicação | Separar ocorrências, publicações e estudos; correspondências ambíguas dependem de anuência |
| BPLUS-05 | Motor central de anuência | Estados PROPOSTA, APROVADA, EDITADA, REJEITADA; nenhuma promoção sem agente humano autenticado |
| BPLUS-06 | Classificação temática | Rótulos propostos pela IA e aprovados pelo pesquisador, inclusive múltiplos pilares por artigo |
| BPLUS-07 | Relatórios por revisão | Contagens e PRISMA-ScR apenas para fluxos efetivamente realizados; anexos de buscas e critérios |
| BPLUS-08 | Síntese integradora | Matriz entre pilares, convergências, diferenças e limites; homologação interpretativa humana |
| BPLUS-09 | Migração validada do piloto | Preservar bytes e hashes históricos; nenhuma decisão recalculada silenciosamente |

## 4. Mapeamento às fases já existentes

- **F3.1 (aberta):** manter triagem PCC no modo atual até seu fechamento; desenvolver BPLUS-01 a 05 em área isolada sem acoplar à navegação.
- **F3.2 a F3.5 (estado anterior homologado):** não reabrir nem renumerar. Se houver ampliação de funcionalidades, registrá-la como nova demanda arquitetural em aditivo prospectivo, sem afirmar reexecução das etapas anteriores.
- **F3.6 (aberta):** acrescentar a capacidade futura de relatórios por revisão autônoma e síntese integradora, com contagem apropriada de duplicatas.
- **Nova linha de evolução B+:** gerenciar por entregáveis BPLUS-01 a 09 até o PM local determinar se deverão integrar uma fase futura do software ou uma ampliação formal de escopo.

**Estado formal conhecido na elaboração:** F3.1 — passo 2/3; duas etapas formais abertas da Fase 3: F3.1 e F3.6. Este aditivo **não altera** tal controle.

## 5. Regra de transição do corpus 1

O corpus atual de 200 registros é um **piloto/campanha inicial historicamente documentado**: 156 resumos íntegros no último inventário e 44 com tratamento documental específico. Esses números são o **baseline conhecido**, não um balanço atualizado de decisões.

1. Finalizar a triagem corrente sem reescrever eventos de `decisoes_humanas_v32.jsonl`.
2. Executar inspeção **somente leitura**, registrar hashes, contagens e incongruências.
3. Identificar a campanha inicial com suas fontes e estratégias **realmente executadas** (não inferir retrospectivamente parâmetros ausentes).
4. Importar ocorrências e decisões de maneira transacional, mantendo índices e identificadores originais.
5. Criar propostas de associação aos pilares somente depois da definição humana da taxonomia; cada associação requer nova anuência explícita.
6. Confrontar contagens de entrada/saída, hash dos arquivos originais e equivalência das decisões vigentes antes da promoção da migração.

## 6. Aceitação e controle de mudanças

- **O pesquisador aprovou o Modelo B+ como direção arquitetural e a regra de anuência.**
- **Não** existe, neste pacote, alteração do arquivo PM canônico, de protocolo aprovado, do repositório Git do usuário, do SQLite operacional ou da rotina de triagem.
- Esta minuta deve ser confrontada com a versão correta do PM, acrescida de identificação, seção e versão previstas no documento canônico, antes de ser incorporada.
- Homologação técnica de código e homologação científica das classificações são atos distintos; ambas precisam de evidência.

## 7. Referências metodológicas de enquadramento

- JBI Manual for Evidence Synthesis, capítulo de revisões de escopo, busca e charting: https://jbi-global-wiki.refined.site/space/MANUAL/355862749/10.2.6%2BSearching%2Bfor%2Bthe%2Bevidence
- PRISMA-ScR, página oficial: https://www.prisma-statement.org/scoping

Essas referências sustentam documentação de seleção, busca e relato, não instituem uma obrigação de um PRISMA independente por cada pilar.
