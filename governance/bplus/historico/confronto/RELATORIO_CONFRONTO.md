# MPPG — Confronto canônico do Modelo B+

**Estado:** análise somente leitura / proposta documental; sem alterações no repositório do pesquisador.  
**Data:** 2026-11-04.  
**Snapshot Git identificado no log do pesquisador:** `bb0999185b4f8155db7ff02acce5f68f0ef4e7a8`.

## 1. Autoridades localizadas no mesmo commit

| Autoridade | Caminho no repositório | Git blob SHA | Natureza |
|---|---|---|---|
| PM canônico do **software** | `governance/MPPG_PROMPT_MASTER_CANONICO.md` | `cc5cb8c9cec86038a71945a8a563895e0be828f1` | Governança e evolução do Academic Pipeline, v3.0 |
| Protocolo da **revisão científica** | `dissertacao/01_projeto/protocolo_revisao/protocolo_revisao_escopo_governanca_riscos_pmf.org` | `829df4cf25e40c3e8cab7e10821bdb1442db079c` | Delimitação, PCC, seleção e síntese da revisão, com estado preliminar indicado no texto |
| Minuta ativa da **dissertação** | `dissertacao/01_projeto/minuta_ativa/conteudo.org` | `716e35ab1669c8d254a8ca497ecc1007cde39632` | Pergunta geral e estrutura de dissertação |
| Aditivo B+ precedente | `ADITIVO_PM_BPLUS_PROPOSTA.md` no pacote isolado 001 | — | Proposta de arquitetura, não incorporada |

As três primeiras fontes foram lidas por ferramenta do GitHub com `ref` fixado ao commit acima, **não** pela cópia local do pesquisador. Um Git blob SHA **não** é o SHA-256 do arquivo. O arquivo `.sha256` adjacente ao PM de software deve ser verificado localmente antes de qualquer promoção.

## 2. Regras do Prompt Master do software aplicáveis ao B+

- **§§ 0, 4:** o PM v3 do software é autoridade normativa de engenharia; planos de frente devem ser subordinados a ele.
- **§ 3:** nomenclatura operacional estável e canônica; versões ficam em Git/manifests, não em nomes vivos com `_vN`.
- **§ 5:** separação entre leitura e escrita; materialização, staging, commit e push demandam autorizações específicas e distintas.
- **§§ 6, 6A–6H:** inception, classificação de frente, matrizes de aplicabilidade, contratos de produto e aceitação humana.
- **§ 31:** `FRONT_AUTHORITY_LEDGER` com baseline, escopo, hashes, gates e aceitação.
- **§§ 40–41, 49–50:** testes sintéticos não bastam para declarar funcionalidade perceptível integrada e aceita; resultado representativo e aprovação humana aplicável são necessários.
- **§ 71:** nova funcionalidade é oportunidade/frente separada, não regressão automática das fases encerradas.

## 3. Pendência científica constatada

O protocolo científico localizado no repositório apresenta como questão principal: **referenciais e mecanismos para identificar, avaliar e tratar riscos de concessões e negativas indevidas de benefícios de proteção social**, com PCC focado em requerentes/beneficiários, governança de riscos decisórios e sistemas de proteção social; o documento é qualificado como **versão preliminar para apreciação do orientador**.

A matriz operacional da triagem v36.x foi descrita no projeto com outra formulação: **mecanismos de fundamentação e revisão de conclusões médico-periciais sobre incapacidade laboral** na literatura de burocracia e governança de riscos, com trilhas `APLICADA` e `TEORICA`.

A minuta ativa, por sua vez, pergunta **como a governança de riscos pode orientar o tratamento institucional dos riscos de concessão e de negativa indevidas**, conciliando integridade, eficiência, equidade e proteção social na interface com a PMF.

**Não há prova, neste confronto, de qual versão é o protocolo científico vigente homologado para a triagem.** Não substituir automaticamente pergunta, PCC, critérios nem decisões humanas existentes. A pendência exige reconciliação documental explícita (versões, datas, mudanças, autoridade e impacto sobre as decisões). A simples presença no repositório não torna o documento cientificamente homologado.

## 4. Conclusão operacional

**Aditivo B+ arquitetural: compatível em princípio com o PM v3 do software, sob controles de frente nova, validação técnica, produto e aceitação humana.** A integração real e o status do protocolo científico permanecem pendentes.

**Gate atual:** `READONLY_INCEPTION`; `USER_ACCEPTANCE` do produto B+ em ambiente de produção = `PENDING`; `STAGING/COMMIT/PUSH` = não autorizados pelo pacote.

**Impacto sobre F3.1:** nenhum; manter triagem v36.14 em execução e histórico intacto. **Controle informado:** F3.1, passo 2/3; duas etapas formais da Fase 3 abertas: F3.1 e F3.6.
