# Relatório de confronto de autoridades — B+

**Data:** 2026-11-04.  
**Snapshot:** commit local e `origin/master` informados como `bb0999185b4f8155db7ff02acce5f68f0ef4e7a8`.  
**PM do software:** `governance/MPPG_PROMPT_MASTER_CANONICO.md`, v3.0; verificação SHA-256 **SUCESSO** no Debian, segundo log enviado.  
**Observação:** arquivos locais de dissertação e software encontram-se modificados ou não rastreados; não foram lidos nem alterados para este confronto. A versão da minuta lida no GitHub pode diferir da cópia local modificada.

## Autoridades confirmadas no commit indicado

| Tipo | Caminho | Git blob SHA (não é SHA-256) |
|---|---|---|
| Governança normativa do software | `governance/MPPG_PROMPT_MASTER_CANONICO.md` | `cc5cb8c9cec86038a71945a8a563895e0be828f1` |
| Protocolo científico preliminar | `dissertacao/01_projeto/protocolo_revisao/protocolo_revisao_escopo_governanca_riscos_pmf.org` | `829df4cf25e40c3e8cab7e10821bdb1442db079c` |
| Minuta ativa no Git | `dissertacao/01_projeto/minuta_ativa/conteudo.org` | `716e35ab1669c8d254a8ca497ecc1007cde39632` |

## Restrições do Prompt Master v3 aplicáveis

- § 3: nomes canônicos e sem sufixos de versão no código operacional.
- §§ 5–6: leitura e escrita separadas; autorizações de materialização, staging, commit e publicação não se confundem.
- §§ 6A–6H: frente, matriz de aplicabilidade, contrato de produto e aceitação humana.
- § 31: `FRONT_AUTHORITY_LEDGER` e cadeia de evidências.
- §§ 40–41 e 49–50: 17 testes sintéticos não equivalem à homologação do produto integrado.
- § 71: B+ é uma nova capacidade/frente, não reabertura automática das etapas históricas.

## Estado do repositório recebido no log

O `git status --short` mostrou alterações locais rastreadas em `dissertacao/01_projeto/minuta_ativa/conteudo.org`, `minuta.toml`, templates do Academic Pipeline, validador e relatório PRISMA, além de vários itens não rastreados. Essa situação exige **instalação aditiva e localizada**. Não usar `git reset`, `git clean`, `git checkout`, `git restore` ou staging amplo.

A pasta documental `governance/bplus/` não apareceu como alterada no log. Antes de materializar, um instalador deve conferir colisões, integridade do PM e a equivalência do HEAD com a referência remota rastreada.

## Conclusão

- O Modelo B+ é conceitualmente compatível com a governança de software v3 mediante criação de frente separada.
- Os documentos B+ presentes nesta pasta são complementares e não editam o PM canônico nem o protocolo científico.
- A divergência das formulações de pergunta/PCC permanece aberta; ver a nota científica.
- `USER_ACCEPTANCE` do produto B+ principal = pendente; staging, commit e push não foram efetuados por este pacote.
