# MPPG — Fundação do Modelo B+ (entrega 001)

**Não é uma atualização v36.15 nem deve ser extraído dentro de `f31_triagem_v32`.** É um pacote separado de especificação e prova de conceito.

## Conteúdo

- `ADITIVO_PM_BPLUS_PROPOSTA.md`: minuta de aditivo ao PM, ainda não incorporada à fonte canônica.
- `ESPECIFICACAO_TECNICA_BPLUS.md`: entidades, estados e estratégia de transição.
- `CONTRATO_ANUENCIA.md`: regras mandatórias de autoridade científica.
- `bplus_sandbox.py`: script isolado, sem chamadas externas; cria um SQLite apenas com comando explícito.
- `tests/test_bplus.py`: testes sintéticos; nenhum dado real.
- `SHA256SUMS`: hashes de integridade do pacote.

## Execução no Debian (opcional, em área isolada)

**Testar a prova de conceito (sem criar banco operacional):**

```bash
clear
cd "$HOME/Downloads/MPPG_BPLUS_FUNDACAO_001"
sha256sum -c SHA256SUMS
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -p 'test_*.py' -q
```

**Ler o esquema (somente leitura):**

```bash
clear
cd "$HOME/Downloads/MPPG_BPLUS_FUNDACAO_001"
python3 bplus_sandbox.py schema
```

**Criar uma base de demonstração NOVA fora da triagem (opcional):**

```bash
clear
cd "$HOME/Downloads/MPPG_BPLUS_FUNDACAO_001"
python3 bplus_sandbox.py init \
  --db "$HOME/Downloads/mppg_bplus_teste.sqlite3" \
  --confirmar-criacao
```

O comando recusa utilizar arquivo preexistente. **Não use caminho de bases ou pastas do MPPG principal** nesse teste.

**Inspecionar apenas contagens do histórico atual, sem importar (opcional):**

```bash
clear
cd "$HOME/Downloads/MPPG_BPLUS_FUNDACAO_001"
python3 bplus_sandbox.py preview-legado \
  --jsonl "$HOME/Documentos/mppg-resgates/f31_triagem_v32/RESULTADOS_TRIAGEM/decisoes_humanas_v32.jsonl"
```

## Estado e próximos gates

- Entrega local: aditivo proposto e protótipo separados.
- **Pendente:** localizar e conferir a versão canônica do Plano Mestre desta dissertação.
- **Pendente:** autenticação, modelos estudo/publicação, produtos, interface e integrador real.
- **Pendente:** homologação técnica local antes de qualquer integração operacional.
- O fluxo v36.14 de PCC e seu histórico de decisões **não foram alterados**.
