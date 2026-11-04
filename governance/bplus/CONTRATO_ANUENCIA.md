# Contrato de anuência científica do pesquisador — Modelo B+

**Regra:** nenhuma proposta científica assistida por IA produz efeitos definitivos sem anuência humana expressa, contextual e auditável.

## Eventos cobertos

- Elegibilidade na triagem PCC (população, conceito e contexto); inclusão e exclusão.
- Avaliação por texto integral e motivos de exclusão.
- Categorização e associação de publicações ou estudos a pilares.
- Alteração de critérios, de protocolo científico e da taxonomia de pesquisa.
- Deduplicação ambígua ou determinação de que múltiplas publicações descrevem o mesmo estudo.
- Extração interpretativa, transferência entre revisões, síntese científica e resultados finais.

## Estados

`PROPOSTA_IA` → `APROVADA_PELO_PESQUISADOR` / `EDITADA_PELO_PESQUISADOR` / `REJEITADA_PELO_PESQUISADOR` / `INVALIDADA_POR_MUDANCA_DE_EVIDENCIA_OU_PROTOCOLO`.

- `PROPOSTA_IA` é sempre **sem decisão humana**; rejeição não é exclusão científica.
- `APROVAR` aprova exclusivamente os dados apresentados na proposta, para revisão e protocolo específicos.
- `EDITAR` exige registrar os dados finais humanos e justificativa para a alteração.
- `REJEITAR` conserva a proposta como rejeitada, sem gerar vínculos científicos.
- Mudança de fonte, hash, protocolo, objeto ou versão invalida a proposta pendente; exige reavaliação, não aceitação silenciosa.
- A inação, Enter em branco ou ausência de resposta não constitui anuência.

## Registro obrigatório

Identificador único do objeto, tipo de ato, projeto e revisão, versão/hash do protocolo, evidência efetivamente examinada, hash da proposta, identidade autenticada do pesquisador, ação, dados aprovados/editados, justificativa quando aplicável, timestamp, hash do evento e referência ao evento anterior caso exista.

## Limites e proteção

- Decisão em uma revisão não se transfere automaticamente para outra.
- Classificar em pilar não significa incluir o artigo na revisão ou na síntese final.
- Uma proposta de IA não pode emitir outra proposta como aprovação, nem gerar identidades humanas fictícias.
- Confirmação local `SIM` usada nos protótipos não autentica a pessoa; na produção são exigidas credenciais, permissões e proteção contra replay/alterações de sessão.
- A história v32/v36 da primeira triagem é prova do processo realizado; não convertê-la artificialmente em eventos autenticados do B+.
- A aprovação científica é distinta de aceite do produto e das autorizações de materialização, staging, commit e publicação.

**Status:** regra de autoridade científica aprovada pelo pesquisador; sua aplicação integral ao software principal ainda depende de implementação, testes, revisão e homologação do resultado.
