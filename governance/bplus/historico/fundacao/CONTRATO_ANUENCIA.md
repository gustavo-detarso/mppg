# CONTRATO DE ANUÊNCIA CIENTÍFICA — MODELO B+

**Regra BPLUS-HUM-001:** toda decisão científica assistida por IA precisa de anuência expressa do pesquisador antes de produzir efeitos científicos ou ser promovida a artefatos consolidados.

A IA pode sugerir categorização, inclusão, exclusão, interpretação, deduplicação ambígua, elegibilidade, extração interpretativa e síntese. Não pode aprovar as próprias sugestões, alterar uma decisão humana anterior, inserir associações temáticas definitivas ou tratar recusa/silêncio como consentimento.

A validação humana deve indicar: identidade autenticada; ação **APROVAR**, **EDITAR** ou **REJEITAR**; objeto científico; revisão/protocolo e evidência exatos; timestamp; justificativa para alterações ou recusas; e confirmação explícita `SIM`.

Estados de interface sugeridos:

- `PENDENTE_DE_ANUENCIA`: proposta gerada, mas sem efeito.
- `APROVADA_PELO_PESQUISADOR`: concordância com conteúdo exato.
- `EDITADA_PELO_PESQUISADOR`: conteúdo humano corrigido e justificado.
- `REJEITADA_PELO_PESQUISADOR`: proposta sem efeito científico.
- `INVALIDADA_POR_MUDANCA_DE_EVIDENCIA_OU_PROTOCOLO`: proposta desatualizada, sem aceitação automática.

O sistema deverá diferenciar aprovação de um **rótulo temático** de confirmação da **elegibilidade PCC** e de **inclusão final por texto integral**. O ato humano de classificar um artigo em um pilar não equivale automaticamente à sua inclusão definitiva em uma revisão independente.

O protótipo incluído verifica apenas regras em nível da aplicação e de esquema SQLite. Autenticação real, dupla revisão quando aplicável, permissões, assinatura e auditoria operacional seguem como requisitos não implementados.
