
### Redação seccional (M03-D3)

A etapa `redigir` recebe `--plano-redacao` com caminho relativo ao projeto. O JSON contém `versao: 1`, `corpus_digest` (SHA-256 canônico do corpus aprovado), `metadata` (todos os campos de `DocumentMetadata` explicitados), `usar_normas` (booleano) e `secoes`. Cada seção contém `id`, `titulo`, `tipo`, `meta_palavras`, `contexto` e `evidencias` (IDs selecionados do corpus aprovado). Quando normas são solicitadas, seus recortes aprovados são validados separadamente. O contexto e as evidências são delimitados por seção; as chaves de citação são os IDs das fontes correspondentes.

Execute primeiro sem `--executar` para validar e obter o digest do plano, sem rede ou gravação. A execução exige `--confirmar-sha256` com esse digest, `--responsavel`, política de orçamento no plano científico e `--autorizar-orcamento-sha256` com o hash da política. O documento canônico é gravado em `redacao/documento.json`. Cada seção usa checkpoint vinculado ao plano, corpus, configuração, prompt, modelo, política e esquema; uma chamada indeterminada bloqueia repetição até tratamento explícito. A revisão humana do texto e da adequação das citações continua necessária.

A prosa não é analisada por regras de atribuição natural: permanece pendente de auditoria semântica D5. A gramática positiva de prosa literal D3 reserva todos os delimitadores de citação e caracteres de controle ao motor; não enumera comandos ou anos; respostas recusadas não são publicadas e um checkpoint pendente requer investigação antes de repetir a chamada.

### M03-D3 — redação e estado da minuta

O plano aprovado seleciona evidências para cada seção. A resposta estruturada contém prosa e IDs de evidências em campos separados; IDs ausentes, externos à seção ou repetidos e qualquer caractere fora da gramática literal são recusados. As chaves de citação do modelo nativo são derivadas dos registros aprovados, sem aceitar metadados bibliográficos da resposta. O manifesto `redacao/manifesto_minuta.json` vincula documento, plano, corpus, normas, configuração, esquema e prompt; contém os registros aprovados usados para resolução e o hash de `referencias_aprovadas.bib`, produzido a partir desses registros para os renderizadores nativos. A identificação de minuta também acompanha o documento em diagnósticos. `documento.json` é uma minuta não auditada, não uma aprovação científica. A prosa natural permanece pendente de auditoria semântica D5, a rastreabilidade de D4 e o fechamento editorial de D6. D3 não oferece operação de promoção editorial. Renderizar uma minuta identificada como tal continua possível.

A execução exige autorização humana e política de orçamento; o diagnóstico é offline. Checkpoints completos são revalidados e reutilizados; falhas ambíguas bloqueiam repetição automática.

Autoria e localizadores: o BibTeX usa grupos protegidos para nomes institucionais, sem inferência pelo nome. A leitura DOCX canônica preserva o grupo interno e separa autores somente no nível externo; o DOCX genérico utiliza a mesma interpretação. A rota FGV ABNT continua usando o backend real BibLaTeX/Biber. O dispositivo confirmado pelo pesquisador é preservado no sufixo da citação estruturada individual e exibido imediatamente após a citação, também nas rotas DOCX genérica e FGV. O ano não é inventado: normas sem ano confirmado no contrato D2 permanecem sem data. A saída permanece minuta não auditada; conferir conformidade editorial específica no D6.

Compatibilidade do snapshot: o inventário fornecido informa `SEM_INDICIOS_NO_SNAPSHOT`. A busca por `B+`, `bmais` e `b_mais` nos arquivos Python de `academic_pipeline`, `app_bundle/scripts`, `app_bundle/tests` e `tests` não encontrou símbolos ou arquivos identificáveis de B+. Status: **NÃO AVALIÁVEL nesta árvore**, sem conclusão sobre outros nomes ou worktrees. A interface materializada de dissertação foi exercitada offline por `load_existing_document_json_impl` e `resolve_layout_spec` com documento sintético.

### Contrato de prosa literal — reparo direto D3

`PROSA_LITERAL_D3_V1` admite letras, marcas e algarismos decimais Unicode, espaço simples e pontuação textual explicitamente permitida. Valida também a forma NFKC, sem reescrever o texto original. Não admite parênteses, colchetes, chaves, barras, caracteres de controle, sintaxe TeX/Org/Markdown, links ou marcadores formais. Não depende de reconhecer nomes, datas, idiomas ou variantes de comandos de citação. Percentuais devem ser expressos por extenso; siglas, em frases separadas. Esta restrição vale somente para a prosa fornecida pela IA no D3, não para documentos canônicos anteriores, metadados aprovados, corpus, temas ou renderizadores compartilhados. Equações e notações estruturadas requerem suporte específico futuro; não usar texto livre como canal de comandos. Atribuições naturais sem marcação, mesmo indevidas, permanecem possíveis na minuta e exigem auditoria D5 e bloqueio D6. O manifesto conserva a associação real entre seção, ordem do parágrafo, hash do texto e IDs de evidências efetivamente retornados, sem substituir a rastreabilidade D4. A chave de checkpoint inclui a política de prosa; resultados de uma política diferente não são reutilizados silenciosamente. Não é certificação de veracidade semântica.

### Rastreabilidade estrutural da minuta (M03-D4)

Após `redigir`, execute a etapa `rastrear --plano-redacao CAMINHO --executar` no mesmo projeto e plano científico. Sem `--executar`, a etapa apenas verifica; não utiliza API. O relatório `redacao/rastreabilidade.json` conserva os artefatos D3 e identifica cada parágrafo por seção e ordem, com hash do texto, evidências e recortes, proveniência, categorias e páginas físicas e editoriais disponíveis. A paginação editorial ausente permanece desconhecida; o intervalo editorial da publicação não é tratado como página do trecho.

A verificação reconstrói cada parágrafo e suas citações a partir dos IDs autorizados, confere o checkpoint D3, o documento canônico, a bibliografia e as dependências. Alterações incompatíveis exigem nova execução apropriada, sem sobrescrever o relatório existente. O relatório comprova vínculos estruturais, não a correção semântica de afirmações ou a vigência jurídica. O campo opcional estruturado `natureza_afirmacao` distingue `HIPOTESE`, `INFERENCIA_AUTOR`, `ACHADO_EMPIRICO` e `NAO_DECLARADA`; é uma declaração da minuta, não uma classificação semanticamente validada. A página editorial confirmada do trecho é incluída na citação; a página física não é convertida em fólio editorial. A minuta e a auditoria semântica continuam pendentes, e o fechamento editorial permanece bloqueado. As citações estruturadas continuam no JSON canônico utilizado pelos renderizadores ORG existentes.

A natureza explicitamente declarada acompanha cada parágrafo do documento canônico como texto identificado e aparece na renderização ORG. Essa identificação registra a declaração, sem validar seu conteúdo; respostas antigas sem o campo permanecem legíveis.

A retomada reconhece também o prompt e o esquema originais de D3, anteriores à declaração de natureza. Um checkpoint completo é validado e reutilizado; um checkpoint pendente de qualquer dessas versões bloqueia nova chamada até tratamento explícito. Se uma execução parcial combinar seções dos dois contratos, o manifesto identifica o contrato de cada seção para que `rastrear` confira o checkpoint correspondente. Os artefatos existentes não são sobrescritos quando divergem.

### Auditoria semântica (implementação parcial M03-D5)

A etapa `auditar`, com `--plano-redacao`, requer a rastreabilidade D4 já gravada e validada. Sem `--executar`, apresenta o digest de entrada sem chamada ou gravação. A execução exige esse digest, responsável e autorização da política orçamentária. Os pacotes contêm o conteúdo canônico completo do parágrafo, inclusive citações estruturadas, a natureza declarada na matriz e os trechos literais e a identidade bibliográfica ou normativa aprovada das evidências vinculadas a cada parágrafo; o retorno é validado com IDs restritos a esse parágrafo. O checkpoint conserva a resposta bruta e uma resposta inválida também é registrada em `auditoria/rejeicoes`, sem repetição automática da chamada. Na retomada, uma única cerca Markdown envolvendo integralmente um JSON válido pode ser removida offline; a rejeição original e o registro da transformação, vinculados ao checkpoint, são preservados. Conteúdo adicional, chaves duplicadas e respostas estruturalmente inválidas não são corrigidos. O relatório sempre exige resolução humana: a validação estrutural não prova que o juízo semântico esteja correto.

A revisão seletiva é disponibilizada pela interface Python `scientific_semantic_audit.revise`: carregue o documento, matriz e relatório originais, construa alterações com ID, hash do texto anterior e texto proposto, e obtenha o digest com `prepare_revision`. O pesquisador aprova explicitamente esse digest e informa seu nome e o digest da política orçamentária ao chamar `revise`. A revisão preserva os originais e publica proposta, aprovação, JSON canônico, matriz, relatório, ORG e PDF em `auditoria/revisoes/<digest>`. Somente os parágrafos modificados são enviados para reauditoria; checkpoints e rejeições usam o orçamento e os mecanismos da auditoria. A compilação PDF requer as ferramentas e fontes locais do renderizador nativo. Uma falha pode ser retomada sem repetir uma resposta já preservada. A revisão mantém o fechamento editorial bloqueado e exige resolução humana; não representa homologação científica.

Para uma revisão posterior, use os três artefatos da revisão anterior em `prepare_revision` e informe seu digest em `revision_parent` ao chamar `revise`. A matriz revisada vincula o hash do novo documento; o relatório registra o hash do relatório anterior e o digest da revisão anterior, preservando a cadeia e seus artefatos.

A referência histórica `Auditoria_Semantica_48_v1.1` inspirou a preservação de respostas e reauditoria seletiva; seus dados e decisões não são aplicados a outros documentos.

O pacote de auditoria conserva os metadados disponíveis da classe e proveniência da evidência e, para normas, o recorte aprovado completo, inclusive dispositivo, situação declarada e data de referência. Campos ausentes não são inferidos. Antes de iniciar uma revisão, o SHA-256 dos bytes da bibliografia é confrontado com o manifesto e as dependências das matrizes original e selecionada; em revisões encadeadas, a cópia da revisão anterior também é conferida. Uma divergência bloqueia a revisão antes da publicação ou chamada ao modelo. A cópia é verificada novamente antes da renderização.

### Fechamento editorial (M03-D6 em implementação)

`scientific_closure.prepare` revalida as dependências D4 e a cobertura do relatório
D5, vinculando a proposta aos hashes do documento, rastreabilidade e auditoria.
O documento canônico e a matriz de rastreabilidade também acompanham a proposta,
preservando o texto, inclusive limitações científicas, e os vínculos de fontes
para a decisão humana. A alteração desses dados invalida o hash da proposta.
`validate_decision` exige decisão humana vinculada por hash e bloqueia achados;
esta validação é parcial e não promove a minuta. O relatório D5 é confrontado com os checkpoints originais, além da identidade das entradas. A operação adicional `fechar`, descrita abaixo, implementa verificações editoriais condicionadas. A referência histórica `.mppg_referencia/Fechamento_Artigo_Aprovado` é um exemplo,
não fonte de regras temáticas nem de aprovação visual.

`verificar_paginacao` lê as páginas do PDF efetivo e vincula a contagem ao
SHA-256 dos bytes examinados. O chamador deve fornecer o limite institucional
confirmado; PDF ilegível, vazio ou limite inválido impedem a verificação. Excesso
indica entrega não permitida e necessidade de DOCX complementar, sem modificar
fonte ou margens. Essa função isolada ainda não gera os artefatos nem implementa
a promoção ou a entrega editorial.

`renderizar_previa` revalida a proposta e a decisão e usa os renderizadores nativos offline em diretório novo, mantendo a identificação de minuta. Conta as páginas do PDF gerado e, quando excede o limite informado, gera DOCX complementar. O manifesto registra os hashes e tamanhos dos artefatos, a paginação e os hashes da proposta e decisão; o relatório de integridade permite verificar os bytes posteriormente. A reprodução do manifesto refere-se aos mesmos bytes, não garante que compilações PDF independentes sejam idênticas. É uma prévia, sem entrega ou promoção; essas verificações pertencem à operação `fechar`. O motor LaTeX pode ser informado pelo chamador.

### Candidato editorial offline D6

A interface Python `scientific_closure.fechar` recebe a proposta retornada por
`prepare` e uma decisão humana, com seu hash canônico e responsável. A decisão
contém `proposta_sha256`, `aprovado`, `pendencias`, `resolucoes`,
`declaracao_ia`, `acessos`, `prisma` e `revisao`. A revisão identifica por hash
os artefatos do documento e da auditoria e exige aprovação explícita. Cada
resolução identifica o parágrafo, o hash do achado e uma justificativa; fontes
não autorizadas e atribuições continuam bloqueadas para revisão e reauditoria.
A declaração de IA é estruturada como `{"etapas": [...], "supervisao_humana": true}`; a lista ordenada deve corresponder a `etapas_ia` da proposta. As etapas são confrontadas com o orçamento registrado e vinculadas à proposta; o texto de declaração é gerado a partir desses fatos, e a supervisão é declarada pelo responsável.
Para cada fonte com URL, `acessos` contém ID, data ISO, caminho relativo na
saída, e SHA-256 de um comprovante UTF-8 que contenha a URL e a data. O hash e o
conteúdo são conferidos. A data também deve coincidir com cada data de acesso registrada nos metadados bibliográficos e na proveniência normativa aprovada, quando presentes; essa verificação não autentica por si só o comprovante.
Para PRISMA aplicável, informe o caminho e SHA-256 do relatório nativo; a
validação nativa e a reconciliação das chaves são executadas offline. O campo `estudos_citados` identifica as chaves de estudos incluídos e citados, permitindo outras referências, inclusive normativas. Caso não
aplicável, é necessária justificativa humana.

O resultado é escrito em diretório novo: JSON canônico com declaração de IA,
ORG, PDF, bibliografia, decisão, manifesto e relatório de integridade. Excesso
no PDF bloqueia a entrega e também gera DOCX, sem alterar fonte ou margens. O
manifesto é reproduzível a partir dos mesmos bytes; não se pressupõe que duas
compilações produzam PDF idêntico. A decisão não é aprovação visual ou jurídica.
Para fechar uma revisão seletiva, informe `revisao_sha256` tanto a `prepare` quanto a `fechar`. A cadeia é reconstruída desde D4, conferindo aprovações, bibliografia, alterações e checkpoints de reauditoria; a versão original permanece preservada.

### Planejamento complementar no wizard (M04-A, em desenvolvimento)

A opção `--planejamento-cientifico` acrescenta perguntas ao wizard existente. O TOML gerado recebe os dados da pesquisa e o planejamento estruturado; `config_cientifica.toml` contém a configuração de pesquisa separada das tabelas editoriais, e `plano_cientifico.json` a referencia. Caminhos são relativos ao projeto; candidatos, manifesto, fontes e política podem estar pendentes no planejamento inicial. Quando disponíveis, são validados offline. Para consolidar, fontes obrigatórias declaradas precisam constar do manifesto e ter PDF local verificado pelo serviço de consolidação. O planejamento permanece não aprovado; não constitui plano de redação vinculado a corpus aprovado. A coleta e o diagnóstico do fluxo não chamam API.

A lista de fontes obrigatórias pode ser vazia e é preservada no TOML. Mesmo com arquivos pendentes, o wizard verifica a separação entre entradas, saída da execução e armazenamento orçamentário usando os mesmos invariantes do fluxo; caminhos incompatíveis são recusados antes de gerar o plano.

As buscas são gravadas em `busca_prisma.estrategias`, consumidas pelos adaptadores PRISMA; a quota deve identificar uma dessas estratégias. As seções incluem contexto e uma lista de evidências inicialmente vazia: o pesquisador deverá associar evidências autorizadas e o digest do corpus em um plano de redação posterior, sem antecipar aprovação. Os papéis declarados são intenção de pesquisa, não aprovação de evidências. A cópia científica não acompanha automaticamente edições posteriores do TOML principal; é necessário preservar a coerência das duas configurações. A geração pode deixar arquivos parciais em caso de erro de validação posterior, para diagnóstico.

O diagnóstico distingue pendências de entradas por etapa. A prontidão da pré-triagem exige recorte, critérios de inclusão e exclusão e candidatos não vazios na quantidade declarada; a consolidação exige manifesto local não vazio e fontes verificadas. A validação usa `prepare` da pré-triagem e `local_sources` da consolidação, sem chamada externa. Caminhos de entrada não podem coincidir com os artefatos gerados nem contê-los. Tipos e papéis registrados expressam intenção, não classificam automaticamente evidências nem aprovam fontes; fontes normativas seguem a cadeia normativa separada.

Na etapa `revisar-corpus`, o fluxo associa tipos e papéis planejados aos IDs da proposta e publica `corpus/orientacoes_planejamento.json` junto ao modelo nativo de decisões pendentes. Fontes acadêmicas obrigatórias precisam constar da proposta; isso não decide inclusão nem autoriza evidências. As seções permanecem sem evidências até a seleção explícita sobre corpus aprovado.

Para usar essas seções na redação, o arquivo passado em `--plano-redacao` pode conter `metadata`, `evidencias_por_secao` (mapa de ID da seção para lista de IDs selecionados) e `usar_normas` (booleano). A preparação revalida o corpus acadêmico e, quando solicitado, o normativo; verifica as fontes obrigatórias pertinentes e converte a seleção no plano nativo vinculado ao digest do corpus. Recortes normativos só podem ser selecionados com `usar_normas = true` e corpus normativo aprovado. O diagnóstico de redação apresenta o digest do plano convertido para confirmação humana; a seleção não aprova o plano nem autoriza uma chamada.

A busca bibliográfica pode ser iniciada por `academic_pipeline cientifico pesquisa --projeto PROJETO --config config_cientifica.toml --saida busca`. Sem `--executar`, o comando apresenta apenas um diagnóstico e não consulta provedores. Com `--executar`, o serviço nativo gera candidatos deduplicados, logs e relatório PRISMA em um diretório novo. Resultado zero permanece uma lista vazia, sem substituição por corpus local. A busca não aprova fontes nem obtém PDFs automaticamente. A pré-triagem por IA deve ser realizada pela etapa científica sujeita ao orçamento; sua ativação neste comando é recusada. Os candidatos gerados ainda devem ser vinculados explicitamente ao plano científico, após verificar a quantidade e os demais pré-requisitos.

O comando `cientifico fechamento --projeto PROJETO --plano PLANO --plano-redacao REDACAO` consulta a proposta editorial e seu hash. Para produzir a entrega, acrescente `--executar --decisao ARQUIVO --confirmar-sha256 HASH --responsavel NOME --saida DIRETORIO --limite-paginas N`; o hash é o digest canônico da decisão, e os caminhos são relativos ao projeto. A operação usa o fechamento nativo e exige suas decisões e comprovações. A consulta e a renderização não chamam IA.

O relatório inicial da busca registra triagem pendente e não é o relatório PRISMA canônico final exigido pelo fechamento. A reconciliação depende das decisões e dos resultados das etapas subsequentes. O teste integrado M04-B percorre a cadeia desde a pesquisa por CLI, com dados sintéticos e fronteiras HTTP e de modelo simuladas, até o fechamento nativo em dois domínios. A aprovação do marco depende da execução integral dos gates no ambiente de referência.

### Reconciliação PRISMA da pesquisa

A busca executada pela CLI registra no relatório inicial o SHA-256 dos candidatos deduplicados. `cientifico reconciliar-prisma --help` descreve a geração de um relatório canônico a partir desse relatório, dos candidatos e de um arquivo de decisões humanas. O arquivo de decisões contém `busca_sha256`, `candidatos_sha256` e `decisoes`; cada decisão informa `id_registro`, `decisao` e `justificativa`, e os incluídos também exigem `bib_key`. As decisões admitidas são `incluido`, `excluido_triagem`, `nao_recuperado` e `excluido_texto_completo`. Todos os candidatos devem receber uma decisão. A execução exige responsável, hash do arquivo de decisões e `--executar`; sem essa flag apenas valida e planeja. O relatório canônico registra os hashes de origem, mas sua geração não aprova corpus nem fechamento. O fechamento continua exigindo decisão própria, hash do relatório e reconciliação das chaves com as referências citadas.

O relatório reconciliado pela CLI registra caminhos relativos dos três insumos. No fechamento, o relatório é reconstruído dos insumos originais e comparado ao relatório apresentado; o arquivo de candidatos deve coincidir com o plano científico. A validação confronta a identidade do candidato, os metadados bibliográficos, o resultado da aquisição, o hash do PDF e as evidências autorizadas e citadas. Estados de exclusão na triagem, de texto não recuperado e de exclusão após texto completo não são intercambiáveis. Uma fonte local obrigatória não se torna estudo PRISMA apenas por integrar o corpus. A comparação bibliográfica é conservadora: divergências de título normalizado ou de DOI registrado bloqueiam o fechamento, requerendo resolução explícita na cadeia científica; não se faz correspondência aproximada automática. O contrato D6 dos relatórios canônicos manuais anteriores permanece disponível quando não se trata de um relatório identificado como originado na CLI.

IDs de provedores que não sejam chaves bibliográficas seguras são preservados na proveniência e recebem uma chave bibliográfica determinística derivada de SHA-256. IDs compatíveis mantêm as chaves anteriores. A validação detecta colisões; a matriz conserva o ID da fonte original. O teste integrado utiliza PDFs sintéticos válidos, chama os adaptadores nativos e simula apenas transporte e cliente de modelo (despacho de subprocessos Python aos respectivos pontos de entrada no próprio processo de teste, mantendo a extração de PDF nativa). A última asserção continua exigindo PDF e manifesto reais; não é substituída por um renderizador simulado.

Os registros de buscas novas carregam um marcador de origem que permanece em cópias e arquivos renomeados. Para buscas anteriores sem esse marcador, o fechamento também identifica relatórios iniciais presentes no projeto pelo hash dos candidatos. Quando a origem é identificada, um relatório sem os vínculos de reconciliação é recusado; relatórios manuais anteriores continuam admitidos. Preserve os artefatos da pesquisa: sem marcador e sem relatório inicial, a origem histórica não pode ser inferida com segurança.

### TUI científica (M04-C)

A central operacional oferece **Fluxo científico** no menu principal. A interface encaminha as operações ao mesmo ponto de entrada `academic_pipeline.cli` usado pelo CLI; a validação de dependências, hashes, orçamento, checkpoints e retomada continua nos serviços científicos nativos. O projeto e o plano informados são reutilizados durante a navegação e não constituem uma aprovação. O resultado e os erros do CLI e de seus adaptadores são apresentados na tela, inclusive a saída dos processos filhos.

Para usar: selecione a opção científica, informe o diretório de projeto e o plano JSON relativo a ele e escolha uma etapa. Informe no campo de opções os argumentos daquela etapa, conforme `python -m academic_pipeline cientifico --help` e a ajuda específica de `pesquisa`, `reconciliar-prisma` ou `fechamento`. Escolha diagnóstico para consultar estado, balanço, dependências e estimativas, ou escolha executar e confirme explicitamente. A confirmação da TUI não substitui os hashes de orçamento, corpus, decisões ou fechamento exigidos pelo CLI; forneça os argumentos e o responsável quando necessários. Cancelar retorna ao menu sem executar. Para retomar, selecione a mesma etapa e seus mesmos parâmetros: o serviço nativo verifica os checkpoints e bloqueia repetição indeterminada.

A lista inclui revisão e aprovação do corpus, normas opcionais, redação, rastreabilidade, auditoria, pesquisa e fechamento/renderização. A pesquisa requer `--config` e `--saida`; o fechamento requer `--plano-redacao` e, para executar, decisão, hash, responsável, saída e limite de páginas. Consulte os diagnósticos e revise os arquivos de decisão antes de confirmar. Não há autorização automática para chamadas externas ou despesas. O estado de B+ continua **NÃO AVALIÁVEL nesta árvore**, conforme inventário acima; os perfis existentes permanecem acessíveis.
