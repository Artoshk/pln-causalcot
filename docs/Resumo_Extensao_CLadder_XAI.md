# Resumo comentado — Toward Explanations for Causal Reasoning in LLMs: Extending CLadder with Robust Graph-Extraction Evaluation

**Autores:** Luan Carvalho, Ricardo Carubbi, Tulio Ribeiro e Vladia Pinheiro, Universidade de Fortaleza — UNIFOR.  
**Fonte principal:** [Artigo_PLN___XAI-2.pdf](Artigo_PLN___XAI-2.pdf), 21 páginas. A primeira página não informa um ano de publicação.  
**Material local examinado:** [cladder_900.zip](cladder_900.zip), incluindo seu prompt de acompanhamento, e [Data_set_Cladder.xlsx](Data_set_Cladder.xlsx).  
**Base conceitual e benchmark original:** [resumo do artigo CLADDER](Resumo_CLadder.md).

As referências de páginas apontam para o PDF local. As observações sobre os dados e as contas derivadas das tabelas são identificadas separadamente dos resultados publicados. Não foram executados novos experimentos com LLMs.

## 1. Qual é a proposta

O artigo pergunta se uma resposta causal correta é acompanhada de uma representação estrutural correta do problema. Sua motivação é que **acertar “Yes” ou “No” não basta para demonstrar raciocínio causal confiável**.

O CLADDER original já avalia etapas intermediárias, mas seus resultados agregados não mostram diretamente o que acontece em cada questão. A extensão propõe cruzar duas informações por exemplo: a qualidade do grafo produzido e a correção da resposta final.

Para isso, o trabalho combina:

1. **Mapeamento canônico das variáveis:** alinhar nomes da narrativa a `X`, `Y` e `Vn`.
2. **Métricas estruturais:** SHD e SID para comparar o grafo produzido com a referência.
3. **Matriz Grafo × Resposta:** registrar acertos e erros conjuntos.
4. **Ablação do nível explícito:** comparar prompts que fornecem orientação sobre o nível causal com prompts em que essa informação fica implícita.

O estudo usa Gemma3 27B e Qwen3-14B, chamado de Qwen14B no restante do artigo. A contribuição pretendida é uma extensão do protocolo de avaliação, e não uma comparação abrangente de todas as famílias de modelos. [Resumo; Seções 1, 3 e 4, pp. 1–12.]

## 2. Conceitos centrais

### 2.1. Extração de estrutura e inferência são etapas diferentes

Considere um cenário em que uma variável `Z` influencia o tratamento `X` e o desfecho `Y`, e `X` também influencia `Y`:

```mermaid
flowchart LR
    Z["Z: causa comum"] --> X["X: tratamento"]
    Z --> Y["Y: desfecho"]
    X --> Y
```

**Extrair o grafo** é recuperar as três relações a partir do texto. **Fazer inferência causal** é escolher e aplicar uma operação adequada à pergunta. Para o efeito de intervir em `X`, isso pode exigir:

$$
P(Y=1\mid do(X=x))=\sum_z P(Y=1\mid X=x,Z=z)P(Z=z).
$$

Um modelo pode recuperar as três setas e ainda assim usar a fórmula errada, extrair números incorretos ou errar a resposta. Também pode omitir uma seta e acertar o rótulo final. O artigo quer tornar visíveis essas situações.

### 2.2. Os três níveis causais

| Nível | Operação | Exemplo formal |
|---|---|---|
| Associação | Observar e condicionar. | `P(Y | X)` |
| Intervenção | Fixar uma variável por ação externa. | `P(Y | do(X))` |
| Contrafactual | Avaliar uma ação alternativa a partir de evidência factual. | `P(Y_x | e)` |

O operador `do(X=x)` substitui o mecanismo de `X`, removendo suas setas de entrada. Um contrafactual acrescenta a informação sobre o caso ou grupo factual, que precisa ser preservada ao avaliar a alternativa.

Um **DAG** representa a estrutura causal; um **SCM** acrescenta mecanismos de geração e fatores externos. A descrição do artigo aproxima SCMs probabilísticos de tabelas condicionais. Para interpretar isso com rigor, é preciso lembrar que tabelas condicionais e um DAG não fixam, em geral, todos os contrafactuais sem hipóteses adicionais. [Seção 3.1, p. 5; fundamentos no artigo original.]

### 2.3. Fidelidade estrutural e explicabilidade

O grafo é um artefato intermediário inspecionável: permite verificar se o modelo representou as relações declaradas no enunciado. Essa é uma contribuição para a explicabilidade da resposta.

Entretanto, observar um grafo na saída não revela diretamente o processo interno que gerou a resposta. Uma explicação correta pode ter sido produzida sem orientar o resultado, e uma explicação incorreta pode não descrever todo o cálculo utilizado. A avaliação mede **consistência entre artefatos externos**, oferecendo evidências sobre a resposta; não observa diretamente o mecanismo interno do LLM.

## 3. Como são os grafos usados

O trabalho reutiliza as estruturas pequenas do CLADDER: DAGs com variáveis binárias, normalmente três ou quatro nós. As relações já estão expressas na narrativa; o modelo precisa recuperá-las. Não é uma descoberta causal a partir de uma tabela de observações desconhecidas.

`X` designa o tratamento ou exposição, `Y` o resultado, e `V1`, `V2`, `V3` identificam outras variáveis. As arestas não carregam, por si, os efeitos numéricos; as probabilidades fornecidas no problema permitem os cálculos.

O ZIP local contém estas dez configurações:

| `graph_id` | Estrutura canônica no ZIP | Papel estrutural |
|---|---|---|
| `confounding` | `V1->X, V1->Y, X->Y` | Causa comum e efeito direto. |
| `mediation` | `X->V2, X->Y, V2->Y` | Efeito direto e mediado. |
| `chain` | `X->V2, V2->Y` | Efeito inteiramente mediado. |
| `collision` | `X->V3, Y->V3` | Colisor em um terceiro nó. |
| `fork` | `X->Y, V2->Y` | Duas causas do desfecho; nome específico do dataset. |
| `diamond` | `X->V3, X->V2, V2->Y, V3->Y` | Duas rotas de mediação. |
| `diamondcut` | `V1->V3, V1->X, X->Y, V3->Y` | Caminho não causal e efeito direto. |
| `IV` | `V1->X, V2->X, V1->Y, X->Y` | Instrumento e confundimento não observado. |
| `arrowhead` | `X->V3, V2->V3, X->Y, V2->Y, V3->Y` | Combinação de mediação, colisor e efeitos diretos. |
| `frontdoor` | `V1->X, X->V3, V1->Y, V3->Y` | Mediação com confundimento não observado. |

Não se deve atribuir automaticamente um papel fixo a cada sufixo. No `IV`, `V2` é instrumento; no `frontdoor`, `V3` é mediador; no `arrowhead`, `V3` é mediador no caminho `X->V3->Y` e colisor no caminho `X->V3<-V2`. Essa característica tem implicações para o Rulebook discutido a seguir.

## 4. O problema do alinhamento de nós

### 4.1. Por que os nomes importam para a avaliação

Imagine que a referência use:

```text
V1 -> X
V1 -> Y
X  -> Y
```

e a saída do modelo use:

```text
gender -> treatment
gender -> recovery
treatment -> recovery
```

As relações podem estar corretas, mas as matrizes de adjacência só podem ser comparadas depois que se souber qual nome corresponde a qual variável. Uma comparação literal poderia transformar uma diferença de nomenclatura em um aparente erro de estrutura.

É necessário fixar também a ordem dos nós na matriz. Se a ordem for `[X, Y, V1]`, com linha representando a origem e coluna representando o destino, a matriz da referência será:

```text
        X  Y  V1
X       0  1   0
Y       0  0   0
V1      1  1   0
```

Comparar matrizes com ordens distintas também produziria erros artificiais.

### 4.2. O Mapping Rulebook

O artigo propõe colocar regras antes da narrativa para orientar o alinhamento. O modelo deve usar exatamente as variáveis descritas, sem inventar nós, e estabelecer uma correspondência de um para um com os rótulos canônicos.

Na Figura 5, as regras descrevem:

- `X`: tratamento ou exposição.
- `Y`: resultado final.
- `V1`: confundidor.
- `V2`: mediador.
- `V3`: colisor.

Uma saída pretendida teria a forma:

```text
Mapping: X=treatment; Y=recovery; V1=gender
V1 -> X, V1 -> Y, X -> Y
```

O pós-processador lê a linha de mapeamento e usa suas definições para converter eventuais nomes semânticos nas arestas para os rótulos canônicos. A proposta substitui buscas aproximadas de palavras por uma tradução declarada no próprio exemplo. [Seções 4.1–4.2, pp. 8–10.]

### 4.3. Duas diferenças importantes no material local

**Primeira diferença: no template local, o mapeamento é fornecido.** O arquivo `prompt_mapeamento.txt` do ZIP afirma que o mapeamento específico é extraído dos metadados e inserido no Step 1. Seu template pede:

```text
Use the canonical mapping provided here: {mapping_details}.
Start by writing it exactly as `Mapping: ...`
```

Portanto, esse material descreve um protocolo em que o modelo **recebe a correspondência entre nomes e rótulos**. O PDF, em diversas passagens, descreve essa correspondência como algo que o modelo identifica e declara. Os procedimentos avaliam habilidades diferentes: fornecer o alinhamento elimina parte da tarefa linguística. Isso não entrega diretamente a lista de arestas, mas acrescenta informação de referência à entrada.

**Segunda diferença: os papéis fixos do Rulebook não cobrem todos os rótulos reais.** O ZIP mantém `V2` como instrumento no IV e `V3` como mediador no frontdoor. Se o modelo obedecesse literalmente à regra “V3 somente para colisor”, entraria em conflito com o mapeamento fornecido em certos exemplos.

Uma descrição reproduzível do protocolo precisa esclarecer que rótulos de referência prevalecem e como esses casos são tratados. A normalização torna a comparação determinística depois de definido o alinhamento; ela não garante, por si, que o alinhamento semântico esteja correto.

## 5. Como funciona o experimento

```mermaid
flowchart TD
    A["Item CLadder: cenário, informações e pergunta"] --> B["Compor prompt com Rulebook e condição causal"]
    B --> C["LLM produz mapeamento, grafo, raciocínio e resposta"]
    C --> D["Interpretar mapeamento e normalizar arestas"]
    D --> E["Comparar estrutura com referência: SHD e SID"]
    C --> F["Comparar resposta com gabarito"]
    E --> G["Cruzar grafo e resposta por questão"]
    F --> G
```

### 5.1. Modelos e amostra

| Componente | Configuração descrita no PDF |
|---|---|
| Modelos | Gemma3 27B e Qwen3-14B |
| Checkpoints | GGUF, quantização Q4_K_M |
| Execução | LM Studio, em uma NVIDIA A100 |
| Amostra | 900 questões fixas |
| Distribuição por nível | 300 de associação, 300 de intervenção, 300 contrafactuais |
| Condições | Rung-Explicit e Rung-Implicit |
| Avaliação | Acurácia, métricas de grafo e matriz Grafo × Resposta |

A quantização é parte da configuração experimental e deve ser considerada ao comparar os resultados com outros checkpoints. Os números do GPT-4 no CLADDER original são usados como contexto, sem constituir uma comparação controlada com os mesmos dados e condições. [Seção 3.2, p. 7.]

### 5.2. Rung-Explicit e Rung-Implicit

Na condição **Rung-Implicit**, retira-se a etapa que exige classificar explicitamente o tipo de consulta. O modelo continua tendo de extrair a estrutura e resolver a questão, mas deve deduzir a operação apropriada pelo contexto.

Na descrição detalhada da condição **Rung-Explicit**, o cabeçalho fornece o nível correto a partir dos metadados, e o Step 2 pede que o modelo aplique essa informação. A Figura 6 diz explicitamente que a identificação do nível deve ser dispensada.

Há uma ambiguidade no PDF: outras passagens chamam o baseline de CausalCoT padrão com classificação explícita. **Pedir que o modelo classifique e fornecer a classe correta são intervenções diferentes.** Além disso, fornecer um dos três níveis não equivale necessariamente a fornecer um dos dez tipos específicos de consulta do prompt original.

O resultado deve ser interpretado com essa diferença em mente. A orientação pode facilitar a escolha do método, mas não constitui um limite superior matemático de desempenho: mais instruções não garantem melhoria em toda execução. [Seção 4.3 e Figura 6, pp. 10–11.]

## 6. As métricas: o que medem e o que não medem

### 6.1. Precisão, revocação e F1 de arestas

Após alinhar os nós, considere as arestas corretas como verdadeiros positivos, as inventadas como falsos positivos e as omitidas como falsos negativos:

$$
Precisão=\frac{TP}{TP+FP},\qquad
Revocação=\frac{TP}{TP+FN},\qquad
F1=\frac{2PR}{P+R}.
$$

Um F1 alto não significa que todos os grafos estejam exatamente corretos. É possível acertar quase todas as arestas e ainda cometer um erro em muitos exemplos.

### 6.2. SHD — Structural Hamming Distance

A SHD conta alterações necessárias para fazer o grafo previsto coincidir com a referência: adicionar, remover ou inverter arestas. Pela descrição do artigo, cada uma dessas operações conta como uma edição.

```text
Referência: V1->X, V1->Y, X->Y
Previsão:  V1->X,         X->Y

Falta a aresta V1->Y: SHD = 1.
```

`SHD=0` indica igualdade estrutural com os mesmos nós. Quanto menor, melhor. É necessário documentar a convenção usada: uma diferença elemento a elemento de matrizes pode contar uma inversão como duas alterações, enquanto a convenção de edição a conta como uma.

### 6.3. SID — Structural Intervention Distance

A SID verifica, para pares ordenados de variáveis, se o grafo estimado permite inferir corretamente distribuições de intervenção segundo o critério de ajuste por pais. Conta os pares em que a inferência pode falhar em relação ao grafo verdadeiro. Assim, erros com a mesma SHD podem ter consequências causais diferentes. A definição original considera distribuições compatíveis com o grafo verdadeiro, não apenas os números de uma questão. [Peters e Bühlmann, definição da SID](https://www.stat.ethz.ch/Manuscripts/buhlmann/SID-final.pdf).

É importante distinguir a definição formal da descrição mais ampla de “validade semântica” usada no PDF. A SID não mede diretamente compreensão interna, erro numérico do efeito ou validade de todos os contrafactuais. Ela avalia uma propriedade interventional da estrutura.

Na SID padrão, `SID(G,H)` pode diferir de `SID(H,G)`, e **SID zero não implica que os grafos sejam idênticos**. Seu intervalo para `p` nós é de `0` a `p(p−1)`: até 6 para três nós e 12 para quatro. A ordem entre grafo verdadeiro e estimado precisa ser preservada. [Documentação oficial do pacote SID](https://search.r-project.org/CRAN/refmans/SID/html/structIntervDist.html).

Isso esclarece por que SHD e SID são complementares. A igualdade exata é certificada pela SHD zero, sob o alinhamento fixado; SID zero sozinho admite diferenças estruturais.

### 6.4. Acurácia e Grafo × Resposta

A acurácia compara o rótulo final com `answer`. A matriz conjunta considera quatro situações:

| Grafo | Resposta | Interpretação possível |
|---|---|---|
| Correto | Correta | Os dois artefatos estão corretos; resultado compatível com raciocínio adequado. |
| Correto | Incorreta | Há falha após a extração, como identificação, uso de dados, cálculo ou leitura da pergunta. |
| Incorreto | Correta | Há dissociação; pode haver atalho, coincidência, erro estrutural irrelevante à consulta ou outra forma de resolução. |
| Incorreto | Incorreta | Os dois artefatos falharam; a matriz não determina sozinha a origem do erro. |

O artigo associa o terceiro quadrante a “acertar pelas razões erradas”. Essa é uma hipótese plausível, mas **a contagem isolada não prova o mecanismo do acerto**. Por exemplo, uma questão marginal pode ser resolvida pela lei da probabilidade total usando dados fornecidos, mesmo que uma aresta em outra parte do grafo tenha sido escrita incorretamente.

Da mesma forma, grafo correto e resposta correta não demonstram que o grafo foi efetivamente usado. Testar essa dependência exige intervenções controladas no grafo ou uma resolução explicitamente condicionada a ele. [Seções 4.4, 5.1 e 6.]

## 7. Resultados publicados

### 7.1. Acurácia por nível e distâncias estruturais

A tabela abaixo transcreve os valores centrais da **Tabela 2 do PDF**. Ela preserva os nomes das condições usados nessa tabela; há divergências com as figuras, detalhadas na seção 9.

| Modelo | Condição | Associação | Intervenção | Contrafactual | F1 de grafo | SHD média | SID média |
|---|---|---:|---:|---:|---:|---:|---:|
| Gemma3 27B | Explicit / Baseline | 86% | 65% | 72% | 0,96 | 0,31 | 0,31 |
| Gemma3 27B | Implicit | 87% | 64% | 70% | 0,97 | 0,26 | 0,26 |
| Qwen14B | Explicit / Baseline | 90% | 83% | 68% | 0,94 | 0,39 | 0,40 |
| Qwen14B | Implicit | 87% | 78% | 75% | 0,96 | 0,37 | 0,36 |

Os intervalos de confiança de 95% publicados para as acurácias são:

| Modelo e condição | Associação | Intervenção | Contrafactual |
|---|---|---|---|
| Gemma Explicit | [82%, 90%] | [60%, 70%] | [67%, 77%] |
| Gemma Implicit | [83%, 91%] | [59%, 69%] | [65%, 75%] |
| Qwen Explicit | [87%, 93%] | [79%, 87%] | [63%, 73%] |
| Qwen Implicit | [83%, 91%] | [73%, 83%] | [70%, 80%] |

O artigo calcula esses intervalos pela aproximação normal de uma proporção binomial. Eles representam a incerteza amostral sobre os itens avaliados, não a variabilidade entre várias execuções do mesmo modelo.

Pelos valores da Tabela 2, Gemma apresenta menores distâncias estruturais, enquanto Qwen tem maior acurácia geral. As mudanças por nível não são uniformes: no Qwen, por exemplo, a acurácia contrafactual sobe de 68% para 75% na condição implícita, enquanto cai nos outros níveis. Intervalos marginais não substituem um teste pareado para comparar as condições nos mesmos itens. [Tabela 2 e Seções 5.2–5.3, pp. 14–17.]

### 7.2. Matriz Grafo × Resposta

Transcrição das contagens da **Tabela 1**:

| Modelo | Condição | Grafo certo / resposta certa | Grafo certo / resposta errada | Grafo errado / resposta certa | Ambos errados |
|---|---|---:|---:|---:|---:|
| Gemma3 27B | Explicit / Baseline | 513 | 165 | 156 | 66 |
| Gemma3 27B | Implicit | 558 | 198 | 104 | 40 |
| Qwen14B | Explicit / Baseline | 524 | 110 | 200 | 66 |
| Qwen14B | Implicit | 590 | 143 | 132 | 35 |

Cada linha soma 900 questões. Os casos com grafo errado e resposta certa correspondem, respectivamente, a **17,33%, 11,56%, 22,22% e 14,67%** de cada conjunto de 900 respostas. A descrição textual do PDF trunca alguns desses percentuais; aqui eles foram recalculados das contagens.

Os casos de grafo correto com resposta errada também são numerosos: 165, 198, 110 e 143. Eles mostram que recuperar a estrutura não basta para garantir a resolução.

### 7.3. Quanto o grafo correto está associado ao acerto?

As taxas condicionais abaixo foram **calculadas neste resumo a partir da Tabela 1**. Não são novos experimentos nem valores transcritos de outra tabela:

$$
P(A_c\mid G_c)=\frac{\text{grafo certo e resposta certa}}{\text{total de grafos certos}}.
$$

| Modelo e condição | Acurácia total | Grafos classificados como corretos | Acurácia com grafo certo | Acurácia com grafo errado |
|---|---:|---:|---:|---:|
| Gemma Explicit | 74,33% | 75,33% | 75,66% | 70,27% |
| Gemma Implicit | 73,56% | 84,00% | 73,81% | 72,22% |
| Qwen Explicit | 80,44% | 70,44% | 82,65% | 75,19% |
| Qwen Implicit | 80,22% | 81,44% | 80,49% | 79,04% |

Existe uma associação positiva em todas as linhas, mas a diferença é de aproximadamente **1,4 a 7,5 pontos percentuais**, sendo pequena nas condições implícitas. Isso recomenda cuidado com expressões do artigo como “forte preditor” ou “aumento substancial”. As contagens evidenciam dissociação; a magnitude e a significância da associação exigem uma análise própria.

Outra conclusão importante: a melhora na proporção de grafos corretos, segundo a Tabela 1, não se traduz em melhora da acurácia total. Tampouco é correto afirmar que um grafo inteiramente correto seja necessário para acertar o rótulo: o próprio terceiro quadrante contém contraexemplos. [Tabela 1, p. 13.]

## 8. O que o conjunto local permite examinar

### 8.1. Campos de entrada e de referência

O ZIP tem JSON e CSV com os mesmos 900 registros. Seus principais campos são:

| Campo | Função |
|---|---|
| `background` | Relações causais descritas no cenário. |
| `given_info` | Probabilidades ou informações para resolver a questão. |
| `question` | Pergunta a responder. |
| `canonical_mapping` | Correspondência entre rótulos e entidades da narrativa. |
| `mapping_details` | Texto de mapeamento para o template local do Step 1. |
| `gold_graph` | Lista de arestas de referência. |
| `answer` | Gabarito binário. |
| `reasoning` | Explicação de referência, quando disponível. |
| `meta` | Nível, tipo de consulta, estrutura, valores numéricos e outros metadados. |

`background`, `given_info` e `question` compõem o problema. O template local também usa `mapping_details`, e a condição explícita usa o nível de referência. `answer`, `gold_graph` e a explicação são referências de avaliação, não conteúdo para entregar ao modelo ao medir sua resolução.

### 8.2. Distribuição efetivamente encontrada

| Nível | Tipos presentes no ZIP | Total |
|---|---|---:|
| Associação | 153 marginais, 132 condicionais, 15 *explaining away*. | 300 |
| Intervenção | 155 conjuntos de ajuste, 131 ATE, 14 viés de colisor. | 300 |
| Contrafactual | 139 ATT/ETT, 99 NIE, 62 NDE. | 300 |

Há 438 respostas `yes` e 462 `no`. Todos os registros têm `gold_graph` e mapeamento; 745 têm `reasoning`, e os 155 sem explicação são todos de `backadj`.

A documentação do ZIP informa que o recorte usa as primeiras 300 questões de cada nível na ordem da fonte. Essa escolha não equivale a uma amostra aleatória representativa de todas as famílias. Em particular, **não há consultas `det-counterfactual` no ZIP**, embora existam na planilha completa. Logo, os resultados do nível 3 desse recorte dizem respeito a ATT/ETT e efeitos naturais.

### 8.3. Um exemplo ajuda a separar as etapas

No item **57 do ZIP**:

```text
Mapping: X=husband; Y=alarm clock; V2=wife
Grafo: X->V2, X->Y, V2->Y
```

O texto informa probabilidades de o alarme tocar de 41% sem a ação do marido e 47% com ela. A pergunta é se a ação **diminui** essa chance.

Nesse grafo não há causa comum de `X` e `Y`: o efeito total pode ser obtido pela diferença entre as probabilidades fornecidas. O resultado aproximado é `0,47 - 0,41 = 0,06`, positivo. Como a pergunta diz “diminui?”, a resposta é **“no”**.

Esse exemplo exige consistência em quatro pontos: mapear as entidades, preservar a estrutura, identificar o efeito total e converter o sinal para a polaridade da pergunta. Acertar apenas o grafo não resolve os outros três.

### 8.4. O que não é possível reproduzir com esses arquivos

O ZIP reúne os itens e as referências. **Ele não contém as saídas individuais de Gemma e Qwen, nem os resultados por item de SHD e SID.** Portanto, permite inspecionar a entrada e os gabaritos, mas não recalcular as métricas dos modelos ou resolver as divergências das figuras.

A planilha contém 10.112 questões e corresponde às contagens da v1.5 do artigo original. Ela não é uma tabela direta de origem dos 900 IDs: só 287 IDs coincidem, com divergências também de conteúdo. Para cruzar os arquivos seria necessária uma correspondência validada; igualdade numérica de IDs não basta.

Foram encontrados erros em linhas textuais de `reasoning`, descritos no [resumo do CLADDER](Resumo_CLadder.md). Eles não demonstram que todos os rótulos estejam errados, mas impedem tratar toda explicação de referência como uma demonstração matemática já validada.

## 9. Pontos de atenção na leitura dos resultados

### 9.1. Tabelas e figuras parecem trocar os nomes das condições

Este é um problema observável no PDF, confirmado pela inspeção das figuras:

- **Tabela 2 × Figura 10:** para Qwen, a tabela atribui 90% / 83% / 68% ao baseline explícito. A Figura 10 mostra aproximadamente esses valores nas barras identificadas como **Implicit**. As barras identificadas como **Explicit** apresentam a outra sequência da tabela.
- **Tabela 1 × Figura 9:** a Tabela 1 registra `524 + 110 = 634` grafos corretos no baseline explícito e `590 + 143 = 733` no implícito. Somando os gráficos de SHD zero da Figura 9, obtêm-se **634 nas barras Implicit** e **733 nas barras Explicit**.
- **Gemma:** a Figura 7 soma 678 grafos com SHD zero nas barras Implicit, enquanto a Tabela 1 atribui 678 grafos corretos ao baseline explícito. As barras Explicit somam 754, próximas, mas não iguais, aos 756 grafos corretos atribuídos à condição implícita na tabela.

Essas diferenças são compatíveis com uma troca de legendas ou de associação entre condições, mas os arquivos disponíveis não permitem decidir qual apresentação é correta. Por isso, este resumo preserva os números das tabelas e **não apresenta a vantagem de uma condição sobre a outra como resultado resolvido**.

### 9.2. Falta explicitar a definição operacional de “grafo correto”

O texto usa SHD e SID e discute o caso de distâncias zero. Para reproduzir exatamente a matriz Grafo × Resposta, é preciso informar se “grafo correto” significa igualdade de arestas, SHD zero, combinação de métricas ou outro critério.

Também é necessário especificar como são tratados mapeamentos ausentes, nós extras, saídas não interpretáveis e ciclos. A SID padrão exige uma estrutura válida; um parser determinístico não torna automaticamente todo grafo gerado admissível.

Os cenários IV e frontdoor ainda incluem variáveis não observadas. Para interpretar a SID, o protocolo deve deixar claro se avalia o DAG completo incluindo esses nós e como distingue essa avaliação estrutural da identificação possível a partir das variáveis efetivamente observadas.

### 9.3. A matriz não identifica sozinha a causa de cada erro

Um grafo correto com uma resposta errada delimita uma falha após a representação estrutural, mas não separa erro de identificação, de leitura de probabilidades, de cálculo ou de interpretação da pergunta. O próprio artigo reconhece essa limitação.

De forma simétrica, um grafo incorreto com resposta correta não prova necessariamente uso de correlações espúrias. Para sustentar uma explicação sobre o mecanismo, seria útil testar se mudanças controladas em uma aresta relevante produzem as mudanças esperadas nas respostas.

### 9.4. Escopo da conclusão sobre o nível explícito

As diferenças de acurácia são relativamente pequenas no agregado, mas dependem do modelo e do nível. A conclusão de que a identificação do nível não é o gargalo principal é uma **interpretação dos autores**, limitada a esses dois modelos, a esse recorte e às condições descritas.

A ambiguidade do prompt, a seleção não aleatória, a cobertura parcial do nível contrafactual e a troca aparente de legendas limitam uma conclusão mais forte. Os intervalos publicados também não medem variação entre execuções.

## 10. Como este artigo se relaciona com o CLADDER original

| Aspecto | Artigo original | Extensão analisada |
|---|---|---|
| Pergunta principal | O LLM resolve inferência causal formal em linguagem natural? | A resposta correta acompanha uma estrutura correta na mesma questão? |
| Base de dados | Benchmark procedural com 10.112 itens na avaliação principal. | Recorte fixo de 900 itens, equilibrado por nível. |
| Modelos | Oito modelos históricos, incluindo GPT-4. | Gemma3 27B e Qwen3-14B quantizados. |
| Grafos | Extração avaliada por métricas intermediárias. | Normalização dos nós e avaliação com SHD/SID. |
| Diagnóstico | Desempenho por etapa e por tipo de questão. | Cruzamento Grafo × Resposta. |
| Prompt | Seis etapas do CausalCoT e resposta final. | Rulebook e condições explícita/implícita. |
| Limite central | Métricas agregadas não demonstram dependência entre grafo e resposta por exemplo. | Consistência externa ainda não demonstra o uso interno do grafo. |

A contribuição mais útil da extensão é transformar uma única acurácia em um diagnóstico mais informativo: **representar o problema e resolvê-lo precisam ser avaliados conjuntamente**. Os resultados publicados sustentam a existência de desacordos entre essas etapas. Atribuir cada desacordo a um mecanismo específico, ou decidir qual condição de prompting é superior, requer evidências e esclarecimentos adicionais.

## 11. Mapa de leitura do PDF

| Tema | Onde localizar |
|---|---|
| Motivação e contribuições | Resumo e Introdução, pp. 1–3 |
| Relação com trabalhos anteriores | Seção 2, pp. 3–4 |
| Benchmark e formulação do problema | Seção 3, pp. 4–8 |
| Mapeamento e normalização | Seções 4.1–4.2, pp. 8–10 |
| Condições explícita e implícita | Seção 4.3 e Figura 6, pp. 10–11 |
| Definição das métricas | Seção 4.4, pp. 11–12 |
| Matriz Grafo × Resposta | Tabela 1, p. 13 |
| Acurácias e métricas agregadas | Tabela 2, p. 14 |
| Distribuições e figuras de Gemma | Figuras 7–8, pp. 15–16 |
| Distribuições e figuras de Qwen | Figuras 9–10, pp. 18–19 |
| Discussão e limitações | Seções 5.4 e 6, pp. 17–20 |

**Referências complementares consultadas apenas para precisar a SID:** [artigo original de Peters e Bühlmann](https://www.stat.ethz.ch/Manuscripts/buhlmann/SID-final.pdf) e [documentação do pacote SID](https://search.r-project.org/CRAN/refmans/SID/html/structIntervDist.html). As demais descrições e verificações se baseiam nos PDFs e arquivos locais identificados no início.
