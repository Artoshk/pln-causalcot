# Resumo comentado — CLADDER: Assessing Causal Reasoning in Language Models

**Autores:** Zhijing Jin, Yuen Chen, Felix Leeb, Luigi Gresele e colaboradores.  
**Publicação:** NeurIPS 2023; PDF consultado: versão arXiv v3, de 17 de janeiro de 2024.  
**Fonte principal:** [CLadder-2312.04350v3.pdf](CLadder-2312.04350v3.pdf), 28 páginas, incluindo apêndices.  
**Material local examinado:** [Data_set_Cladder.xlsx](Data_set_Cladder.xlsx) e [cladder_900.zip](cladder_900.zip).  
**Artigo complementar:** [resumo da extensão sobre avaliação de grafos](Resumo_Extensao_CLadder_XAI.md).

Este documento distingue os resultados publicados, as explicações didáticas e as verificações feitas nos arquivos locais. As páginas citadas são as páginas do PDF.

## 1. O que o artigo propõe

O CLADDER é um benchmark para testar se modelos de linguagem conseguem **aplicar regras formais de inferência causal a problemas escritos em linguagem natural**. A preocupação dos autores é que um modelo pode conhecer frases como “fumar causa câncer” e, mesmo assim, não saber resolver um problema causal novo.

Para testar isso, o artigo gera problemas a partir de modelos causais conhecidos. Cada questão tem um grafo, informações suficientes para resolver uma consulta e uma resposta de referência calculada por um mecanismo algorítmico. Depois, esses elementos são convertidos em uma narrativa. O modelo recebe o texto e deve responder “Yes” ou “No”.

O trabalho também apresenta o **CausalCoT**, um roteiro de perguntas intermediárias que orienta o modelo a extrair o grafo, formalizar a consulta, escolher uma fórmula e realizar o cálculo. O roteiro melhora os resultados do GPT-4 avaliado no estudo, mas o desempenho permanece distante da confiabilidade completa.

**A ideia principal:** reconhecer uma relação causal no texto é uma habilidade diferente de usar essa relação corretamente para responder a uma intervenção ou a um contrafactual. [Seções 1–5, pp. 1–9.]

## 2. Conceitos necessários para entender o trabalho

### 2.1. O que é um grafo causal

Um grafo causal representa variáveis e relações de influência direta:

- **Nó ou vértice:** uma variável, como tratamento, idade ou recuperação.
- **Aresta dirigida `A -> B`:** `A` exerce influência causal direta sobre `B` no modelo.
- **Pais de um nó:** variáveis com setas entrando nele.
- **Filhos:** variáveis que recebem suas setas.
- **Ancestrais e descendentes:** variáveis ligadas por caminhos dirigidos de entrada e de saída, respectivamente.

O CLADDER trabalha com **DAGs**, grafos dirigidos acíclicos: não há um caminho de setas que permita sair de um nó e voltar a ele. O desenho pode formar um triângulo ou um losango sem conter um ciclo dirigido.

As arestas representam a existência e a direção das relações. **Elas não são pesos numéricos que já dizem a intensidade do efeito.** Os valores necessários aos cálculos aparecem nas probabilidades ou nos mecanismos associados ao grafo.

Também não se trata de um grafo de conhecimento genérico, no qual as arestas poderiam significar “é um”, “mora em” ou “trabalha para”. Aqui, o significado das setas é causal. O método apresentado tampouco treina uma rede neural de grafos: ele avalia LLMs por meio de instruções textuais. [Seção 2 e Apêndice C.1.]

### 2.2. Grafo, rede bayesiana causal e SCM

O **grafo** informa quem pode influenciar quem. Uma **rede bayesiana causal** acrescenta os mecanismos probabilísticos, como `P(Y | X, Z)`. Quando todas as variáveis relevantes estão representadas, a distribuição conjunta se decompõe conforme os pais de cada nó:

$$
P(V_1,\ldots,V_k)=\prod_i P(V_i\mid Pa(V_i)).
$$

Um **modelo causal estrutural — SCM** descreve mecanismos por equações:

$$
V_i=f_i(Pa(V_i),U_i),
$$

em que `U_i` representa fatores externos ou ruído. Essa representação permite descrever o que acontece quando um mecanismo é substituído por uma intervenção.

Uma distinção importante: **um DAG e suas tabelas de probabilidades condicionais não determinam, em geral, todos os contrafactuais possíveis**. Contrafactuais exigem hipóteses adicionais sobre os mecanismos e sobre a relação entre os mundos factual e alternativo. O benchmark restringe seus problemas para fornecer consultas resolvíveis; seu apêndice também descreve contrafactuais determinísticos. [Seção 3.1; Apêndices A.2 e C.]

### 2.3. Variáveis binárias

As variáveis assumem valores `0` ou `1`, por exemplo:

```text
X = 1: recebeu tratamento
X = 0: não recebeu tratamento
Y = 1: recuperou-se
Y = 0: não se recuperou
```

Para uma variável binária, basta informar a probabilidade de `1`; a de `0` é seu complemento. Por exemplo, `P(Y=1)=0,70` implica `P(Y=0)=0,30`.

Os autores escolhem grafos pequenos, geralmente com três ou quatro variáveis, para concentrar a dificuldade na inferência causal. O conjunto não consiste em prontuários ou observações individuais: os “dados” fornecidos nas questões são, em geral, **valores de probabilidades**, além de informações sobre mecanismos em certos tipos de questão. [Seções 3 e 3.1.]

## 3. A Escada da Causalidade de Pearl

O benchmark cobre três níveis, chamados de *rungs*.

| Nível | Pergunta típica | Representação | O que precisa ser distinguido |
|---|---|---|---|
| 1 — Associação | “Entre quem recebeu tratamento, quantos se recuperam?” | `P(Y=1 | X=1)` | Observar um grupo e calcular probabilidades. |
| 2 — Intervenção | “Se aplicarmos o tratamento, a recuperação aumenta?” | `P(Y=1 | do(X=1))` | Alterar o mecanismo que determina o tratamento. |
| 3 — Contrafactual | “Dado o que ocorreu, o que teria ocorrido com outro tratamento?” | `P(Y_x=y | e)` | Usar a evidência factual `e` para avaliar um mundo alternativo. |

### 3.1. Por que observar é diferente de intervir

`P(Y | X=1)` considera as pessoas que **já receberam** o tratamento. Esse grupo pode diferir do restante em idade, gravidade da doença ou outros fatores.

`P(Y | do(X=1))` considera uma ação externa que fixa o tratamento. Graficamente, a intervenção **remove as setas que entram em `X`** e mantém os mecanismos das demais variáveis. Assim, a decisão de tratamento deixa de depender de seus pais originais.

As duas probabilidades podem coincidir em determinados grafos, mas isso precisa ser justificado pela estrutura causal.

### 3.2. Como funciona um contrafactual

O Apêndice C.3.2 apresenta três etapas:

1. **Abdução:** usar a evidência observada para atualizar o que se sabe sobre os fatores externos.
2. **Ação:** substituir o mecanismo de `X` pela intervenção desejada.
3. **Predição:** calcular o resultado no modelo modificado, preservando a informação inferida sobre o caso factual.

Por isso, uma pergunta contrafactual sobre quem efetivamente recebeu tratamento não deve ser respondida automaticamente com a média de toda a população sob intervenção. [Seção 2 e Apêndice C, pp. 3 e 23–24.]

## 4. Quais perguntas são avaliadas

O texto principal agrupa as consultas em oito categorias amplas. O prompt completo lista dez opções, pois separa *explaining away* e viés de colisor. Os nomes abaixo também ajudam a interpretar os arquivos locais.

| Nível | Tipo | Significado | Código encontrado nos dados |
|---|---|---|---|
| 1 | Probabilidade marginal | Probabilidade de uma variável, sem condicionar em outra. | `marginal` |
| 1 | Probabilidade condicional | Probabilidade após observar outra variável. | `correlation` |
| 1 | *Explaining away* | Observar um efeito comum pode tornar suas causas dependentes. | `exp_away` |
| 2 | ATE | Efeito médio de aplicar o tratamento em vez de não o aplicar. | `ate` |
| 2 | Conjunto de ajuste | Escolher variáveis para bloquear caminhos não causais. | `backadj` |
| 2 | Viés de colisor | Avaliar o efeito de selecionar ou condicionar em um efeito comum. | `collider_bias` |
| 3 | Contrafactual | Avaliar o que aconteceria sob outra ação, dada uma evidência. | `det-counterfactual`, na planilha |
| 3 | ATT/ETT | Efeito do tratamento entre os que efetivamente foram tratados. | `ett` |
| 3 | Efeito direto natural | Efeito que não passa pelo mediador. | `nde` |
| 3 | Efeito indireto natural | Efeito transmitido pelo mediador. | `nie` |

Para um desfecho binário, o ATE pode ser escrito como:

$$
ATE=P(Y=1\mid do(X=1))-P(Y=1\mid do(X=0)).
$$

Já o efeito entre tratados é:

$$
ATT=E[Y_1-Y_0\mid X=1].
$$

Para explicar os efeitos naturais, chame o mediador de `M` e seu valor potencial sob `X=x` de `M_x`. Uma convenção usual é:

$$
NDE=E[Y_{1,M_0}-Y_{0,M_0}],\qquad
NIE=E[Y_{0,M_1}-Y_{0,M_0}].
$$

O primeiro mantém o mediador no valor que teria sem tratamento; o segundo modifica o mediador entre seus valores naturais, mantendo `X=0` na equação do desfecho. Essas expressões explicitam a ideia; não devem ser confundidas com simplesmente fixar o mediador em `0` ou `1` para todos.

**Nota de leitura:** a Tabela 4 do PDF repete o mesmo termo nos dois lados da subtração do NDE, o que daria zero. Trata-se de uma inconsistência de notação na tabela; a explicação conceitual acima evita reproduzi-la. [Seção 3.1; Apêndices A.2, A.5 e B.1.]

## 5. Como são as estruturas dos grafos

### 5.1. O papel de tratamento e desfecho

Os autores consideram **grafos com um par tratamento–desfecho**, chamados de *CGTEs*. A posição de `X` e `Y` importa: uma mesma topologia, com outro nó escolhido como tratamento, pode exigir outro método de inferência.

Exemplo: o triângulo com três setas pode representar uma causa comum de `X` e `Y`, ou um mediador entre `X` e `Y`, dependendo de onde esses dois rótulos são colocados.

### 5.2. Três padrões essenciais

**Confundimento:** uma variável influencia tanto o tratamento quanto o resultado.

```mermaid
flowchart LR
    Z["Z: fator comum"] --> X["X: tratamento"]
    Z --> Y["Y: resultado"]
    X --> Y
```

Existe o caminho não causal `X <- Z -> Y`. Observar uma associação entre `X` e `Y` não separa automaticamente esse caminho do efeito de `X -> Y`.

**Mediação:** parte do efeito passa por uma variável intermediária.

```mermaid
flowchart LR
    X["X: tratamento"] --> M["M: mediador"]
    M --> Y["Y: resultado"]
    X --> Y
```

Nesse caso, há um caminho direto e um indireto. Ajustar pelo mediador indiscriminadamente pode bloquear parte do efeito total que se desejava medir.

**Colisor:** uma variável recebe setas de duas causas.

```mermaid
flowchart LR
    X["X: causa 1"] --> C["C: efeito comum"]
    Y["Y: causa 2"] --> C
```

O caminho entre as causas é bloqueado pelo colisor quando ele e seus descendentes não são condicionados. Observar o colisor pode abrir esse caminho e criar uma associação. A **d-separação** formaliza quando caminhos ficam bloqueados ou abertos: condicionar em um nó intermediário que não é colisor bloqueia o caminho; condicionar em um colisor ou em seu descendente pode abri-lo.

### 5.3. As dez configurações da Figura 6

A Figura 6, no Apêndice A.3, apresenta dez CGTEs. A tabela abaixo usa as **arestas e os rótulos efetivamente presentes no ZIP local**, conferidos com as configurações da figura. A última coluna é uma contagem do ZIP, não uma estatística publicada no artigo original.

| Configuração | Lista de arestas no material local | Interpretação | Questões no ZIP |
|---|---|---|---:|
| Confounding | `V1->X, V1->Y, X->Y` | Causa comum e efeito direto. | 56 |
| Mediation | `X->V2, X->Y, V2->Y` | Efeito direto e efeito mediado. | 216 |
| Fork | `X->Y, V2->Y` | Duas causas chegam ao desfecho escolhido. | 108 |
| Collision | `X->V3, Y->V3` | O colisor é um terceiro nó; não há caminho dirigido de `X` para `Y`. | 68 |
| Diamond | `X->V3, X->V2, V2->Y, V3->Y` | Dois caminhos de mediação paralelos. | 127 |
| DiamondCut | `V1->V3, V1->X, X->Y, V3->Y` | Efeito direto e caminho não causal `X<-V1->V3->Y`. | 27 |
| Chain | `X->V2, V2->Y` | Efeito totalmente mediado. | 57 |
| IV | `V1->X, V2->X, V1->Y, X->Y` | `V2` é um instrumento; `V1` é um confundidor não observado. | 71 |
| Arrowhead | `X->V3, V2->V3, X->Y, V2->Y, V3->Y` | `V3` é mediador e também colisor de `X` e `V2`. | 151 |
| Frontdoor | `V1->X, X->V3, V1->Y, V3->Y` | Mediação observada com confundimento não observado entre `X` e `Y`. | 19 |
| **Total** | | | **900** |

**Atenção aos nomes:** o alias `fork` do dataset corresponde a `X -> Y <- V2`. Ele não coincide com o uso didático habitual de “fork” para uma causa comum `X <- Z -> Y`. Da mesma forma, os sufixos de `V1`, `V2` e `V3` são identificadores: `V3` é mediador no frontdoor, e `V2` é instrumento no IV. Não é seguro deduzir a função de uma variável apenas pelo número do rótulo.

O texto do Apêndice A.4 menciona “12 grafos”, enquanto a Figura 6 e o Apêndice A.3 apresentam dez CGTEs. Nos dois arquivos locais, o campo `graph_id` tem dez valores distintos. A descrição acima segue as estruturas identificáveis na figura e nos dados. [Apêndice A.3–A.4, pp. 19–20.]

### 5.4. Frontdoor e instrumento: por que existem

No **frontdoor**, o confundidor de `X` e `Y` não é observado, mas há um mediador observado `M` que intercepta os caminhos dirigidos de `X` para `Y`. Quando os critérios de frontdoor são satisfeitos, o efeito é obtido por uma combinação de probabilidades observacionais:

$$
P(y\mid do(x))=\sum_m P(m\mid x)\sum_{x'}P(y\mid m,x')P(x').
$$

No **IV**, uma variável instrumental altera o tratamento sem ter uma seta direta para o desfecho, e sem compartilhar o confundimento representado entre tratamento e resultado. Ela oferece outra via de inferência. Contudo, **o grafo de instrumento, sozinho, não garante a identificação do ATE em qualquer SCM**: a interpretação de razões instrumentais depende de hipóteses adicionais. No material local, o item `question_id=4212` usa uma razão entre a diferença no desfecho e a diferença no tratamento segundo o instrumento; isso deve ser entendido dentro da construção específica do benchmark.

## 6. Como o conjunto de dados é construído

```mermaid
flowchart TD
    A["Escolher grafo e par X-Y"] --> B["Escolher tipo de consulta"]
    B --> C["Instanciar mecanismos e informações suficientes"]
    C --> D["Obter fórmula e resposta pelo motor causal"]
    D --> E["Escolher narrativa e nomes das variáveis"]
    E --> F["Verbalizar cenário, informações e pergunta"]
    F --> G["Questão, resposta e explicação de referência"]
```

A geração tem duas partes:

1. **Formal:** selecionar estrutura, consulta e mecanismos; obter uma expressão calculável e o gabarito.
2. **Linguística:** converter os elementos simbólicos em textos por meio de templates.

O **Causal Inference Engine** funciona como um oráculo de referência: recebe consulta, grafo e informações disponíveis; identifica uma expressão que permite responder e calcula seu valor. Esse motor gera as referências; no experimento principal, o LLM não recebe uma chamada a esse motor para resolver as questões.

Na identificação de intervenções, o **do-calculus** permite transformar expressões com intervenções em expressões calculáveis com as informações disponíveis, quando as condições gráficas necessárias se verificam. Suas regras controlam a remoção de observações, a troca entre observação e ação e a remoção de ações. Identificar a expressão é uma etapa distinta de substituir números e calcular.

Para reduzir a dependência de conhecimento memorizado, o artigo usa narrativas:

- **Compatíveis com o senso comum:** relações familiares, como tratamento e recuperação.
- **Contrárias ao senso comum:** substituições que tornam as relações estranhas, mas continuam válidas dentro do mundo hipotético declarado.
- **Sem sentido lexical:** nomes inventados para as variáveis.

O modelo deve respeitar o mundo descrito no enunciado. Uma relação estranha continua sendo uma premissa válida da questão. Essa construção reduz oportunidades de responder por familiaridade, embora não constitua uma prova absoluta contra memorização ou atalhos. [Seção 3, pp. 4–7.]

## 7. Como funciona o CausalCoT

O CausalCoT é uma **estratégia de prompting**, não um novo treinamento do modelo. O prompt original tem seis etapas, seguidas de uma solicitação de resposta final:

| Etapa | Operação | Exemplo de saída |
|---|---|---|
| 1 | Extrair o grafo. | `Z -> X, Z -> Y, X -> Y` |
| 2 | Classificar o tipo de consulta. | “average treatment effect” |
| 3 | Formalizar a pergunta. | `E[Y | do(X=1)] - E[Y | do(X=0)]` |
| 4 | Reunir os dados relevantes. | Probabilidades marginais e condicionais. |
| 5 | Derivar a expressão identificada. | Fórmula de ajuste, por exemplo. |
| 6 | Substituir os valores e calcular. | Sinal do efeito ou probabilidade. |
| Resposta final | Responder à pergunta original. | `Yes` ou `No` |

Uma sutileza: a resposta depende da **polaridade da pergunta**. Um efeito positivo leva a “Yes” se a pergunta é “aumenta?”, mas pode levar a “No” se ela pergunta “diminui?”. O sinal de um efeito não é o rótulo final por si só. [Seção 4; Apêndice B.1.]

## 8. Exemplo calculado com um item local

O item **`question_id=9460` do ZIP** pergunta se receber tratamento aumenta a chance de recuperação. Seu grafo é:

```text
V1 = gênero; X = tratamento; Y = recuperação
V1 -> X
V1 -> Y
X  -> Y
```

Como `V1` influencia tanto o tratamento quanto o desfecho, usamos o ajuste pela causa comum:

$$
ATE=\sum_v P(V1=v)\left[P(Y=1\mid X=1,V1=v)-P(Y=1\mid X=0,V1=v)\right].
$$

Com os números arredondados do texto:

| Grupo | Proporção da população | Recuperação sem tratamento | Recuperação com tratamento |
|---|---:|---:|---:|
| `V1=0` | 47% | 3% | 24% |
| `V1=1` | 53% | 74% | 96% |

Assim:

$$
ATE\approx0{,}47(0{,}24-0{,}03)+0{,}53(0{,}96-0{,}74)=0{,}2153.
$$

O efeito aproximado é de **21,53 pontos percentuais**, portanto a resposta é **“yes”**. Com as probabilidades de maior precisão dos metadados, o valor de referência é aproximadamente **0,21205**, ou 21,21 pontos percentuais. A pequena diferença decorre do arredondamento dos números exibidos no enunciado.

O cálculo usa a composição da população, `P(V1)`, para comparar os tratamentos nas mesmas condições. Uma diferença bruta entre os grupos observados poderia misturar o tratamento com o confundimento.

## 9. Resultados do artigo

### 9.1. Estatísticas e desempenho

A versão principal do benchmark, **v1.5**, contém 10.112 questões:

| Estatística | Valor publicado |
|---|---:|
| Associação | 3.160 |
| Intervenção | 3.160 |
| Contrafactual | 3.792 |
| Respostas “Yes” | 50% |
| Média de nós por grafo | 3,52 |
| Média de arestas por grafo | 3,38 |

Os experimentos avaliam oito modelos: LLaMA, Alpaca, davinci, três versões text-davinci, GPT-3.5 e GPT-4. Os números abaixo são **resultados históricos publicados**, não uma avaliação de modelos atuais.

| Configuração | Acurácia total | Nível 1 | Nível 2 | Nível 3 |
|---|---:|---:|---:|---:|
| GPT-3.5 | 52,18% | 51,80% | 54,78% | 50,32% |
| GPT-4 sem CausalCoT | 62,03% | 63,01% | 62,82% | 60,55% |
| GPT-4 com CausalCoT | **70,40%** | **83,35%** | **67,47%** | **62,05%** |

O ganho total é de **8,37 pontos percentuais**. O maior ganho aparece no nível associacional, e o nível contrafactual continua difícil. [Tabelas 1–2, pp. 6 e 8.]

### 9.2. Onde o modelo erra

A análise das etapas do CausalCoT registra:

| Componente | Resultado publicado |
|---|---:|
| Extração de nós — F1 | 99,34% |
| Extração de arestas — F1 | 97,01% |
| Distância de edição do grafo | 1,69 |
| Classificação do tipo de consulta — F1 | 50,65% |
| Formalização/derivação do estimando — valor reportado | 53% |
| Extração das probabilidades — F1 | 47,53% |
| Correção aritmética | 99% |

Essas métricas têm definições e denominadores diferentes; F1 não é acurácia. O apêndice informa avaliação manual de 100 exemplos para parte das etapas, e algumas análises usam subconjuntos por limitações da API. Não se deve interpretar a tabela como se todos os valores fossem calculados sobre as mesmas 10.112 questões.

A interpretação dos autores é que a extração da estrutura funciona relativamente bem, enquanto a classificação, a formalização e a derivação causal são mais difíceis. A alta correção aritmética da análise não implica que as contas usem sempre a fórmula ou os números certos.

Os autores também analisam exemplos resolvidos no contexto: os benefícios variam entre os tipos de consulta. O ROSCOE examina aspectos textuais das explicações em 2.000 exemplos, mas uma explicação fluente ou semelhante à referência não certifica, sozinha, a validade causal. [Seções 5.4–5.5; Apêndices E.1–E.2.]

### 9.3. Cuidado com a versão anterior

O Apêndice D traz resultados da **v1.0**, com 10.560 questões: GPT-4 com 64,28% e CausalCoT com 66,64%. São outros dados e condições experimentais; não devem ser misturados com os 70,40% da avaliação principal da v1.5.

## 10. O que foi verificado nos dados locais

### 10.1. Planilha `Data_set_Cladder.xlsx`

A aba `full_v1 5_default` contém **10.112 registros**, com 5.056 respostas `yes` e 5.056 `no`. As contagens por nível coincidem com a Tabela 1 da v1.5.

Há uma linha inicial com `Column1` a `Column10` e, em seguida, uma linha com os nomes reais dos campos. Portanto, as 10.114 linhas físicas incluem dois cabeçalhos. A segunda aba, `Planilha1`, está vazia.

| Campo real | Conteúdo |
|---|---|
| `id` | Identificador da questão nessa exportação. |
| `prompt` | Enunciado completo. |
| `label` | Resposta de referência. |
| `reasoning` | Explicação textual. |
| `rung` | Nível causal. |
| `query_type` | Categoria da consulta. |
| `graph_id` | Configuração do grafo. |
| `story_id` | Narrativa usada. |
| `question_property` | Marcador como `easy`, `hard`, `commonsense`, `anticommonsense` ou `nonsense`. |
| `formal_form` | Representação simbólica da consulta. |

Os valores `easy` e `hard` não devem ser fundidos automaticamente com os marcadores de senso comum sem consultar a convenção da exportação.

### 10.2. ZIP `cladder_900.zip`

Contém `cladder_900.json`, `cladder_900.csv` e `prompt_mapeamento.txt`. JSON e CSV apresentam os mesmos 900 IDs na mesma ordem. O CSV tem 24 colunas e usa UTF-8 com BOM.

| Característica verificada | Resultado |
|---|---:|
| Questões por nível | 300 / 300 / 300 |
| Respostas `yes` / `no` | 438 / 462 |
| Questões com `reasoning` | 745 |
| Questões sem `reasoning` | 155; todas de `backadj` |
| Grafos com 3 / 4 nós | 505 / 395 |
| Média de nós | 3,439 |
| Média de arestas | 3,348 |

O arquivo de acompanhamento diz que foram selecionadas as primeiras 300 questões de cada nível na ordem da fonte usada no experimento. Isso equilibra os níveis, mas não garante equilíbrio dos tipos, das narrativas ou das estruturas.

Uma diferença relevante: os 300 itens do nível 3 no ZIP são **139 `ett`, 99 `nie` e 62 `nde`**. Não há `det-counterfactual` nesse recorte, embora a planilha completa tenha 1.422 questões dessa categoria. Assim, “300 contrafactuais” não significa que todas as famílias de perguntas contrafactuais estejam representadas.

### 10.3. Limites de correspondência e qualidade

**Os dois arquivos não podem ser unidos diretamente pelos IDs.** Dos 900 `question_id` do ZIP, apenas 287 aparecem na coluna `id` da planilha. Mesmo entre esses, só 96 coincidem no nível e 40 no `graph_id`. Isso evidencia uma diferença de identificação ou de fonte; os arquivos disponíveis não bastam para fixar sua causa. Contagens globais semelhantes não demonstram identidade entre registros.

Também há erros em explicações textuais. No item **23 do ZIP**, a expressão impressa é `0.77*0.76 - 0.23*0.26 = 0.64`. Para a marginal descrita, o operador correto é **`+`**: a soma vale 0,645 e a subtração vale 0,5254. O metadado de maior precisão é aproximadamente 0,64297, compatível com a soma. O rótulo “no” para “o alarme tocar é menos provável que ficar silencioso?” permanece coerente, mas a linha de cálculo não deve ser copiada sem conferência.

Essas observações são verificações locais, não resultados relatados no artigo. Recomendam separar o gabarito, a fórmula identificada, os valores numéricos e a explicação textual ao interpretar o material.

## 11. Contribuições e limites

O mérito do artigo é tornar a avaliação causal **controlável e verificável**: a relação entre narrativa, estrutura e consulta é conhecida, e as respostas não dependem de um avaliador julgar o que parece plausível. O CausalCoT ainda permite localizar erros em etapas intermediárias.

O escopo continua limitado: grafos pequenos, variáveis binárias, narrativas baseadas em templates e consultas selecionadas para serem resolvíveis. No mundo real, frequentemente é preciso descobrir relações, lidar com variáveis omitidas e avaliar hipóteses que o benchmark já fornece ou controla.

Além disso, uma resposta binária correta pode ocorrer apesar de uma explicação defeituosa. O artigo original avalia componentes intermediários, mas suas médias não estabelecem que o grafo correto tenha sido usado para produzir a resposta de cada questão. É precisamente essa relação que o [segundo artigo](Resumo_Extensao_CLadder_XAI.md) procura examinar.

## 12. Mapa de leitura do PDF

| Tema | Onde localizar |
|---|---|
| Motivação e exemplo | Introdução e Figura 1, pp. 1–2 |
| Escada causal e identificação | Seção 2, p. 3 |
| Geração dos problemas | Seção 3 e Figura 2, pp. 4–7 |
| CausalCoT | Seção 4, pp. 7–8; prompt completo, pp. 22–23 |
| Resultados principais e erros | Seção 5, pp. 8–9 |
| Dez estruturas de grafos | Figura 6, p. 19 |
| Tipos de consulta e templates | Apêndice A, pp. 19–22 |
| Do-calculus e contrafactuais | Apêndice C, pp. 23–24 |
| Resultados da versão anterior | Apêndice D, pp. 24–25 |
| Avaliação das explicações | Apêndice E, pp. 25–26 e 28 |
