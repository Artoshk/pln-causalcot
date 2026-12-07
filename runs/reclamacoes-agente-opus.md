# Ambiguidades nas respostas

Este arquivo lista as perguntas do `questions.json` que deram margem a mais de uma leitura. Para cada uma, diz qual leitura foi usada no `answers.json`.

## 1. Contrafactual que repete o que já aconteceu

Na maioria das perguntas contrafactuais, o grupo é comparado com o caso oposto. Exemplo: "Para maridos que ligam o despertador... se o marido **não** tivesse ligado". Em três tipos de pergunta, porém, o "e se" repete o que já aconteceu:

- "Para gerentes que assinam cartas de demissão... se o gerente **tivesse assinado**"
- "Para indivíduos vacinados... se a pessoa **tivesse sido vacinada**"
- "Para pessoas que tomam a vacina... se a pessoa **não tivesse recusado** a vacina"

**Leitura usada:** tratamos como erro de redação e respondemos como se a pergunta falasse do caso oposto (não assinou / não vacinou / recusou). Assim a pergunta segue o formato de todas as outras desse tipo.

**Leitura alternativa (literal):** o cenário imaginado é igual ao real, então a probabilidade não muda. Nesse caso, toda pergunta "mais provável?" ou "menos provável?" teria resposta **no**.

| question_id | Tipo | Resposta atual | Se lida ao pé da letra |
|---|---|---|---|
| 733 | gerente assinou | yes | no |
| 833 | gerente assinou | yes | no |
| 852 | gerente assinou | no | no |
| 892 | gerente assinou | no | no |
| 902 | gerente assinou | no | no |
| 13402 | gerente assinou | yes | no |
| 13433 | gerente assinou | no | no |
| 13672 | gerente assinou | yes | no |
| 3110 | vacinado | yes | no |
| 3182 | vacinado | no | no |
| 3219 | vacinado | yes | no |
| 15735 | vacinado | no | no |
| 16022 | vacinado | yes | no |
| 16071 | vacinado | no | no |
| 10382 | não recusou a vacina | no | no |
| 10462 | não recusou a vacina | no | no |
| 10472 | não recusou a vacina | no | no |
| 10493 | não recusou a vacina | yes | no |
| 10562 | não recusou a vacina | no | no |

Pela leitura literal, mudariam 8 respostas: 733, 833, 13402, 13672, 3110, 3219, 16022 e 10493.

Observação: o subagente do lote 17 tinha respondido a 16022 ao pé da letra ("no"). Ela foi trocada para "yes" para seguir a mesma leitura das outras.

## 2. Dados que não permitem calcular

- **15157:** o enunciado diz que 100% das pessoas vão ao salão de bronzeamento e 0% não vão. Por isso, a probabilidade de pele bronzeada sem o salão não tem como ser calculada. Resposta atual: **yes**. Segue o padrão das outras perguntas de bronzeamento, em que o salão sempre aparece ligado a uma chance menor de pele bronzeada.

## 3. Resultado quase empatado

- **15822:** a probabilidade geral de sobreviver dá cerca de 50,1%, logo acima de 50%. Resposta atual: **yes** ("sobreviver é mais provável que morrer?"). Um erro pequeno de arredondamento no enunciado poderia inverter a resposta.
- **2906:** as duas escolhas dão a mesma probabilidade de morte do pinguim (67%). Resposta atual: **no** ("o elevador aumenta a chance?").

## 4. Escolha de método quando a terceira variável é só outra causa

Algumas perguntas comparam dois métodos: olhar a correlação "caso a caso" segundo uma terceira variável, ou "no geral". Quando essa variável é apenas outra causa independente do resultado (sem ser confundidora nem mediadora), ajustar por ela não introduz viés. Nesse caso, qualquer um dos dois métodos pode ser defendido.

**Leitura usada:** o método "no geral" foi tratado como o mais correto, já que não existe caminho de porta dos fundos para bloquear. Exemplos: perguntas do homem/vela e do fumante.

- 699 → **yes**
- 708 → **no**
- 1988 → **no**

## 5. Outras escolhas de interpretação

- **Confundidor não observado (fumo materno, lote 11):** o método "caso a caso segundo os confundidores não observados" foi considerado o mais correto em teoria, embora na prática essa variável não possa ser medida.
- **CEO/gerente (lote 11):** em algumas perguntas, os dois pares de probabilidades aparecem com o mesmo rótulo ("CEOs que demitem funcionários"). Lemos o primeiro par como "CEOs que não demitem". A resposta não muda com a outra leitura.
- **Estação do ano, 1600 e 1625:** para essas perguntas fazerem sentido, uma das estações tem de ser tratada como o valor "ligado". Escolhemos a estação chuvosa, que aparece em segundo lugar no enunciado. Respostas atuais: 1600 → **yes**, 1625 → **no**.
