# CLadder com Kev no LM Studio

Avalia as 900 questões de `data/cladder_900.json` (300 por rung) com os modelos de decisão **kev-0.8b**, **kev-4b** e **kev-9b** servidos pelo LM Studio. Nenhum modelo roda em Python: o script só envia requisições HTTP, usando apenas a biblioteca padrão.

## Execução

```bash
uv run python run_cladder.py                          # Rung-Explicit, kev-0.8b, kev-4b e kev-9b
uv run python run_cladder.py --condition implicit     # Rung-Implicit
uv run python run_cladder.py --models kev-9b --limit 50
```

O endereço padrão é detectado automaticamente: o gateway do WSL (o IP do Windows, que pode mudar após reiniciar), porta 1234. Para usar outro, passe `--url` ou defina `LMSTUDIO_URL`. Os modelos precisam estar carregados no LM Studio.

**Paralelismo:** os modelos rodam ao mesmo tempo, e cada um mantém `--parallel` requisições simultâneas (padrão 4, igual ao "Parallel 4" do LM Studio). Se você mudar esse valor no LM Studio, ajuste o `--parallel`.

## Prompt (segue o artigo)

Cada questão é enviada para `POST /v1/decisions`:

```json
{"model": "kev-4b", "input": "<prompt do artigo>",
 "questions": [{"name": "answer", "type": "predicate", "instructions": "<pergunta CLadder>"}]}
```

O `input` segue a estrutura das Figs. 5 e 6 do artigo:

1. **Somente no Rung-Explicit:** o *Guidance Header* da Fig. 6, com o rung correto tirado de `meta.rung`.
2. O **Mapping Rulebook** (Fig. 5 / `prompt_mapeamento.txt`).
3. O contexto: `background`, `given_info` e `question`.
4. O texto `Guidance:` com os passos do CausalCoT:
   - Step 1: o template do experimento, com `mapping_details` (`prompt_mapeamento.txt`).
   - Step 2: no Rung-Explicit, a versão modificada da Fig. 6; no Rung-Implicit, o passo é removido.
   - Steps 3–6: o texto original do CLadder (Apêndice B.1).

Gabarito, reasoning de referência e `gold_graph` nunca entram no prompt.

**O Kev é um modelo de decisão, não um gerador.** Ele lê o prompt inteiro e devolve só `P(yes)` para a pergunta. Por isso, os passos do CausalCoT ficam como instruções no contexto, mas não são executados: o modelo não produz mapeamento, grafo, raciocínio ou a pergunta final do CausalCoT. As métricas de grafo do artigo (SHD/SID) não se aplicam. A predição é `yes` quando `P(yes) ≥ 0,5`.

Para ver os prompts sem chamar o LM Studio:

```bash
uv run python run_cladder.py --prepare-only --condition implicit
```

## Modelo proprietário: Jev via OpenRouter

`run_openrouter.py` avalia o `typesafe/jev-1.14` (modelo de decisão da TypeSafe) pela OpenRouter. Ele importa de `run_cladder.py` o prompt, a validação, a retomada e o relatório, então o `input` é idêntico ao dos modelos Kev.

```bash
export OPENROUTER_API_KEY=...        # ou via .envrc
uv run python run_openrouter.py                       # Rung-Explicit
uv run python run_openrouter.py --condition implicit  # Rung-Implicit
```

Diferenças em relação ao LM Studio:

- O endpoint é `POST /api/alpha/decisions`: o prompt vai em `state`, e a pergunta vai como `{"answer": {"type": "noul", "instructions": ...}}`.
- A probabilidade (`noul`) volta **arredondada a 2 casas**, contra a precisão completa do LM Studio.
- O padrão é `--parallel 8`. Erros 429/5xx e de rede são repetidos com espera exponencial.
- Cada predição registra também `cost`, `resolved_model` (a versão datada, ex.: `typesafe/jev-1.14-20261014`) e `generation_id`.
- Custo observado: cerca de US$ 0,00004 por questão, uns US$ 0,04 por condição de 900 questões.

Os resultados ficam em `results/<condição>/typesafe/jev-1.14/`.

## Saída e retomada

Os resultados ficam em `results/<condição>/<modelo>/`:

- `predictions.jsonl`: uma linha por questão, com predição, probabilidades, acerto, `input_tokens`, rung, query_type, graph_id e tempo. As linhas são gravadas na ordem em que as respostas chegam.
- `report.json`: acurácia e `P(yes)` médio, no total e por rung, tipo de consulta e grafo.
- `config.json`: modelo, condição, versão do prompt, hash do dataset e IDs. É conferido antes de retomar uma execução.
- `environment.json`: URL, paralelismo e metadados do LM Studio (quantização, contexto carregado etc.).

Para retomar, execute o mesmo comando. Cada linha é gravada com `fsync`, IDs já salvos são pulados e uma linha final incompleta é descartada. Para mudar dataset, seleção ou prompt, use outro `--output`.

## Testes

```bash
python3 -m unittest discover -s tests -v
```
