"""Gera as respostas do professor (CausalCoT) para o pool de treino via OpenRouter.

Mesmo protocolo de baseline_proprietary/run_causalcot.py, de onde vêm o prompt, a extração
do grafo, o SHD e o relatório. Cada questão usa duas chamadas (CLadder §4 e Apêndice B.1):

1. O prompt do artigo XAI (Fig. 5: Mapping Rulebook, cenário + pergunta e os Steps do
   CausalCoT, Rung-Implicit). O modelo escreve Mapping, arestas e os Steps 3 a 6.
2. A conversa continua com a resposta anterior e a pergunta final do CLadder ("Based on
   all the reasoning above, output one word ... "Yes" or "No"."). Sai o Yes/No.

Diferenças em relação ao run_causalcot.py: lê treino_<N>/gabarito.json (não as 900 de
avaliação) e fixa o provedor do OpenRouter (padrão novita/fp8, sem fallback), para que
todas as respostas venham da mesma quantização.

    uv run python fine-tuning/gerar_professor_openrouter.py --per-rung 10   # validação: 30
    uv run python fine-tuning/gerar_professor_openrouter.py                 # as 1.500
    uv run python fine-tuning/gerar_professor_openrouter.py \
        --gabarito data/cladder_900.json --saida baseline_proprietary/results  # as 900 de avaliação

Saída: treino_<N>/professor/<modelo>_<provedor>.jsonl (um registro por questão, com
`reasoning` = passo 1 e `final` = passo 2) e o _summary.json com acurácia, SHD e custo.
Retoma de onde parou pelo question_id.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import threading

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "baseline_proprietary"))
from run_baseline import (append_record, default_max_tokens, load_jsonl,  # noqa: E402
                          parse_temperature, post, temperature_tag)
from run_causalcot import (STEPS_MAX_TOKENS, STEPS_REASONING_MAX_TOKENS, ask,  # noqa: E402
                           report, select_rows)

MODEL = "deepseek/deepseek-v4.1-flash-1017"
PROVIDER = "novita/fp8"


def make_call(model, provider, effort, temperature, key, timeout):
    """Chamada de chat presa a um único provedor; devolve o mesmo formato de run_baseline.chat."""
    def call(messages, max_tokens):
        body = {
            "model": model,
            "messages": messages,
            "reasoning": {"effort": effort, "exclude": True},
            "provider": {"only": [provider], "allow_fallbacks": False,
                         "require_parameters": True},
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            body["temperature"] = temperature
        data = post(body, key, timeout)
        if "choices" not in data:
            raise RuntimeError(f"resposta sem choices: {json.dumps(data)[:500]}")
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        return (choice["message"].get("content") or "", choice.get("finish_reason"), {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
                "reasoning_tokens"),
            "cost": usage.get("cost"),
        }, data)
    return call


def more_rows(rest, k):
    """K questões de `rest` (as ainda não respondidas): k // 3 por rung, a sobra para os
    primeiros rungs, igualmente espaçadas dentro de cada rung."""
    chosen = []
    for i, rung in enumerate((1, 2, 3)):
        n = k // 3 + (i < k % 3)
        sub = [r for r in rest if r["meta"]["rung"] == rung]
        if n > len(sub):
            raise ValueError(f"rung {rung}: pedidas {n}, restam {len(sub)}")
        step = len(sub) / n if n else 0
        chosen.extend(sub[int((j + 0.5) * step)] for j in range(n))
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=HERE / "treino_1500")
    parser.add_argument("--gabarito", type=Path,
                        help="questões a responder (padrão: <dir>/gabarito.json); ex.: "
                             "data/cladder_900.json para avaliar o professor nas 900")
    parser.add_argument("--saida", type=Path,
                        help="pasta de saída (padrão: <dir>/professor); com ela o nome do "
                             "arquivo ganha _causalcot_implicit, como em baseline_proprietary/results")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--provider", default=PROVIDER,
                        help=f"provedor do OpenRouter, sem fallback (padrão: {PROVIDER})")
    parser.add_argument("--effort", default="none",
                        help="reasoning nativo (padrão: none; o CausalCoT é o raciocínio)")
    parser.add_argument("--temperature", type=parse_temperature, default=0.0,
                        help="temperatura (padrão: 0, como no artigo); 'none' para não enviar")
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=300)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--limit", type=int, help="primeiras N questões do gabarito")
    group.add_argument("--per-rung", type=int,
                       help="N questões igualmente espaçadas por rung (10 -> 30 questões)")
    group.add_argument("--mais", type=int,
                       help="acrescenta K questões ainda não respondidas, divididas entre os "
                            "rungs (a sobra vai para o rung 1, depois o 2) e espaçadas no "
                            "gabarito; o resumo cobre tudo o que já foi respondido")
    args = parser.parse_args()
    if args.parallel <= 0:
        parser.error("parallel deve ser positivo")
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        parser.error("defina OPENROUTER_API_KEY")

    all_rows = json.loads((args.gabarito or args.dir / "gabarito.json").read_text(encoding="utf-8"))
    gold_by_id = {r["question_id"]: r for r in all_rows}

    # Limites como no run_causalcot.py: sem reasoning (4000, 256); com reasoning os tokens de
    # raciocínio contam no limite, e sobe para (16000, 8000).
    max_tokens = (default_max_tokens(args.effort, STEPS_MAX_TOKENS, STEPS_REASONING_MAX_TOKENS),
                  default_max_tokens(args.effort))
    out_dir = args.saida or args.dir / "professor"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = (f"{args.model.replace('/', '_')}"
            + ("_causalcot_implicit" if args.saida else "")
            + f"_{args.provider.replace('/', '_')}"
            + ("" if args.effort == "none" else f"_{args.effort}")
            + temperature_tag(args.temperature))
    out_path = out_dir / f"{stem}.jsonl"
    done = {r["question_id"] for r in load_jsonl(out_path)}
    if args.mais is not None:
        rows = [r for r in all_rows if r["question_id"] in done] + more_rows(
            [r for r in all_rows if r["question_id"] not in done], args.mais)
    else:
        rows = select_rows(all_rows, limit=args.limit, per_rung=args.per_rung)
    pending = [r for r in rows if r["question_id"] not in done]
    print(f"{args.model} @ {args.provider} (CausalCoT implicit, reasoning={args.effort}, "
          f"temperatura={args.temperature}): {len(rows)} selecionadas, "
          f"{len(rows) - len(pending)} já feitas, {len(pending)} pendentes; "
          f"{args.parallel} em paralelo", flush=True)

    call = make_call(args.model, args.provider, args.effort, args.temperature, key, args.timeout)
    lock, failures = threading.Lock(), []
    with out_path.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(args.parallel) as pool:
        futures = {pool.submit(ask, row, args.model, "implicit", args.effort, args.temperature,
                               None, args.timeout, max_tokens, call=call): row
                   for row in pending}
        for count, future in enumerate(as_completed(futures), 1):
            qid = futures[future]["question_id"]
            try:
                record = future.result()
            except Exception as error:  # registra e segue; rodar de novo refaz só as falhas
                failures.append(qid)
                print(f"  [{count}/{len(pending)}] {qid}: ERRO {error}", flush=True)
                continue
            record["provider_requested"] = args.provider
            append_record(stream, lock, record)
            if count % 10 == 0 or count == len(pending):
                print(f"  [{count}/{len(pending)}]", flush=True)

    ids = {r["question_id"] for r in rows}
    records = [r for r in load_jsonl(out_path) if r["question_id"] in ids]
    summary = {
        "model": args.model,
        "provider": args.provider,
        "condition": "implicit",
        "effort": args.effort,
        "temperature": args.temperature,
        "max_tokens": list(max_tokens),
        "questoes_selecionadas": len(rows),
        "respondidas": len(records),
        "falhas": failures,
        **report(records, gold_by_id, total_dataset=len(all_rows)),
    }
    (out_dir / f"{stem}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if failures:
        sys.exit(f"{len(failures)} falhas; rode de novo para refazê-las.")


if __name__ == "__main__":
    main()
