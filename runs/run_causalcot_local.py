"""CausalCoT no CLadder com um modelo generativo servido pelo LM Studio.

Mesmo protocolo de run_causalcot.py (OpenRouter), de onde vêm o prompt, a extração do grafo,
o SHD e o relatório. Cada questão usa duas chamadas (CLadder §4 e Apêndice B.1):

1. O prompt do artigo XAI (Guidance Header no Rung-Explicit, Mapping Rulebook, cenário +
   pergunta e os Steps do CausalCoT). O modelo responde aos passos em texto livre.
2. A conversa continua com essa resposta e a pergunta final "Based on all the reasoning
   above, output one word to answer the initial question with just "Yes" or "No"."

Temperatura 0 e reasoning nativo desligado por padrão (`reasoning_effort: "none"`): o
CausalCoT é o próprio raciocínio. --effort default deixa o modelo pensar como quiser; o
texto desse raciocínio fica em calls[i].thinking.

Contexto: com reasoning ligado, rungs 2 e 3 chegam a 8 mil tokens por chamada. Com contexto
de 16k e 4 em paralelo o LM Studio derruba as requisições ("Context size has been exceeded");
com 65k cabe.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import threading

from run_baseline import (append_record, default_max_tokens, load_jsonl, parse_temperature,
                          temperature_tag)
from run_baseline_local import DEFAULT_URL, HERE, chat_local, model_info
from run_causalcot import (STEPS_MAX_TOKENS, STEPS_REASONING_MAX_TOKENS, ask, report,
                           select_rows)

MODEL = "lfm3-1.7b"


def ask_local(row, url, model, condition, effort, temperature, timeout, max_tokens):
    def call(messages, limit):
        return chat_local(url, messages, model, effort, temperature, timeout, limit)
    return ask(row, model, condition, effort, temperature, None, timeout, max_tokens, call=call)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold", type=Path, default=HERE.parent / "data/cladder_900.json")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"LM Studio (padrão: {DEFAULT_URL})")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--condition", choices=("implicit", "explicit"), default="implicit",
                        help="Rung-Implicit (padrão) ou Rung-Explicit.")
    parser.add_argument("--effort", default="none",
                        help="reasoning_effort (padrão: none = sem raciocínio nativo); "
                             "'default' não envia")
    parser.add_argument("--temperature", type=parse_temperature, default=0.0,
                        help="temperatura (padrão: 0, como no artigo); 'none' para não enviar")
    parser.add_argument("--parallel", type=int, default=4,
                        help="requisições simultâneas (Parallel do modelo no LM Studio)")
    parser.add_argument("--max-tokens", type=int,
                        help=f"limite da 1ª chamada (padrão: {STEPS_MAX_TOKENS['none']} sem "
                             f"reasoning, {STEPS_REASONING_MAX_TOKENS} com reasoning); a 2ª usa "
                             "o padrão do baseline")
    parser.add_argument("--timeout", type=float, default=600)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--limit", type=int, help="primeiras N questões do dataset")
    group.add_argument("--per-rung", type=int,
                       help="N questões igualmente espaçadas por rung (ex.: 10 -> 30 questões)")
    args = parser.parse_args()
    if args.parallel <= 0 or any(v is not None and v <= 0 for v in (args.limit, args.per_rung)):
        parser.error("parallel, limit e per-rung devem ser positivos")
    url = args.url.rstrip("/")
    try:
        info = model_info(url, args.model)
    except RuntimeError as error:
        parser.exit(2, f"erro: {error}\n")

    max_tokens = (args.max_tokens or default_max_tokens(
                      args.effort, STEPS_MAX_TOKENS, STEPS_REASONING_MAX_TOKENS),
                  default_max_tokens(args.effort))
    all_rows = json.loads(args.gold.read_text(encoding="utf-8"))
    gold_by_id = {r["question_id"]: r for r in all_rows}
    rows = select_rows(all_rows, limit=args.limit, per_rung=args.per_rung)

    args.output.mkdir(parents=True, exist_ok=True)
    stem = (f"lmstudio_{args.model.replace('/', '_')}_causalcot_{args.condition}"
            + ("" if args.effort == "none" else f"_{args.effort}")
            + temperature_tag(args.temperature))
    out_path = args.output / f"{stem}.jsonl"
    done = {r["question_id"] for r in load_jsonl(out_path)}
    pending = [r for r in rows if r["question_id"] not in done]
    print(f"{args.model} ({info.get('quantization')}, contexto "
          f"{info.get('loaded_context_length')}) em {url}: CausalCoT {args.condition}, "
          f"reasoning {args.effort}, temperatura {args.temperature}, max_tokens {max_tokens}; "
          f"{len(rows)} selecionadas, {len(rows) - len(pending)} já feitas, "
          f"{len(pending)} pendentes; {args.parallel} em paralelo", flush=True)

    lock, failures = threading.Lock(), []
    with out_path.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(args.parallel) as pool:
        futures = {pool.submit(ask_local, row, url, args.model, args.condition, args.effort,
                               args.temperature, args.timeout, max_tokens): row
                   for row in pending}
        for count, future in enumerate(as_completed(futures), 1):
            qid = futures[future]["question_id"]
            try:
                record = future.result()
            except Exception as error:  # registra e segue; rodar de novo refaz só as falhas
                failures.append(qid)
                print(f"  [{count}/{len(pending)}] {qid}: ERRO {error}", flush=True)
                continue
            append_record(stream, lock, record)
            if count % 50 == 0 or count == len(pending):
                print(f"  [{count}/{len(pending)}]", flush=True)

    ids = {r["question_id"] for r in rows}
    records = [r for r in load_jsonl(out_path) if r["question_id"] in ids]
    summary = {"model": args.model, "url": url, "quantization": info.get("quantization"),
               "condition": args.condition, "effort": args.effort,
               "temperature": args.temperature, "max_tokens": list(max_tokens),
               "questoes_selecionadas": len(rows), "respondidas": len(records),
               "falhas": failures, **report(records, gold_by_id, total_dataset=len(all_rows))}
    summary.pop("custo", None)
    (args.output / f"{stem}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if failures:
        sys.exit(f"{len(failures)} falhas; rode de novo para refazê-las.")


if __name__ == "__main__":
    main()
