"""Avalia um modelo (destilado ou o original) nas 900 do CLadder pelo LM Studio.

Mesmo prompt do treino da destilação: só a pergunta (background + given_info + question,
o texto de cladder_900_questions.json), sem Steps e sem instrução Yes/No. Temperatura 0,
thinking nativo ligado (o <think> é o raciocínio aprendido; fica em "reasoning"), Yes/No
lido da resposta com parse_yes_no. Retoma pelo question_id.

    uv run python fine-tuning/avaliar_modelo_treinado.py --model lfm3-1.7b-causalcot --limit 30
    uv run python fine-tuning/avaliar_modelo_treinado.py --model lfm3-1.7b          # "antes"
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import threading

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "baseline_proprietary"))
from run_baseline import (append_record, load_jsonl, parse_temperature,  # noqa: E402
                          parse_yes_no, report, temperature_tag)
from run_baseline_local import DEFAULT_URL, chat_local, model_info  # noqa: E402


def ask(row, url, model, effort, temperature, timeout, max_tokens):
    content, finish, usage, data = chat_local(
        url, [{"role": "user", "content": row["question"]}],
        model, effort, temperature, timeout, max_tokens)
    thinking = usage.pop("thinking")
    return {"question_id": row["question_id"], "model": model, "effort": effort,
            "temperature": temperature, "max_tokens": max_tokens,
            "prediction": parse_yes_no(content), "raw": content, "reasoning": thinking,
            "finish_reason": finish, "resolved_model": data.get("model"), **usage}


def by_group(records, gold, key):
    hits, total = defaultdict(int), Counter()
    for r in records:
        g = gold[r["question_id"]]
        k = str(key(g))
        total[k] += 1
        hits[k] += r["prediction"] == g["answer"].lower()
    return {k: round(hits[k] / total[k], 4) for k in sorted(total)}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path,
                        default=ROOT / "baseline_proprietary/cladder_900_questions.json")
    parser.add_argument("--gold", type=Path, default=ROOT / "data/cladder_900.json")
    parser.add_argument("--output", type=Path, default=HERE / "resultados")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"LM Studio (padrão: {DEFAULT_URL})")
    parser.add_argument("--model", default="lfm3-1.7b-causalcot")
    parser.add_argument("--effort", default="default",
                        help="reasoning_effort; 'default' (padrão) não envia = thinking ligado")
    parser.add_argument("--temperature", type=parse_temperature, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=8000)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--limit", type=int, help="N questões igualmente espaçadas (todas as rungs)")
    args = parser.parse_args()
    url = args.url.rstrip("/")
    try:
        info = model_info(url, args.model)
    except RuntimeError as error:
        parser.exit(2, f"erro: {error}\n")

    rows = json.loads(args.questions.read_text(encoding="utf-8"))
    if args.limit:  # o arquivo é ordenado por rung; espaçar pega as três
        step = len(rows) / args.limit
        rows = [rows[int(i * step)] for i in range(args.limit)]
    gold = {r["question_id"]: r for r in json.loads(args.gold.read_text(encoding="utf-8"))}

    args.output.mkdir(parents=True, exist_ok=True)
    stem = (args.model.replace("/", "_") + ("" if args.effort == "default" else f"_{args.effort}")
            + temperature_tag(args.temperature))
    out_path = args.output / f"{stem}.jsonl"
    done = {r["question_id"] for r in load_jsonl(out_path)}
    pending = [r for r in rows if r["question_id"] not in done]
    print(f"{args.model} ({info.get('quantization')}, contexto {info.get('loaded_context_length')}) "
          f"em {url}: {len(rows)} questões, {len(rows) - len(pending)} já feitas, "
          f"{len(pending)} pendentes; reasoning {args.effort}; temperatura {args.temperature}; "
          f"max_tokens {args.max_tokens}", flush=True)

    lock, failures = threading.Lock(), []
    with out_path.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(args.parallel) as pool:
        futures = {pool.submit(ask, row, url, args.model, args.effort, args.temperature,
                               args.timeout, args.max_tokens): row for row in pending}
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
               "prompt": "só a pergunta", "effort": args.effort,
               "temperature": args.temperature, "max_tokens": args.max_tokens,
               "questoes": len(rows), "respondidas": len(records), "falhas": failures,
               **report(records, args.gold),
               "por_query_type": by_group(records, gold, lambda g: g["meta"]["query_type"])}
    summary.pop("custo_total", None)
    (args.output / f"{stem}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if failures:
        sys.exit(f"{len(failures)} falhas; rode de novo para refazê-las.")


if __name__ == "__main__":
    main()
