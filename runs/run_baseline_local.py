"""Baseline do CLadder (prompt direto, "vanilla") com um modelo generativo servido pelo LM Studio.

Mesmo protocolo de run_baseline.py (OpenRouter): sem prompt de sistema nem CausalCoT,
temperatura 0 (CLadder §5.1), resposta em texto livre seguida de YES_NO_INSTRUCTION, Yes/No
lido do texto com parse_yes_no. Prompt, parser, retomada e relatório vêm de run_baseline.py,
então os resultados são comparáveis aos do luna/haiku.

Reasoning: modelos como o lfm3 raciocinam por conta própria. No LM Studio,
`reasoning_effort: "none"` desliga isso (testado com lfm3-1.7b: 0 reasoning_tokens), e é o
padrão aqui, como no baseline do OpenRouter. --effort default não envia o parâmetro (o
modelo raciocina como quiser); low/medium/high são repassados ao LM Studio. O texto do
raciocínio, quando houver, fica gravado em "reasoning".
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import threading
import time
import urllib.error
import urllib.request

from run_baseline import (HERE, MAX_TOKENS, REASONING_MAX_TOKENS, append_record, build_prompt,
                          default_max_tokens, load_jsonl, parse_temperature, parse_yes_no,
                          report, temperature_tag)

DEFAULT_URL = "http://192.168.100.23:1234"
MODEL = "lfm3-1.7b"


def model_info(url, model):
    """Metadados do modelo no LM Studio; falha se o servidor não responde ou o modelo não é LLM."""
    try:
        with urllib.request.urlopen(f"{url}/api/v0/models/{model}", timeout=10) as response:
            info = json.load(response)
    except (urllib.error.URLError, TimeoutError) as error:
        raise RuntimeError(f"LM Studio inacessível em {url}: {error}") from error
    if info.get("type") not in ("llm", "vlm"):
        raise RuntimeError(f"{model} não é um modelo generativo no LM Studio: {info}")
    return info


def post(url, body, timeout, retries=3):
    request = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read().decode()[:500]
            if error.code < 500 or attempt == retries:
                raise RuntimeError(f"LM Studio HTTP {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == retries:
                raise RuntimeError(f"LM Studio inacessível: {error}") from error
        time.sleep(2 ** attempt)


def chat_local(url, messages, model, effort, temperature, timeout, max_tokens):
    """Uma chamada de chat no LM Studio, no formato de run_baseline.chat:
    (texto, finish_reason, uso, resposta). O uso inclui o raciocínio nativo ("thinking")."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens}
    if temperature is not None:
        body["temperature"] = temperature
    if effort != "default":
        body["reasoning_effort"] = effort
    data = post(url, body, timeout)
    if "choices" not in data:
        raise RuntimeError(f"resposta sem choices: {json.dumps(data)[:500]}")
    choice = data["choices"][0]
    message = choice["message"]
    usage = data.get("usage") or {}
    return (message.get("content") or "", choice.get("finish_reason"), {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "cost": 0,
        "thinking": message.get("reasoning_content") or None,
    }, data)


def ask(row, url, model, effort, temperature, timeout, max_tokens):
    content, finish, usage, data = chat_local(
        url, [{"role": "user", "content": build_prompt(row)}],
        model, effort, temperature, timeout, max_tokens)
    thinking = usage.pop("thinking")
    return {"question_id": row["question_id"], "model": model, "effort": effort,
            "temperature": temperature, "max_tokens": max_tokens,
            "prediction": parse_yes_no(content), "raw": content, "reasoning": thinking,
            "finish_reason": finish, "resolved_model": data.get("model"), **usage}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=HERE / "cladder_900_questions.json")
    parser.add_argument("--gold", type=Path, default=HERE.parent / "data/cladder_900.json")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"LM Studio (padrão: {DEFAULT_URL})")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--parallel", type=int, default=4,
                        help="requisições simultâneas (Parallel do modelo no LM Studio)")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--limit", type=int,
                        help="primeiras N questões (o arquivo é ordenado por rung: N<=300 é só rung 1)")
    parser.add_argument("--effort", default="none",
                        help="reasoning_effort (padrão: none = sem raciocínio); 'default' não envia")
    parser.add_argument("--temperature", type=parse_temperature, default=0.0,
                        help="temperatura (padrão: 0, como no artigo); 'none' para não enviar")
    parser.add_argument("--max-tokens", type=int,
                        help=f"limite de saída (padrão: {MAX_TOKENS['none']} sem reasoning, "
                             f"{REASONING_MAX_TOKENS} com reasoning)")
    args = parser.parse_args()
    if args.parallel <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("parallel e limit devem ser positivos")
    url = args.url.rstrip("/")
    try:
        info = model_info(url, args.model)
    except RuntimeError as error:
        parser.exit(2, f"erro: {error}\n")

    effort = args.effort
    max_tokens = args.max_tokens or default_max_tokens(effort)
    rows = json.loads(args.questions.read_text(encoding="utf-8"))[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    stem = ("lmstudio_" + args.model.replace("/", "_")
            + ("" if effort == "none" else f"_{effort}") + temperature_tag(args.temperature))
    out_path = args.output / f"{stem}.jsonl"
    done = {r["question_id"] for r in load_jsonl(out_path)}
    pending = [r for r in rows if r["question_id"] not in done]
    print(f"{args.model} ({info.get('quantization')}, {info.get('state')}) em {url}: "
          f"{len(rows)} questões, {len(done)} já feitas, {len(pending)} pendentes; "
          f"{args.parallel} em paralelo; reasoning {effort}; temperatura {args.temperature}; "
          f"max_tokens {max_tokens}", flush=True)

    lock, failures = threading.Lock(), []
    with out_path.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(args.parallel) as pool:
        futures = {pool.submit(ask, row, url, args.model, effort, args.temperature, args.timeout,
                               max_tokens): row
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
               "effort": effort, "temperature": args.temperature, "max_tokens": max_tokens,
               "questoes": len(rows), "respondidas": len(records), "falhas": failures,
               **report(records, args.gold)}
    summary.pop("custo_total", None)
    (args.output / f"{stem}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if failures:
        sys.exit(f"{len(failures)} falhas; rode de novo para refazê-las.")


if __name__ == "__main__":
    main()
