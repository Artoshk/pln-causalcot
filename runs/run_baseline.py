"""Baseline proprietário do CLadder (prompt direto, "vanilla"), seguindo o protocolo do artigo.

Envia cada questão de cladder_900_questions.json para o OpenRouter, sem prompt de sistema
nem CausalCoT, com temperatura 0 (CLadder §5.1) e resposta em texto livre: não há saída
estruturada. Depois da questão vai uma instrução de formato tirada da pergunta final do
CausalCoT do CLadder (Apêndice B.1), adaptada: YES_NO_INSTRUCTION. Sem ela, no piloto,
5 a 7 de 30 respostas não traziam Yes/No legível e o Haiku fazia CoT por conta própria.
O Yes/No é lido do texto (parse_yes_no) e o texto bruto fica gravado para conferência.
Retoma de onde parou e, no fim, compara com o gabarito. Cada combinação
modelo × esforço × temperatura grava em arquivo próprio.

Reasoning: desligado por padrão (--effort none), como no CausalCoT. Ligar --effort serve
para comparar um baseline com reasoning nativo contra o CausalCoT.

Tokens de saída: o limite é um corte do servidor, o modelo não o vê. Sem reasoning a
resposta pedida tem 1 palavra (3 a 5 tokens no piloto, com raras contas antes do Yes/No),
então o padrão é pequeno (256), o que também mantém baixa a reserva de crédito do OpenRouter. Com reasoning, os tokens de
raciocínio contam no limite, e o padrão sobe para 8000. Respostas cortadas aparecem em
"truncadas" no resumo.

Temperatura: o script consulta os provedores do modelo no OpenRouter e só segue se algum
aceitar `temperature`; com `provider.require_parameters` o pedido só vai a esses. Para
modelos que não aceitam (p.ex. openai/gpt-6.1-terra), é preciso optar explicitamente
por --temperature none, e isso fica registrado no nome do arquivo e no resumo.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
API = "https://openrouter.ai/api/v1/chat/completions"
ENDPOINTS_API = "https://openrouter.ai/api/v1/models/{model}/endpoints"
MODEL = "openai/gpt-6.1-terra"
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
# Adaptado de "Based on all the reasoning above, output one word to answer the initial
# question with just "Yes" or "No"." (CLadder, Apêndice B.1).
YES_NO_INSTRUCTION = 'Output one word to answer the question with just "Yes" or "No".'
# Sem reasoning; com qualquer esforço de reasoning vale REASONING_MAX_TOKENS. 256 e não
# menos: às vezes o modelo faz a conta antes do Yes/No (114 tokens no piloto do Haiku).
MAX_TOKENS = {"none": 256}
REASONING_MAX_TOKENS = 8000
ANSWER_RE = re.compile(r"\b(?:final\s+answer|answer)\b\W*(?:is\W*)?(yes|no)\b")
LAST_LINE_RE = re.compile(r"[\W_]*(yes|no)[\W_]*")


def default_max_tokens(effort, table=MAX_TOKENS, reasoning=REASONING_MAX_TOKENS):
    return table.get(effort, reasoning)


def parse_temperature(value):
    return None if value.lower() == "none" else float(value)


def temperature_tag(temperature):
    """Sufixo do arquivo: vazio para 0 (o protocolo do artigo), senão explícito."""
    if temperature == 0:
        return ""
    return "_tnone" if temperature is None else f"_t{temperature:g}"


def check_temperature(model, temperature, timeout=30):
    """Falha se nenhum provedor do modelo aceitar `temperature` (o pedido seria recusado)."""
    if temperature is None:
        return
    url = ENDPOINTS_API.format(model=urllib.parse.quote(model, safe="/"))
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            endpoints = json.load(response)["data"]["endpoints"]
    except (urllib.error.URLError, TimeoutError, KeyError, TypeError) as error:
        raise RuntimeError(f"não consegui listar os provedores de {model}: {error}") from error
    accepting = [e.get("provider_name") for e in endpoints
                 if "temperature" in (e.get("supported_parameters") or [])]
    if not accepting:
        raise RuntimeError(
            f"{model}: nenhum provedor no OpenRouter aceita `temperature`, então não dá para "
            f"rodar com temperatura {temperature:g} como no artigo. Use --temperature none para "
            "rodar sem fixar a temperatura (fica registrado no arquivo e no resumo).")
    print(f"{model}: temperatura {temperature:g} aceita por {', '.join(accepting)}", flush=True)


def parse_yes_no(text):
    """Yes/No de uma resposta livre; None quando não dá para decidir.

    Na ordem: a resposta começa por Yes/No (o formato pedido; aceita markdown e aspas em
    volta); a última linha não vazia é só Yes/No (conta seguida da resposta); a última
    ocorrência de "answer: yes/no" ou "the answer is no".
    """
    if not text or not text.strip():
        return None
    lowered = text.strip().lower()
    match = re.match(r"[\W_]*(yes|no)\b", lowered)
    if match:
        return match.group(1)
    match = LAST_LINE_RE.fullmatch(lowered.splitlines()[-1].strip())
    if match:
        return match.group(1)
    hits = ANSWER_RE.findall(lowered)
    return hits[-1] if hits else None


def retry_after(error, detail):
    """Espera pedida pelo OpenRouter (cabeçalho ou corpo do erro), limitada a 120 s."""
    value = error.headers.get("Retry-After") if error.headers else None
    if value is None:
        match = re.search(r'"Retry-After"\s*:\s*"?(\d+)', detail)
        value = match.group(1) if match else None
    try:
        return min(float(value), 120)
    except (TypeError, ValueError):
        return 30


def post(body, key, timeout, retries=6):
    request = urllib.request.Request(API, data=json.dumps(body).encode(), headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
        "X-Title": "CLadder baseline"})
    for attempt in range(retries + 1):
        wait = min(2 ** attempt, 60)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read().decode()[:500]
            # 402 por reserva de crédito dos pedidos em andamento passa sozinho; 402 por
            # falta de saldo não.
            in_flight = error.code == 402 and "in_flight" in detail
            if (error.code not in RETRY_STATUS and not in_flight) or attempt == retries:
                raise RuntimeError(f"OpenRouter HTTP {error.code}: {detail}") from error
            if in_flight:
                wait = retry_after(error, detail)
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == retries:
                raise RuntimeError(f"OpenRouter inacessível: {error}") from error
        time.sleep(wait)


def chat(messages, model, effort, temperature, key, timeout, max_tokens=None, provider=None):
    """Uma chamada de chat em texto livre. Devolve (texto, finish_reason, uso, resposta)."""
    body = {
        "model": model,
        "messages": messages,
        "reasoning": {"effort": effort, "exclude": True},
        # Só aceita provedores que respeitam todos os parâmetros enviados
        # (temperature e reasoning); nada é descartado em silêncio.
        "provider": {"require_parameters": True},
    }
    if provider:
        # Provedor fixo, sem fallback: todas as respostas da mesma quantização.
        body["provider"].update({"only": [provider], "allow_fallbacks": False})
    if temperature is not None:
        body["temperature"] = temperature
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    data = post(body, key, timeout)
    if "choices" not in data:
        raise RuntimeError(f"resposta sem choices: {json.dumps(data)[:500]}")
    choice = data["choices"][0]
    usage = data.get("usage") or {}
    return (choice["message"].get("content") or "", choice.get("finish_reason"), {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "cost": usage.get("cost"),
    }, data)


def build_prompt(row):
    return f"{row['question']}\n\n{YES_NO_INSTRUCTION}"


def ask(row, model, effort, temperature, key, timeout, max_tokens, provider=None):
    content, finish, usage, data = chat(
        [{"role": "user", "content": build_prompt(row)}],
        model, effort, temperature, key, timeout, max_tokens, provider)
    return {"question_id": row["question_id"], "model": model, "effort": effort,
            "temperature": temperature, "max_tokens": max_tokens,
            "provider_requested": provider,
            "prediction": parse_yes_no(content), "raw": content, "finish_reason": finish,
            "provider": data.get("provider"), "resolved_model": data.get("model"),
            "generation_id": data.get("id"), **usage}


def load_jsonl(path):
    """Lê o .jsonl de resultados. Uma interrupção brusca pode deixar a última linha
    incompleta: ela é descartada e cortada do arquivo, para o append seguinte não colar
    nela. question_id repetido é erro (o arquivo foi misturado)."""
    if not path.exists():
        return []
    records, end = [], 0
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            if line.strip():
                records.append(json.loads(line))
            end = stream.tell()
    if end != path.stat().st_size:
        with path.open("r+b") as stream:
            stream.truncate(end)
    ids = [r["question_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"question_id repetido em {path}")
    return records


def append_record(stream, lock, record):
    with lock:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def report(records, gold_path):
    gold = {r["question_id"]: r for r in json.loads(gold_path.read_text(encoding="utf-8"))}
    hits, totals = defaultdict(int), Counter()
    for rec in records:
        row = gold[rec["question_id"]]
        for group in ("total", f"rung {row['meta']['rung']}"):
            totals[group] += 1
            hits[group] += rec["prediction"] == row["answer"].lower()
    summary = {g: {"n": totals[g], "acertos": hits[g], "acuracia": hits[g] / totals[g]}
               for g in sorted(totals)}
    # None = resposta sem Yes/No legível; conta como erro (o texto fica em "raw").
    summary["predicoes"] = {str(k): v for k, v in Counter(r["prediction"] for r in records).items()}
    summary["sem_resposta_legivel"] = [r["question_id"] for r in records if r["prediction"] is None]
    summary["truncadas"] = [r["question_id"] for r in records if r.get("finish_reason") == "length"]
    summary["custo_total"] = sum(r.get("cost") or 0 for r in records)
    summary["reasoning_tokens_total"] = sum(r.get("reasoning_tokens") or 0 for r in records)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=HERE / "cladder_900_questions.json")
    parser.add_argument("--gold", type=Path, default=HERE.parent / "data/cladder_900.json")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--limit", type=int,
                        help="primeiras N questões (o arquivo é ordenado por rung: N<=300 é só rung 1)")
    parser.add_argument("--effort", default="none",
                        help="esforço de reasoning (padrão: none); use para comparar com o CausalCoT")
    parser.add_argument("--temperature", type=parse_temperature, default=0.0,
                        help="temperatura (padrão: 0, como no artigo); 'none' para não enviar")
    parser.add_argument("--max-tokens", type=int,
                        help=f"limite de saída (padrão: {MAX_TOKENS['none']} sem reasoning, "
                             f"{REASONING_MAX_TOKENS} com reasoning)")
    parser.add_argument("--provider",
                        help="provedor do OpenRouter, sem fallback (p.ex. deepinfra/fp8); "
                             "padrão: o roteamento do OpenRouter")
    args = parser.parse_args()
    if args.parallel <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("parallel e limit devem ser positivos")
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        parser.error("defina OPENROUTER_API_KEY")
    try:
        check_temperature(args.model, args.temperature)
    except RuntimeError as error:
        parser.exit(2, f"erro: {error}\n")

    effort = args.effort
    max_tokens = args.max_tokens or default_max_tokens(effort)
    rows = json.loads(args.questions.read_text(encoding="utf-8"))[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    stem = (args.model.replace("/", "_") + ("" if effort == "none" else f"_{effort}")
            + temperature_tag(args.temperature)
            + ("" if not args.provider else "_" + args.provider.replace("/", "_")))
    out_path = args.output / f"{stem}.jsonl"
    done = {r["question_id"] for r in load_jsonl(out_path)}
    pending = [r for r in rows if r["question_id"] not in done]
    print(f"{args.model}: {len(rows)} questões, {len(done)} já feitas, {len(pending)} pendentes; "
          f"{args.parallel} em paralelo; reasoning {effort}; temperatura {args.temperature}; "
          f"max_tokens {max_tokens}; provedor {args.provider or 'roteamento do OpenRouter'}",
          flush=True)

    lock, failures = threading.Lock(), []
    with out_path.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(args.parallel) as pool:
        futures = {pool.submit(ask, row, args.model, effort, args.temperature, key, args.timeout,
                               max_tokens, args.provider): row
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
    summary = {"model": args.model, "effort": effort, "temperature": args.temperature,
               "max_tokens": max_tokens, "provider": args.provider, "questoes": len(rows), "respondidas": len(records),
               "falhas": failures, **report(records, args.gold)}
    (args.output / f"{stem}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if failures:
        sys.exit(f"{len(failures)} falhas; rode de novo para refazê-las.")


if __name__ == "__main__":
    main()
