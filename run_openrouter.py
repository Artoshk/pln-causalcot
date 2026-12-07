"""CLadder com o modelo de decisão proprietário Jev (TypeSafe) via OpenRouter.

Usa o mesmo prompt, retomada e relatório de run_cladder.py; só muda a chamada.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

from run_cladder import build_input, load_data, run_model

API = "https://openrouter.ai/api"
MODELS = ("typesafe/jev-1.14",)
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


def post(path, body, key, timeout, retries=6):
    request = urllib.request.Request(f"{API}{path}", data=json.dumps(body).encode(), headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
        "X-Title": "CLadder"})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read().decode()[:500]
            if error.code not in RETRY_STATUS or attempt == retries:
                raise RuntimeError(f"OpenRouter HTTP {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == retries:
                raise RuntimeError(f"OpenRouter inacessível: {error}") from error
        time.sleep(min(2 ** attempt, 60))


def decide(model, row, condition, key, timeout):
    # API alpha de decisões: `state` (texto) e `questions` como objeto nomeado.
    # O tipo `noul` devolve P(yes) em [0, 1], arredondado a 2 casas.
    data = post("/alpha/decisions", {
        "model": model, "state": build_input(row, condition),
        "questions": {"answer": {"type": "noul", "instructions": row["question"]}}},
        key, timeout)
    p_yes = data["answers"]["answer"]["noul"]
    usage = data.get("usage", {})
    return {"prediction": "yes" if p_yes >= 0.5 else "no",
            "probabilities": {"no": 1 - p_yes, "yes": p_yes},
            "input_tokens": usage.get("input_tokens"), "cost": usage.get("cost"),
            "resolved_model": data.get("model"), "generation_id": data.get("id")}


def model_info(model):
    with urllib.request.urlopen(f"{API}/v1/models/{model}/endpoints", timeout=30) as response:
        info = json.load(response)["data"]
    if info["architecture"]["output_modalities"] != ["decisions"]:
        raise RuntimeError(f"{model} não é um modelo de decisão: {info['architecture']}")
    return {key: info[key] for key in ("id", "name", "created", "architecture", "endpoints")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/cladder_900.json"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--condition", choices=("explicit", "implicit"), default="explicit",
                        help="Rung-Explicit (baseline do artigo) ou Rung-Implicit.")
    parser.add_argument("--parallel", type=int, default=8,
                        help="Requisições simultâneas por modelo.")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.parallel <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("parallel e limit devem ser positivos")
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        parser.error("defina OPENROUTER_API_KEY")
    rows = load_data(args.data, args.limit)
    print(f"Questões: {len(rows)}; rung: {dict(Counter(r['meta']['rung'] for r in rows))}", flush=True)
    models = list(dict.fromkeys(args.models))
    with ThreadPoolExecutor(len(models)) as pool:
        futures = [pool.submit(
            run_model, model, rows, args,
            call=lambda row, model=model: decide(model, row, args.condition, key, args.timeout),
            environment=lambda model=model: {"api": API, "parallel": args.parallel,
                                             **model_info(model)})
            for model in models]
        for future in futures:
            future.result()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError) as error:
        sys.exit(f"Erro: {error}")
