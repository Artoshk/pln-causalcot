"""CLadder com os modelos de decisão Kev (kev-4b, kev-9b) servidos pelo LM Studio."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import sys
import time
import urllib.error
import urllib.request

MODELS = ("kev-0.8b", "kev-4b", "kev-9b")


def wsl_gateway():
    """IP do Windows visto pelo WSL (rota padrão); muda após reiniciar."""
    try:
        for line in Path("/proc/net/route").read_text().splitlines()[1:]:
            fields = line.split()
            if fields[1] == "00000000":
                return socket.inet_ntoa(struct.pack("<L", int(fields[2], 16)))
    except (OSError, IndexError, ValueError):
        pass
    return "localhost"


DEFAULT_URL = os.environ.get("LMSTUDIO_URL", f"http://{wsl_gateway()}:1234")
PROMPT_VERSION = 2
RUNG_NAMES = {1: "Association", 2: "Intervention", 3: "Counterfactual"}

# Artigo XAI, Fig. 6: cabeçalho da condição Rung-Explicit.
GUIDANCE_HEADER = (
    "Answer the following question using Pearl's Structural Causal Model (SCM) framework "
    "and the Ladder of Causation. This is a {rung_name} query (Rung {rung} of the Ladder of "
    "Causation). The rung is already provided; skip rung identification and directly apply "
    "the corresponding causal method. Apply the corresponding level of causal reasoning to "
    "arrive at the answer.")

# Artigo XAI, Fig. 5 (igual a prompt_mapeamento.txt).
MAPPING_RULEBOOK = """### Mapping Rulebook
1. Identify every distinct variable named in the background text. You must reuse the exact count—no hidden or invented nodes.
2. Assign canonical labels:
   - `X`: the intervention/treatment cause under study.
   - `Y`: the ultimate outcome/effect.
   - `V1`: only if there is a common cause of both X and Y (confounder).
   - `V2`: only if there is a mediator on the path from X to Y.
   - `V3`: only if there is a collider that is an effect of X and/or Y.
3. Each canonical label must map to exactly one textual variable, and vice-versa.
4. Graph edges may only connect the canonical labels and must reflect the stated causal directed relations. No edge may reference a variable absent from the background."""

# Step 1: template do experimento (prompt_mapeamento.txt). Steps 2-6: CausalCoT,
# CLadder Apêndice B.1. Step 2 explícito: artigo XAI, Fig. 6.
STEP_1 = (
    "Step 1) Extract the causal graph: Use the canonical mapping provided here: "
    "{mapping_details}. Start by writing it exactly as `Mapping: ...` and keep only the "
    "canonical labels (X, Y, V1, V2, V3). Immediately after that line, describe the causal "
    "graph with edges denoted in \"var1 -> var2\" format, ensuring every node is one of the "
    "canonical labels.")
STEP_2_EXPLICIT = (
    "Step 2) Apply the provided rung information: This is a {rung_name} query (Rung {rung} "
    "of the Ladder of Causation). Briefly explain why this rung applies, then skip rung "
    "identification and use the appropriate causal reasoning tools.")
STEPS_3_TO_6 = (
    "Step 3) Formalize the query: Translate the query into its formal mathematical expression "
    "based on its type, utilizing the \"do(·)\" notation or counterfactual notations as needed.\n"
    "Step 4) Gather all relevant data: Extract all the available data. Your answer should "
    "contain nothing but marginal probabilities and conditional probabilities in the form "
    "\"P(...)=...\" or \"P(...|...)=...\", each probability being separated by a semicolon. "
    "Stick to the previously mentioned denotations for the variables.\n"
    "Step 5) Deduce the estimand using causal inference: Given all the information above, "
    "deduce the estimand using skills such as do-calculus, counterfactual prediction, and the "
    "basics of probabilities. Answer step by step.\n"
    "Step 6) Calculate the estimand: Insert the relevant data in Step 4 into the estimand, "
    "perform basic arithmetic calculations, and derive the final answer. There is an "
    "identifiable answer. Answer step by step.")


def build_input(row, condition):
    """Prompt do artigo (Fig. 5/6). Gabarito, reasoning e gold_graph não entram."""
    rung = row["meta"]["rung"]
    fields = {"rung": rung, "rung_name": RUNG_NAMES[rung],
              "mapping_details": row["mapping_details"]}
    steps = [STEP_1.format(**fields)]
    if condition == "explicit":
        steps.append(STEP_2_EXPLICIT.format(**fields))
    steps.append(STEPS_3_TO_6)
    parts = [GUIDANCE_HEADER.format(**fields)] if condition == "explicit" else []
    parts += [MAPPING_RULEBOOK,
              f"{row['background']} {row['given_info']} {row['question']}",
              "Guidance: Address the question by following the steps below:\n" + "\n".join(steps)]
    return "\n\n".join(parts)


def decide(url, model, row, condition, timeout):
    body = {"model": model, "input": build_input(row, condition),
            "questions": [{"name": "answer", "type": "predicate",
                           "instructions": row["question"]}]}
    request = urllib.request.Request(f"{url}/v1/decisions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"LM Studio HTTP {error.code}: {error.read().decode()[:500]}") from error
    p_yes = data["answers"][0]["probability"]
    return {"prediction": "yes" if p_yes >= 0.5 else "no",
            "probabilities": {"no": 1 - p_yes, "yes": p_yes},
            "input_tokens": data.get("usage", {}).get("input_tokens")}


def model_info(url, model):
    try:
        with urllib.request.urlopen(f"{url}/api/v0/models/{model}", timeout=10) as response:
            info = json.load(response)
    except (urllib.error.URLError, TimeoutError) as error:
        raise RuntimeError(f"LM Studio inacessível em {url}: {error}") from error
    if info.get("type") != "decision":
        raise RuntimeError(f"{model} não é um modelo de decisão no LM Studio: {info}")
    return info


def load_data(path, limit=None):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Dataset deve ser uma lista não vazia.")
    ids = set()
    for row in rows:
        for key in ("background", "given_info", "question", "answer", "mapping_details"):
            if not isinstance(row.get(key), str):
                raise ValueError(f"Campo ausente/inválido: {key}")
        if row["question_id"] in ids or row["answer"].lower() not in ("yes", "no"):
            raise ValueError("question_id duplicado ou gabarito inválido.")
        ids.add(row["question_id"])
    return rows[:limit] if limit else rows


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def read_predictions(path):
    if not path.exists():
        return []
    # Um processo interrompido pode deixar a última linha incompleta.
    records, end = [], 0
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            records.append(json.loads(line))
            end = stream.tell()
    with path.open("r+b") as stream:
        stream.truncate(end)
    ids = [r["question_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Predições duplicadas em {path}")
    return records


def metrics(records):
    n = len(records)
    correct = sum(r["correct"] for r in records)
    return {"n": n, "correct": correct, "accuracy": correct / n if n else None,
            "mean_p_yes": sum(r["probabilities"]["yes"] for r in records) / n if n else None}


def report(directory, records, requested):
    result = {"requested": requested, "complete": len(records) == requested, **metrics(records)}
    for field in ("rung", "query_type", "graph_id"):
        result[f"by_{field}"] = {
            str(value): metrics([r for r in records if r[field] == value])
            for value in sorted({r[field] for r in records}, key=str)}
    write_json(directory / "report.json", result)


def run_model(model, rows, args, call=None, environment=None):
    """call(row) -> predição; environment() -> metadados. Padrão: LM Studio."""
    call = call or (lambda row: decide(args.url, model, row, args.condition, args.timeout))
    environment = environment or (lambda: {"url": args.url, "parallel": args.parallel,
                                           **model_info(args.url, model)})
    directory = args.output / args.condition / model
    directory.mkdir(parents=True, exist_ok=True)
    config = {"model": model, "condition": args.condition, "prompt_version": PROMPT_VERSION,
              "dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
              "question_ids": [r["question_id"] for r in rows]}
    config_path = directory / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Configuração diferente em {directory}. Use outro --output.")
    write_json(config_path, config)
    records = read_predictions(directory / "predictions.jsonl")
    if not {r["question_id"] for r in records} <= set(config["question_ids"]):
        raise ValueError("Predições existentes não pertencem à seleção solicitada.")
    done = {r["question_id"] for r in records}
    pending = [r for r in rows if r["question_id"] not in done]
    if not pending:
        report(directory, records, len(rows))
        print(f"{model}: já concluído ({len(records)} questões).", flush=True)
        return
    write_json(directory / "environment.json", environment())

    def evaluate(row):
        begin = time.perf_counter()
        prediction = call(row)
        answer = row["answer"].lower()
        return {"question_id": row["question_id"], "model": model, "answer": answer,
                **prediction, "correct": prediction["prediction"] == answer,
                **{key: row["meta"][key] for key in ("rung", "query_type", "graph_id")},
                "seconds": time.perf_counter() - begin}

    # Requisições simultâneas; só esta thread escreve no arquivo, na ordem de conclusão.
    with (directory / "predictions.jsonl").open("a", encoding="utf-8") as stream, \
            ThreadPoolExecutor(args.parallel) as pool:
        futures = [pool.submit(evaluate, row) for row in pending]
        for future in as_completed(futures):
            try:
                result = future.result()
            except BaseException:
                for other in futures:
                    other.cancel()
                raise
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            records.append(result)
            if len(records) % 25 == 0 or len(records) == len(rows):
                report(directory, records, len(rows))
                print(f"{model}: {len(records)}/{len(rows)} "
                      f"acurácia={metrics(records)['accuracy']:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/cladder_900.json"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--condition", choices=("explicit", "implicit"), default="explicit",
                        help="Rung-Explicit (baseline do artigo) ou Rung-Implicit.")
    parser.add_argument("--url", default=DEFAULT_URL, help="LM Studio (ou env LMSTUDIO_URL).")
    parser.add_argument("--parallel", type=int, default=4,
                        help="Requisições simultâneas por modelo (Parallel do LM Studio).")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--prepare-only", action="store_true",
                        help="Exporta as entradas sem chamar o LM Studio.")
    args = parser.parse_args()
    if args.parallel <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("parallel e limit devem ser positivos")
    args.url = args.url.rstrip("/")
    rows = load_data(args.data, args.limit)
    print(f"Questões: {len(rows)}; rung: {dict(Counter(r['meta']['rung'] for r in rows))}", flush=True)
    if args.prepare_only:
        directory = args.output / args.condition
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "prepared_inputs.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps({"question_id": row["question_id"],
                    "input": build_input(row, args.condition),
                    "instructions": row["question"]}, ensure_ascii=False) + "\n")
        print("Entradas preparadas. Nenhuma chamada ao LM Studio.", flush=True)
        return
    # Os modelos rodam simultaneamente; cada um com --parallel requisições em voo.
    models = list(dict.fromkeys(args.models))
    with ThreadPoolExecutor(len(models)) as pool:
        for future in [pool.submit(run_model, model, rows, args) for model in models]:
            future.result()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError) as error:
        sys.exit(f"Erro: {error}")
