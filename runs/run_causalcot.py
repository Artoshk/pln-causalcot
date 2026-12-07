"""CausalCoT no CLadder via OpenRouter, seguindo o protocolo dos artigos CLadder e XAI.

Cada questão de data/cladder_900.json usa duas chamadas, como no CLadder (§4 e Apêndice B.1):

1. O prompt do artigo XAI (Figs. 5/6: Guidance Header no Rung-Explicit, Mapping Rulebook,
   cenário + pergunta e os Steps do CausalCoT, de run_cladder.build_input). O modelo
   responde aos passos em texto livre.
2. A conversa continua com a resposta anterior e a pergunta final do CLadder:
   "Based on all the reasoning above, output one word to answer the initial question
   with just "Yes" or "No"." O Yes/No sai dessa resposta.

Temperatura 0 (CLadder §5.1) e sem saída estruturada. O grafo é extraído do texto do
Step 1 como no artigo XAI (§4.1): a linha `Mapping: ...` escrita pelo modelo vira um
dicionário nome→rótulo, e cada aresta "A -> B" é traduzida para os rótulos canônicos.

Retoma de onde parou pelo question_id, calcula acurácia, SHD, matriz Grafo × Resposta
e projeta o custo para as 900 questões.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_cladder import build_input  # noqa: E402
from run_baseline import (  # noqa: E402
    append_record, chat, check_temperature, default_max_tokens, load_jsonl, parse_temperature,
    parse_yes_no, temperature_tag)

MODEL = "openai/gpt-6.1-terra"
# CLadder, Apêndice B.1: segunda pergunta, feita depois da resposta aos passos.
FINAL_QUESTION = ('Based on all the reasoning above, output one word to answer the initial '
                  'question with just "Yes" or "No".')
# Limite de saída da 1ª chamada (os passos). A 2ª (uma palavra) usa o do baseline.
STEPS_MAX_TOKENS = {"none": 4000}
STEPS_REASONING_MAX_TOKENS = 16000
LABELS = ("X", "Y", "V1", "V2", "V3")
# Títulos de passo só no início da linha: "I will follow Step 1 through Step 6" não conta.
STEP1_HEAD = re.compile(r"^[\W_]*step\s*1\b", re.IGNORECASE | re.MULTILINE)
OTHER_HEAD = re.compile(r"^[\W_]*step\s*[2-6]\b", re.IGNORECASE | re.MULTILINE)
MAPPING_RE = re.compile(r"mapping\s*:\s*([^\n]*)", re.IGNORECASE)
ARROW_RE = re.compile(r"\s*(->|→|⟶|<-|←)\s*")
FORWARD = {"->", "→", "⟶"}
PAREN_RE = re.compile(r"\([^)]*\)")
BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
NODE_STRIP = "*_`\"'[]{}.:;-–—•· \t"
MAX_NODE_WORDS = 5   # o maior nome de variável nas 900 questões tem 5 palavras


def clean(text):
    return BULLET_RE.sub("", text).strip(NODE_STRIP)


def step1_section(text):
    """Do título do Step 1 até o título do passo seguinte. Sem título de Step 1, do início
    do texto até o primeiro título de outro passo."""
    head = STEP1_HEAD.search(text)
    start = head.end() if head else 0
    following = OTHER_HEAD.search(text, start)
    return text[start:following.start() if following else len(text)]


def parse_mapping(text):
    """`Mapping: X=husband (treatment); Y=alarm clock` -> {"husband": "X", "alarm clock": "Y"}."""
    match = MAPPING_RE.search(text)
    if not match:
        return {}
    names = {}
    for item in re.split(r"[;,]", PAREN_RE.sub("", match.group(1))):
        label, sep, name = item.partition("=")
        label, name = clean(label).upper(), clean(name).lower()
        if sep and label in LABELS and name:
            names[name] = label
    return names


def to_node(raw, names):
    """Rótulo canônico, nome não mapeado (conta como erro no SHD) ou None se for prosa."""
    text = clean(raw.rsplit(":", 1)[-1])   # "Edges: X" -> "X"
    if text.upper() in LABELS:
        return text.upper()
    if text.lower() in names:
        return names[text.lower()]
    words = text.split()
    # Prosa: frase longa ou rótulo canônico no meio de uma frase ("on the path X").
    if not words or len(words) > MAX_NODE_WORDS or any(clean(w).upper() in LABELS for w in words):
        return None
    return text


def parse_edges(text, names=None):
    """Arestas "A -> B", "A <- B" e cadeias "A -> B -> C", traduzidas pelo Mapping do modelo.

    Ignora a linha do Mapping, comentários entre parênteses e trechos em prosa (que só
    citam caminhos, como "X -> V2 -> Y is a mediated path"). Um nome que não é rótulo nem
    está no Mapping continua como texto e conta como erro no SHD: o artigo XAI (§4.1)
    pontua o grafo contra o próprio mapeamento declarado pelo modelo.
    """
    names = names or {}
    edges = set()
    text = PAREN_RE.sub("", MAPPING_RE.sub("", text))
    for line in text.splitlines():
        for piece in re.split(r"[,;]|\band\b", line):
            parts = ARROW_RE.split(piece)
            if len(parts) < 3:
                continue
            nodes = [to_node(p, names) for p in parts[0::2]]
            if None in nodes:
                continue
            for a, arrow, b in zip(nodes, parts[1::2], nodes[1:]):
                edges.add((a, b) if arrow in FORWARD else (b, a))
    return edges


def extract_graph(reasoning):
    """Mapping e arestas do Step 1."""
    step1 = step1_section(reasoning)
    names = parse_mapping(step1) or parse_mapping(reasoning)
    return names, parse_edges(step1, names)


def shd(pred_edges, gold_edges):
    """Structural Hamming Distance: adição, remoção ou inversão de aresta = 1 edição."""
    missing = gold_edges - pred_edges
    extra = pred_edges - gold_edges
    reversals = sum(1 for a, b in missing if (b, a) in extra)
    return len(missing) + len(extra) - reversals


def edge_f1(pred_edges, gold_edges):
    tp = len(pred_edges & gold_edges)
    if tp == 0:
        return 1.0 if (not pred_edges and not gold_edges) else 0.0
    p = tp / len(pred_edges)
    r = tp / len(gold_edges)
    return 2 * p * r / (p + r)


def select_rows(rows, limit=None, per_rung=None):
    if per_rung is not None:
        selected = []
        for rung in (1, 2, 3):
            sub = [r for r in rows if r["meta"]["rung"] == rung]
            n = min(per_rung, len(sub))
            step = len(sub) / n
            selected.extend(sub[int(i * step)] for i in range(n))
        return selected
    return rows[:limit] if limit is not None else rows


def ask(row, model, condition, effort, temperature, key, timeout, max_tokens, call=None):
    """max_tokens = (limite da 1ª chamada, limite da 2ª). `call(messages, max_tokens)`
    troca o OpenRouter por outro servidor (run_causalcot_local.py usa o LM Studio)."""
    if call is None:
        def call(messages, limit):
            return chat(messages, model, effort, temperature, key, timeout, limit)
    messages = [{"role": "user", "content": build_input(row, condition)}]
    reasoning, finish1, usage1, data1 = call(messages, max_tokens[0])
    if not reasoning.strip():
        raise RuntimeError(f"1ª chamada sem texto (finish_reason={finish1})")
    messages += [{"role": "assistant", "content": reasoning},
                 {"role": "user", "content": FINAL_QUESTION}]
    final, finish2, usage2, data2 = call(messages, max_tokens[1])

    names, pred_edges = extract_graph(reasoning)
    gold_edges = parse_edges(row["gold_graph"])
    return {
        "question_id": row["question_id"],
        "model": model,
        "condition": condition,
        "effort": effort,
        "temperature": temperature,
        "max_tokens": list(max_tokens),
        "prediction": parse_yes_no(final),
        "pred_mapping": {label: name for name, label in names.items()},
        "pred_edges": sorted(f"{a}->{b}" for a, b in pred_edges),
        "gold_edges": sorted(f"{a}->{b}" for a, b in gold_edges),
        "shd": shd(pred_edges, gold_edges),
        "edge_f1": edge_f1(pred_edges, gold_edges),
        "reasoning": reasoning,
        "final": final,
        "finish_reason": [finish1, finish2],
        "provider": [data1.get("provider"), data2.get("provider")],
        "resolved_model": data1.get("model"),
        "generation_id": [data1.get("id"), data2.get("id")],
        "calls": [usage1, usage2],
        # Totais das duas chamadas (a 2ª reenvia o prompt e a resposta da 1ª).
        **{field: sum(u.get(field) or 0 for u in (usage1, usage2))
           for field in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "cost")},
    }


def report(records, gold_by_id, total_dataset=900):
    hits, totals = defaultdict(int), Counter()
    matrix = Counter()
    for rec in records:
        row = gold_by_id[rec["question_id"]]
        ans_ok = rec["prediction"] == row["answer"].lower()
        graph_ok = rec["shd"] == 0
        for group in ("total", f"rung {row['meta']['rung']}"):
            totals[group] += 1
            hits[group] += ans_ok
        if graph_ok and ans_ok:
            matrix["grafo_certo_resp_certa"] += 1
        elif graph_ok and not ans_ok:
            matrix["grafo_certo_resp_errada"] += 1
        elif not graph_ok and ans_ok:
            matrix["grafo_errado_resp_certa"] += 1
        else:
            matrix["ambos_errados"] += 1

    n = len(records)
    summary = {g: {"n": totals[g], "acertos": hits[g], "acuracia": hits[g] / totals[g]}
               for g in sorted(totals)}
    # None = 2ª resposta sem Yes/No legível; conta como erro (o texto fica em "final").
    summary["predicoes"] = {str(k): v for k, v in Counter(r["prediction"] for r in records).items()}
    summary["sem_resposta_legivel"] = [r["question_id"] for r in records if r["prediction"] is None]
    summary["sem_mapping"] = [r["question_id"] for r in records if not r["pred_mapping"]]
    summary["truncadas"] = [r["question_id"] for r in records if "length" in r["finish_reason"]]
    summary["grafo"] = {
        "exato_n": sum(r["shd"] == 0 for r in records),
        "exato_taxa": sum(r["shd"] == 0 for r in records) / n if n else None,
        "shd_media": sum(r["shd"] for r in records) / n if n else None,
        "edge_f1_medio": sum(r["edge_f1"] for r in records) / n if n else None,
        "matriz_grafo_resposta": dict(matrix),
    }
    cost_total = sum(r.get("cost") or 0 for r in records)
    cost_avg = cost_total / n if n else 0
    prompt_avg = sum(r.get("prompt_tokens") or 0 for r in records) / n if n else 0
    comp_avg = sum(r.get("completion_tokens") or 0 for r in records) / n if n else 0
    summary["tokens"] = {
        "prompt_medio": round(prompt_avg, 1),
        "completion_medio": round(comp_avg, 1),
        "completion_min": min((r.get("completion_tokens") or 0) for r in records) if n else None,
        "completion_max": max((r.get("completion_tokens") or 0) for r in records) if n else None,
        "reasoning_tokens_total": sum(r.get("reasoning_tokens") or 0 for r in records),
    }
    summary["custo"] = {
        "total_executado": round(cost_total, 6),
        "medio_por_questao": round(cost_avg, 6),
        "estimado_900": round(cost_avg * total_dataset, 4),
        "estimado_restante": round(cost_avg * max(total_dataset - n, 0), 4),
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold", type=Path, default=HERE.parent / "data/cladder_900.json")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--condition", choices=("implicit", "explicit"), default="implicit",
                        help="Rung-Implicit (padrão) ou Rung-Explicit.")
    parser.add_argument("--effort", default="none",
                        help="Esforço de reasoning (padrão: none).")
    parser.add_argument("--temperature", type=parse_temperature, default=0.0,
                        help="Temperatura (padrão: 0, como no artigo); 'none' para não enviar.")
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--max-tokens", type=int,
                        help=f"Limite de saída da 1ª chamada (padrão: {STEPS_MAX_TOKENS['none']} "
                             f"sem reasoning, {STEPS_REASONING_MAX_TOKENS} com reasoning). A 2ª "
                             "usa o padrão do baseline. Respostas cortadas aparecem em "
                             "'truncadas' no resumo.")
    parser.add_argument("--timeout", type=float, default=300)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--limit", type=int, help="Primeiras N questões do dataset.")
    group.add_argument("--per-rung", type=int,
                       help="N questões igualmente espaçadas por rung (ex.: 10 -> 30 questões).")
    args = parser.parse_args()
    if args.parallel <= 0:
        parser.error("parallel deve ser positivo")
    if args.limit is not None and args.limit <= 0:
        parser.error("limit deve ser positivo")
    if args.per_rung is not None and args.per_rung <= 0:
        parser.error("per-rung deve ser positivo")
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        parser.error("defina OPENROUTER_API_KEY")
    try:
        check_temperature(args.model, args.temperature)
    except RuntimeError as error:
        parser.exit(2, f"erro: {error}\n")

    max_tokens = (args.max_tokens or default_max_tokens(
                      args.effort, STEPS_MAX_TOKENS, STEPS_REASONING_MAX_TOKENS),
                  default_max_tokens(args.effort))
    all_rows = json.loads(args.gold.read_text(encoding="utf-8"))
    gold_by_id = {r["question_id"]: r for r in all_rows}
    rows = select_rows(all_rows, limit=args.limit, per_rung=args.per_rung)

    args.output.mkdir(parents=True, exist_ok=True)
    stem = (f"{args.model.replace('/', '_')}_causalcot_{args.condition}"
            + ("" if args.effort == "none" else f"_{args.effort}")
            + temperature_tag(args.temperature))
    out_path = args.output / f"{stem}.jsonl"
    existing = load_jsonl(out_path)
    done = {r["question_id"] for r in existing}
    pending = [r for r in rows if r["question_id"] not in done]
    print(f"{args.model} (CausalCoT {args.condition}, reasoning={args.effort}, "
          f"temperatura={args.temperature}): {len(rows)} selecionadas, "
          f"{len(rows) - len(pending)} já feitas, {len(pending)} pendentes; "
          f"{args.parallel} em paralelo", flush=True)

    lock, failures = threading.Lock(), []
    with out_path.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(args.parallel) as pool:
        futures = {pool.submit(ask, row, args.model, args.condition, args.effort, args.temperature,
                               key, args.timeout, max_tokens): row
                   for row in pending}
        for count, future in enumerate(as_completed(futures), 1):
            qid = futures[future]["question_id"]
            try:
                record = future.result()
            except Exception as error:
                failures.append(qid)
                print(f"  [{count}/{len(pending)}] {qid}: ERRO {error}", flush=True)
                continue
            append_record(stream, lock, record)
            if count % 10 == 0 or count == len(pending):
                print(f"  [{count}/{len(pending)}]", flush=True)

    ids = {r["question_id"] for r in rows}
    records = [r for r in load_jsonl(out_path) if r["question_id"] in ids]
    summary = {
        "model": args.model,
        "condition": args.condition,
        "effort": args.effort,
        "temperature": args.temperature,
        "max_tokens": list(max_tokens),
        "questoes_selecionadas": len(rows),
        "respondidas": len(records),
        "falhas": failures,
        **report(records, gold_by_id, total_dataset=len(all_rows)),
    }
    (args.output / f"{stem}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if failures:
        sys.exit(f"{len(failures)} falhas; rode de novo para refazê-las.")


if __name__ == "__main__":
    main()
