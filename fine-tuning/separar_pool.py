"""Separa do CLadder original (full v1.5, 10.112 questões) o pool de treino para a
destilação, sem nada que vaze o teste (data/cladder_900.json).

Os IDs das 900 NÃO são os do CSV original (espaços de ID diferentes), então o
cruzamento é pelo texto. Uma questão do original é descartada se:
  1. é idêntica a uma das 900 (cenário + dados + pergunta);
  2. tem os mesmos dados (given_info) de uma das 900 - ex.: a mesma situação com a
     pergunta invertida ("more likely" x "less likely");
  3. tem o mesmo cenário e repete alguma frase numérica de uma das 900 - mesmo
     modelo causal (mesmos parâmetros), só que com outro tipo de pergunta.
Ficam as questões de mesma história/grafo com outros números e as das histórias
nonsense/anticommonsense, que não aparecem nas 900.

A saída tem o formato de data/cladder_900.json (os campos que run_cladder.build_input
e baseline_proprietary/run_causalcot.py usam), então o professor roda com
`run_causalcot.py --gold fine-tuning/pool_treino.json`.

A ordem do arquivo é estratificada: qualquer prefixo (--limit N) ou --per-rung N
sai equilibrado por rung e, dentro de cada rung, proporcional ao pool em
query_type x resposta x tipo de história.

    python fine-tuning/separar_pool.py
"""
import argparse
import collections
import csv
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORIG = ROOT / "data/cladder_original/data"


def norm(text):
    return " ".join(text.split())


def numeric_sentences(text):
    return {s.strip() for s in re.split(r"(?<=\.)\s+", norm(text)) if "%" in s}


def parse_mapping(step0):
    """'Let V1 = CEO; X = manager; Y = employee.' -> {'X':..., 'Y':..., 'V1':...}
    na ordem de cladder_900.json: X, Y e depois V1, V2, V3."""
    pairs = dict(p.split(" = ", 1) for p in step0.removeprefix("Let ").rstrip(".").split("; "))
    order = sorted(pairs, key=lambda k: (k != "X", k != "Y", k))
    return {k: pairs[k] for k in order}


def load_original():
    csv.field_size_limit(10**9)
    with (ORIG / "full_v1.5_default.csv").open(encoding="utf-8") as f:
        v15 = list(csv.DictReader(f))
    # Mesmo texto e rótulo do v1.5, mas com \n entre cenário, dados e pergunta.
    with (ORIG / "full_v1.csv").open(encoding="utf-8") as f:
        v1 = {r["id"]: r["prompt"] for r in csv.DictReader(f)}
    # backadj vem sem reasoning ("nan"); mapping e grafo saem de outra questão com o
    # mesmo cenário (o cenário fixa variáveis e arestas).
    by_background = {}
    for r in v15:
        if r["reasoning"].startswith("Let "):
            lines = r["reasoning"].split("\n")
            graph = by_background.setdefault(norm(v1[r["id"]].split("\n")[0]),
                                             (lines[0], lines[1]))
            assert graph == (lines[0], lines[1]), r["id"]
    rows = []
    for r in v15:
        background, given_info, question = v1[r["id"]].split("\n")
        assert norm(f"{background} {given_info} {question}") == norm(r["prompt"]), r["id"]
        step0, graph = by_background[norm(background)]
        mapping = parse_mapping(step0)
        rows.append({
            "question_id": f"orig-{r['id']}",
            "orig_id": int(r["id"]),
            "background": background.strip(),
            "given_info": given_info.strip(),
            "question": question.strip(),
            "answer": r["label"],
            "meta": {"rung": int(r["rung"]), "query_type": r["query_type"],
                     "graph_id": r["graph_id"], "story_id": r["story_id"],
                     "question_property": r["question_property"],
                     "formal_form": r["formal_form"]},
            "canonical_mapping": mapping,
            "mapping_details": "; ".join(f"{k}={v}" for k, v in mapping.items()),
            "gold_graph": graph,
            "reasoning_gold": r["reasoning"] if r["reasoning"].startswith("Let ") else None,
        })
    return rows


def leak_level(row, test):
    full = norm(f"{row['background']} {row['given_info']} {row['question']}")
    if full in test["full"]:
        return "1_identica"
    if norm(row["given_info"]) in test["info"]:
        return "2_mesmos_dados"
    bg = norm(row["background"])
    if any((bg, s) in test["sent"] for s in numeric_sentences(row["given_info"])):
        return "3_mesmo_modelo_causal"
    return None


def stratified_order(rows, seed):
    """Intercala rungs (1,2,3,1,2,3...) e, dentro do rung, cada estrato
    (query_type, resposta, tipo de história) aparece proporcional ao tamanho."""
    rng = random.Random(seed)
    by_rung = {}
    for rung in (1, 2, 3):
        groups = collections.defaultdict(list)
        for r in rows:
            if r["meta"]["rung"] == rung:
                groups[(r["meta"]["query_type"], r["answer"],
                        r["meta"]["question_property"])].append(r)
        keyed = []
        for key in sorted(groups):
            g = groups[key]
            rng.shuffle(g)
            keyed += [((i + rng.random()) / len(g), r["orig_id"], r) for i, r in enumerate(g)]
        by_rung[rung] = [r for *_, r in sorted(keyed, key=lambda t: t[:2])]
    ordered = []
    for i in range(max(map(len, by_rung.values()))):
        ordered += [by_rung[k][i] for k in (1, 2, 3) if i < len(by_rung[k])]
    return ordered


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--test", type=Path, default=ROOT / "data/cladder_900.json")
    parser.add_argument("--output", type=Path, default=ROOT / "fine-tuning/pool_treino.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    test_rows = json.loads(args.test.read_text(encoding="utf-8"))
    test = {
        "full": {norm(f"{x['background']} {x['given_info']} {x['question']}") for x in test_rows},
        "info": {norm(x["given_info"]) for x in test_rows},
        "sent": {(norm(x["background"]), s) for x in test_rows
                 for s in numeric_sentences(x["given_info"])},
    }

    rows = load_original()
    removed = collections.Counter()
    pool, seen = [], set()
    for r in rows:
        level = leak_level(r, test)
        text = norm(f"{r['background']} {r['given_info']} {r['question']}")
        if level is None and text in seen:
            level = "0_duplicada_no_pool"
        if level:
            removed[level] += 1
            continue
        seen.add(text)
        pool.append(r)

    pool = stratified_order(pool, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(pool, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"original: {len(rows)} | removidas: {sum(removed.values())} {dict(sorted(removed.items()))}")
    print(f"pool: {len(pool)} -> {args.output.relative_to(ROOT)}")
    for name, key in [("rung", lambda r: r["meta"]["rung"]),
                      ("resposta", lambda r: r["answer"]),
                      ("tipo de história", lambda r: r["meta"]["question_property"]),
                      ("query_type", lambda r: r["meta"]["query_type"])]:
        print(f"  {name}: {dict(sorted(collections.Counter(map(key, pool)).items()))}")


if __name__ == "__main__":
    main()
