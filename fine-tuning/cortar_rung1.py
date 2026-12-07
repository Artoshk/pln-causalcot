"""Corta o rung 1 do SFT de um bloco (sft_train + sft_val de montar_sft.py) até o tamanho
do rung 3, sem mexer nos rungs 2 e 3. O corte é estratificado por (query_type, resposta)
e cada exemplo que fica continua no split (train/val) em que estava.

    python fine-tuning/cortar_rung1.py --dir fine-tuning/treino_1500_c --saida fine-tuning/treino_1500_c_bal
"""
import argparse
import collections
import json
import random
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", type=Path, required=True,
                        help="bloco com gabarito.json e sft_{train,val}.jsonl")
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    meta = {r["question_id"]: r for r in
            json.loads((args.dir / "gabarito.json").read_text(encoding="utf-8"))}
    splits = {s: read_jsonl(args.dir / f"sft_{s}.jsonl") for s in ("train", "val")}
    rung = lambda ex: meta[ex["question_id"]]["meta"]["rung"]  # noqa: E731
    exs = splits["train"] + splits["val"]
    total = collections.Counter(map(rung, exs))
    alvo = total[3]
    if total[1] <= alvo:
        raise SystemExit(f"rung 1 ({total[1]}) já não passa do rung 3 ({alvo})")

    # Cota de cada célula do rung 1 proporcional ao tamanho (maiores restos).
    cells = collections.defaultdict(list)
    for ex in exs:
        if rung(ex) == 1:
            r = meta[ex["question_id"]]
            cells[(r["meta"]["query_type"], r["answer"])].append(ex)
    exact = {k: len(v) * alvo / total[1] for k, v in cells.items()}
    quota = {k: int(x) for k, x in exact.items()}
    for k in sorted(exact, key=lambda k: (quota[k] - exact[k], k))[:alvo - sum(quota.values())]:
        quota[k] += 1

    rng = random.Random(args.seed)
    keep = {ex["question_id"] for ex in exs if rung(ex) != 1}
    for k in sorted(cells):
        keep.update(ex["question_id"] for ex in rng.sample(cells[k], quota[k]))

    args.saida.mkdir(parents=True, exist_ok=True)
    for s, rows in splits.items():
        kept = [ex for ex in rows if ex["question_id"] in keep]
        with (args.saida / f"sft_{s}.jsonl").open("w", encoding="utf-8") as f:
            for ex in kept:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"{s}: {len(rows)} -> {len(kept)}; rung "
              f"{dict(sorted(collections.Counter(map(rung, kept)).items()))}")
    print(f"rung 1: {total[1]} -> {alvo}; células: "
          f"{ {k: (len(cells[k]), quota[k]) for k in sorted(cells)} }")


if __name__ == "__main__":
    main()
