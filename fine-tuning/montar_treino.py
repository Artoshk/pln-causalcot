"""Monta fine-tuning/treino_<N>/ a partir de fine-tuning/pool_treino.json para o professor
(gerar_professor_openrouter.py --dir treino_<N>):

  treino_<N>/gabarito.json     registros completos (formato de cladder_900.json, serve de
                               --gold); o professor só recebe pergunta + mapping
  treino_<N>/perguntas.jsonl   question_id, pergunta e mapping_details

O pool já exclui tudo o que vaza as 900 de teste (separar_pool.py). --excluir tira também
as questões de conjuntos de treino anteriores (os gabarito.json deles), para gerar dados
novos sem repetir questão.

Balanceamento: N/6 por (rung, resposta), ou seja, N/3 por rung e, dentro do rung, metade
yes e metade no. Se uma dessas células não tem questões suficientes (o rung 2 se esgota
depois de alguns conjuntos), entra com tudo e a sobra vai para as outras. Em cada
(rung, resposta) os tipos de pergunta dividem a cota por igual (quem tem menos
questões entra com tudo e o resto vai para os outros) e, dentro de cada tipo, o
mesmo vale para o tipo de história: real (commonsense/easy/hard), anticommonsense
e nonsense.

    python fine-tuning/montar_treino.py --n 1500
    python fine-tuning/montar_treino.py --n 1500 --excluir fine-tuning/treino_1500/gabarito.json \
        --saida fine-tuning/treino_1500_b

Com várias pastas em --saida, sorteia N x pastas de uma vez e reparte entre elas de forma
estratificada (mesma composição em todas, ±1 por célula), N em cada:

    python fine-tuning/montar_treino.py --n 1500 \
        --excluir fine-tuning/treino_1500/gabarito.json fine-tuning/treino_1500_b/gabarito.json \
        --saida fine-tuning/treino_1500_c fine-tuning/treino_1500_d
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from run_cladder import MAPPING_RULEBOOK, STEP_1, STEPS_3_TO_6, build_input  # noqa: E402


STORY_KIND = {"commonsense": "real", "easy": "real", "hard": "real",
              "anticommonsense": "anticommonsense", "nonsense": "nonsense"}


def split_evenly(total, sizes, offset=0):
    """Divide `total` entre grupos com capacidade `sizes`, o mais igual possível.
    `offset` gira quem recebe a sobra da divisão inteira."""
    quota = dict.fromkeys(sizes, 0)
    open_ = sorted(sizes)
    left = total
    while left and open_:
        share, extra = divmod(left, len(open_))
        rot = open_[offset % len(open_):] + open_[:offset % len(open_)]
        for i, key in enumerate(rot):
            add = min(share + (i < extra), sizes[key] - quota[key])
            quota[key] += add
            left -= add
        open_ = [k for k in open_ if quota[k] < sizes[k]]
    if left:
        raise ValueError(f"faltam {left} questões")
    return quota


def balanced_sample(pool, n, seed):
    if n % 6:
        raise ValueError("N precisa ser múltiplo de 6 (3 rungs x yes/no)")
    rng = random.Random(seed)
    cells = collections.defaultdict(list)
    for r in pool:
        cells[(r["meta"]["rung"], r["answer"], r["meta"]["query_type"],
               STORY_KIND[r["meta"]["question_property"]])].append(r)
    sizes = collections.Counter()
    for (ru, an, _, _), v in cells.items():
        sizes[(ru, an)] += len(v)
    cell_quota = split_evenly(n, {(ru, an): sizes[(ru, an)]
                                  for ru in (1, 2, 3) for an in ("yes", "no")})
    chosen = []
    for rung in (1, 2, 3):
        for a, answer in enumerate(("yes", "no")):
            types = {qt: sum(len(v) for (ru, an, q, _), v in cells.items()
                             if (ru, an, q) == (rung, answer, qt))
                     for (ru, an, qt, _) in cells if (ru, an) == (rung, answer)}
            # offset = a: a sobra vai para um tipo no yes e para outro no no.
            for t, (qt, k) in enumerate(sorted(split_evenly(cell_quota[(rung, answer)], types, a).items())):
                kinds = {kind: len(v) for (ru, an, q, kind), v in cells.items()
                         if (ru, an, q) == (rung, answer, qt)}
                for kind, m in split_evenly(k, kinds, a + t).items():
                    chosen += rng.sample(cells[(rung, answer, qt, kind)], m)
    order = {r["question_id"]: i for i, r in enumerate(pool)}
    return sorted(chosen, key=lambda r: order[r["question_id"]])


def split_blocks(rows, n_blocks, seed):
    """Reparte `rows` em `n_blocks` blocos do mesmo tamanho e mesma composição: embaralha
    cada célula (rung, resposta, tipo, história) e distribui em rodízio contínuo."""
    if len(rows) % n_blocks:
        raise ValueError(f"{len(rows)} questões não dividem em {n_blocks} blocos")
    rng = random.Random(seed)
    cells = collections.defaultdict(list)
    for r in rows:
        cells[(r["meta"]["rung"], r["answer"], r["meta"]["query_type"],
               STORY_KIND[r["meta"]["question_property"]])].append(r)
    blocks = [[] for _ in range(n_blocks)]
    i = 0
    for key in sorted(cells):
        items = cells[key][:]
        rng.shuffle(items)
        for r in items:
            blocks[i % n_blocks].append(r)
            i += 1
    order = {r["question_id"]: i for i, r in enumerate(rows)}
    return [sorted(b, key=lambda r: order[r["question_id"]]) for b in blocks]


def write_block(rows, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "gabarito.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    with (out / "perguntas.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({"question_id": row["question_id"], "pergunta": pergunta(row),
                                "mapping_details": row["mapping_details"]},
                               ensure_ascii=False) + "\n")
    print(f"{len(rows)} questões -> {out}")
    for name, key in [("rung x resposta", lambda r: (r["meta"]["rung"], r["answer"])),
                      ("query_type", lambda r: (r["meta"]["rung"], r["meta"]["query_type"])),
                      ("história", lambda r: STORY_KIND[r["meta"]["question_property"]])]:
        print(f"  {name}: {dict(sorted(collections.Counter(map(key, rows)).items()))}")


def pergunta(row):
    return f"{row['background']} {row['given_info']} {row['question']}"


# Mesmo texto de run_cladder.build_input(row, "implicit"), com marcadores.
PROMPT_PASSO1 = "\n\n".join([
    MAPPING_RULEBOOK,
    "{{PERGUNTA}}",
    "Guidance: Address the question by following the steps below:\n"
    + "\n".join([STEP_1.format(mapping_details="{{MAPPING}}"), STEPS_3_TO_6]),
])


def render_passo1(row):
    return (PROMPT_PASSO1.replace("{{MAPPING}}", row["mapping_details"])
            .replace("{{PERGUNTA}}", pergunta(row)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pool", type=Path, default=ROOT / "fine-tuning/pool_treino.json")
    parser.add_argument("--n", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--excluir", type=Path, nargs="*", default=[],
                        help="gabarito.json de conjuntos anteriores; essas questões ficam de fora")
    parser.add_argument("--saida", type=Path, nargs="+",
                        help="pasta(s) de saída (padrão: fine-tuning/treino_<N>); com várias, "
                             "N questões em cada, sem repetição entre elas")
    args = parser.parse_args()

    pool = json.loads(args.pool.read_text(encoding="utf-8"))
    excluded = {r["question_id"] for path in args.excluir
                for r in json.loads(path.read_text(encoding="utf-8"))}
    if excluded:
        pool = [r for r in pool if r["question_id"] not in excluded]
        print(f"pool sem as {len(excluded)} de {', '.join(map(str, args.excluir))}: {len(pool)}")
    outs = args.saida or [ROOT / f"fine-tuning/treino_{args.n}"]
    for out in outs:
        if (out / "gabarito.json").exists():
            sys.exit(f"{out / 'gabarito.json'} já existe; não sobrescrevo (o professor já pode "
                     "ter respondido esse conjunto)")
    rows = balanced_sample(pool, args.n * len(outs), args.seed)
    for row in rows:
        assert render_passo1(row) == build_input(row, "implicit"), row["question_id"]
    blocks = split_blocks(rows, len(outs), args.seed) if len(outs) > 1 else [rows]
    for block, out in zip(blocks, outs):
        write_block(block, out)


if __name__ == "__main__":
    main()
